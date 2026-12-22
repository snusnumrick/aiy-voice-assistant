import asyncio
import base64
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web

from src import openai_live as live


def test_build_session_and_scope():
    data = live.build_session({})['session']
    assert data['model'] == 'gpt-live-1.2'
    assert data['speech_eagerness'] == 'low'
    assert data['store'] is False
    assert data['audio']['format']['rate'] == 24000
    assert 'third person' in data['instructions']
    assert not data.get('tools')
    assert live.build_session({}, "synthetic preference")["session"]["instructions"].startswith("synthetic preference")
    with pytest.raises(ValueError):
        live.build_session({'openai_live_speech_eagerness': 'bad'})


def test_continuous_silence_does_not_open_output_or_keep_mic_muted():
    async def check():
        audio = AsyncMock()
        session = live.OpenAILiveSession({}, audio, Mock())
        silence = bytes(4800)
        await session._play(silence)
        audio.play.assert_not_awaited()
        audio.end_turn.assert_not_awaited()
        voiced = b'\x01\x01' * 2400
        await session._play(voiced)
        audio.play.assert_awaited_once_with(voiced)
        for _ in range(5):
            await session._play(silence)
        audio.end_turn.assert_awaited_once()
        await session._play(silence)
        audio.end_turn.assert_awaited_once()
    asyncio.run(check())


def test_wire_and_stop(monkeypatch):
    async def check():
        stop = asyncio.Event()
        audio = AsyncMock()
        audio.read.return_value = b'\x00\x00' * 640
        ready = Mock()
        wire = {}
        async def serve(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            wire['setup'] = await ws.receive_json()
            await ws.send_json({'type': 'session.started'})
            while True:
                first = await ws.receive_json()
                if first.get("type") == "session.input_audio.append":
                    wire["input"] = first
                    break
            await ws.send_json({'type': 'session.input_transcript.delta', 'delta': 'private ambient words'})
            await ws.send_json({'type': 'session.output_audio.delta','delta': base64.b64encode(bytes(4800)).decode()})
            stop.set()
            while True:
                event = await ws.receive_json()
                if event['type'] == 'session.close':
                    wire['closed'] = True
                    await ws.send_json({'type': 'session.closed', 'usage': {'seconds': 1}})
                    return ws
        app = web.Application()
        app.router.add_get('/live', serve)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        monkeypatch.setattr(live, 'ENDPOINT', 'ws://127.0.0.1:%d/live' % site._server.sockets[0].getsockname()[1])
        monkeypatch.setenv('OPENAI_LIVE_API_KEY', 'synthetic-key')
        try:
            # Give the real asyncio scheduler a chance to run the socket reader.
            async def read():
                await asyncio.sleep(.01)
                return b'\x00\x00' * 640
            audio.read.side_effect = read
            await asyncio.wait_for(live.OpenAILiveSession({}, audio, ready).run(stop), 10)
            assert wire['setup']['session']['store'] is False
            assert wire['input']['type'] == 'session.input_audio.append'
            assert len(base64.b64decode(wire['input']['audio'])) in (1918, 1920)
            assert wire['closed']
            ready.assert_called_once()
            audio.play.assert_not_awaited()
            audio.close.assert_awaited_once()
        finally:
            await runner.cleanup()
    asyncio.run(check())


def test_idle_wait_is_extended_by_new_speech_and_zero_audio_is_not_activity():
    async def check():
        import time
        audio = AsyncMock()
        session = live.OpenAILiveSession({}, audio, Mock())
        t = session.last_activity
        await session._play(bytes(4800))
        assert session.last_activity == t
        task = asyncio.create_task(session._wait_for_idle(.045))
        await asyncio.sleep(.025)
        await session._play(b"\x01\x01" * 240)
        assert session.last_activity > t
        await asyncio.sleep(.025)
        assert not task.done()
        await asyncio.wait_for(task, .1)
    asyncio.run(check())


def test_address_gate_filters_overheard_and_guards_writes():
    gate = live.AddressGate()
    gate.append({"delta": "Маша, а Кубик пусть отдыхает.", "start_ms": 0, "end_ms": 2000})
    assert not gate.allow("current_local_time", "Маша, а Кубик пусть отдыхает.")
    gate.append({"delta": "Кубик, сколько времени?", "start_ms": 4000, "end_ms": 5000})
    assert gate.allow("current_local_time", "Кубик сколько времени")
    assert gate.allow("current_local_time", "Маша, который час? Кубик, сколько времени?")
    assert not gate.allow("cubie_remember", "Маша, который час? Кубик, сколько времени?")
    assert not gate.allow("current_local_time", "другая фраза")
    gate.answered(gate.serial)
    gate.append({"delta": "А завтра?", "start_ms": 7000, "end_ms": 8000})
    assert gate.allow("current_local_time", "А завтра?")
    assert not gate.allow("cubie_remember", "А завтра?")
    gate.append({"delta": "Петя, купи молоко", "start_ms": 10000, "end_ms": 11500})
    assert not gate.allow("send_email_to_user", "Петя купи молоко")

def test_clock_actual_time_and_schema():
    from src.live_tools import current_time_tool
    tool = current_time_tool("America/Los_Angeles")
    value = asyncio.run(tool.processor({}))
    assert value["local_datetime"].endswith(("-07:00", "-08:00"))
    settings = live.build_session({}, "context", [tool])["session"]
    assert settings["delegation"]["responses"]["tools"][0]["name"] == "current_local_time"
    assert "addressed_request" in settings["delegation"]["responses"]["tools"][0]["parameters"]["required"]
    from src.gemini_live import build_setup
    gemini = build_setup({}, [tool], "context")["setup"]
    assert gemini["tools"][0]["functionDeclarations"][0]["name"] == "current_local_time"

def test_memory_only_for_addressed_exchange():
    async def check():
        saved = Mock()
        session = live.OpenAILiveSession({}, AsyncMock(), Mock(), on_turn=saved)
        session._transcript("session.input_transcript.delta", {"delta": "Маша, купи молоко.", "start_ms": 0, "end_ms": 1000})
        session._transcript("session.output_transcript.delta", {"delta": "Хорошо."})
        session._flush_exchange()
        saved.assert_not_called()
        session._transcript("session.input_transcript.delta", {"delta": "Кубик, я люблю чай.", "start_ms": 3000, "end_ms": 4500})
        session._transcript("session.output_transcript.delta", {"delta": "Понятно."})
        session._flush_exchange()
        saved.assert_called_once_with("Кубик, я люблю чай.", "Понятно.")
    asyncio.run(check())


def test_guarded_function_calls_and_deduplication():
    from types import SimpleNamespace
    async def check():
        tool = SimpleNamespace(name="current_local_time", required=[], processor=AsyncMock(return_value={"time":"12:10"}))
        ws = AsyncMock()
        session = live.OpenAILiveSession({}, AsyncMock(), Mock(), tools=[tool])
        session.gate.append({"delta":"Кубик, сколько времени?", "start_ms":0, "end_ms":1500})
        call = {"type":"function_call","call_id":"c1","name":"current_local_time","arguments":'{"addressed_request":"Кубик, сколько времени?"}'}
        event = {"delegation_id":"d1", "event":{"type":"response.output_item.done", "response_id":"r1", "item":call}}
        await session._backend_event(ws,event)
        await session._backend_event(ws,event)
        await session._backend_event(ws,{"delegation_id":"d1","event":{"type":"response.completed","response":{"id":"r1"}}})
        await asyncio.gather(*session.tool_tasks)
        tool.processor.assert_awaited_once_with({})
        assert [c.args[0]["type"] for c in ws.send_json.await_args_list] == ["response.item.create", "response.create"]
        ws.reset_mock()
        session.gate.append({"delta":"Петя, сколько времени?", "start_ms":4000, "end_ms":5500})
        await session._execute_calls(ws, [(dict(call,call_id="c2",arguments='{"addressed_request":"Петя, сколько времени?"}'),True)])
        tool.processor.assert_awaited_once()
        assert "not clearly addressed" in ws.send_json.await_args_list[0].args[0]["item"]["output"]
    asyncio.run(check())


def test_weather_after_greeting_with_no_wake_word_and_side_conversation():
    gate = live.AddressGate()
    gate.append({'delta': 'Привет, Кубик.', 'start_ms': 0, 'end_ms': 1400})
    assert gate.explicit()
    gate.answered(gate.serial)
    gate.append({'delta': 'Какая сейчас погода?', 'start_ms': 4000, 'end_ms': 5600})
    assert gate.conversational()
    assert gate.allow('enhanced_weather_info', 'Какая сейчас погода?')
    assert gate.allow('enhanced_weather_info', 'Привет, Кубик! Какая сейчас погода?')
    assert not gate.allow('send_email_to_user', 'Какая сейчас погода?')
    gate.answered(gate.serial)
    gate.append({'delta': 'Маша, какая завтра погода?', 'start_ms': 11000, 'end_ms': 13000})
    assert not gate.allow('enhanced_weather_info', 'Маша, какая завтра погода?')
    # Even after a fresh direct exchange, a vocative to someone else is rejected.
    gate.append({'delta': 'Привет, Кубик!', 'start_ms': 16000, 'end_ms': 18000})
    gate.answered(gate.serial)
    gate.append({'delta': 'Какая завтра погода, Маша?', 'start_ms': 21000, 'end_ms': 23000})
    assert not gate.allow('enhanced_weather_info', 'Какая завтра погода, Маша?')
