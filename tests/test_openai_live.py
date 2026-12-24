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


def test_prompt_generated_voice_id_and_delivery():
    built_in = live.build_session({"openai_live_voice": "ash"})["session"]
    assert built_in["audio"]["output"]["voice"] == "ash"
    custom = live.build_session({
        "openai_live_voice": "voice_test123",
        "openai_live_voice_description": "Low, calm, conversational adult voice."
    }, "Saved facts")["session"]
    assert custom["audio"]["output"]["voice"] == {"id": "voice_test123"}
    assert "Saved facts" in custom["instructions"]
    assert "Low, calm, conversational adult voice." in custom["instructions"]
    assert "third person" in custom["instructions"]
    assert custom["store"] is False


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


def test_openai_output_gain_and_peak_protection():
    import audioop
    async def check():
        audio = AsyncMock()
        session = live.OpenAILiveSession({"openai_live_output_gain_db": 10.7}, audio, Mock())
        quiet = (1000).to_bytes(2, "little", signed=True) * 240
        await session._play(quiet)
        gained = audio.play.call_args.args[0]
        assert 3420 < audioop.max(gained, 2) < 3440
        loud = (30000).to_bytes(2, "little", signed=True) * 240
        await session._play(loud)
        protected = audio.play.call_args.args[0]
        assert 27500 < audioop.max(protected, 2) < 27600
        assert len(protected) == len(loud)
        audio.read.assert_not_awaited()
        for bad in (float("nan"), 19, -13):
            with pytest.raises(ValueError):
                live.OpenAILiveSession({"openai_live_output_gain_db": bad}, AsyncMock(), Mock())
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


def test_turn_tracker_does_not_override_model_address_decision():
    tracker = live.TurnTracker()
    assert not tracker.allow("current_local_time", "")
    tracker.append({"delta": "Какая погода?", "start_ms": 0, "end_ms": 2000})
    # After model delegation, no wake-word or interrogative regex is needed.
    assert tracker.allow("enhanced_weather_info", "Какая погода?")
    first = tracker.serial
    tracker.append({"delta": "Запомни, что я люблю чай.", "start_ms": 4000, "end_ms": 5000})
    assert tracker.allow("cubie_remember", "Запомни, что я люблю чай.", tracker.serial)
    assert not tracker.allow("cubie_remember", "Какая погода?", first)
    assert not tracker.allow("cubie_remember", "Произнесённая раньше фраза", tracker.serial)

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

@pytest.mark.parametrize("effort", ["none", "low", "medium", "high", "xhigh", "max"])
def test_luna_reasoning_effort(effort):
    from src.live_tools import current_time_tool
    tool = current_time_tool("America/Los_Angeles")
    settings = live.build_session({"openai_live_backend_reasoning_effort": effort}, tools=[tool])["session"]
    assert settings["delegation"]["responses"]["reasoning"] == {"effort": effort}
    assert "reasoning" not in settings


def test_luna_default_and_invalid_reasoning_effort():
    from src.live_tools import current_time_tool
    tool = current_time_tool("America/Los_Angeles")
    settings = live.build_session({}, tools=[tool])["session"]
    assert settings["delegation"]["responses"]["reasoning"] == {"effort": "high"}
    assert "delegation" not in live.build_session({})["session"]
    with pytest.raises(ValueError, match="openai_live_backend_reasoning_effort"):
        live.build_session({"openai_live_backend_reasoning_effort": "bad"}, tools=[tool])


def test_memory_only_for_addressed_exchange():
    async def check():
        saved = Mock()
        session = live.OpenAILiveSession({}, AsyncMock(), Mock(), on_turn=saved)
        session._transcript("session.input_transcript.delta", {"delta": "Маша, купи молоко.", "start_ms": 0, "end_ms": 1000})
        # GPT-Live decides to stay silent; ignored input is not persisted.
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
        # A delayed write is refused even if the previous model turn had requested it.
        await session._execute_calls(ws, [(dict(call,call_id="c2",name="cubie_remember",arguments='{"addressed_request":"Кубик, сколько времени?"}'),0)])
        tool.processor.assert_awaited_once()
        assert "No fresh evidence" in ws.send_json.await_args_list[0].args[0]["item"]["output"]
    asyncio.run(check())


def test_voice_exit_requires_current_addressed_request():
    from src.live_tools import end_live_session_tool
    async def check():
        stop = asyncio.Event()
        session = live.OpenAILiveSession({}, AsyncMock(), Mock(), tools=[end_live_session_tool(stop)])
        ws = AsyncMock()
        session.gate.append({"delta": "Кубик, пока", "start_ms": 0, "end_ms": 1000})
        serial = session.gate.serial
        call = {"type": "function_call", "name": "end_live_session", "call_id": "bye",
                "arguments": '{"addressed_request":"Кубик, пока"}'}
        session.gate.append({"delta": "Маша, пошли", "start_ms": 3000, "end_ms": 4000})
        await session._execute_calls(ws, [(call, serial)])
        assert not stop.is_set()
        session.gate.append({"delta": "Кубик, пока", "start_ms": 6000, "end_ms": 7000})
        ws.reset_mock()
        await session._execute_calls(ws, [(call, session.gate.serial)])
        assert stop.is_set()
        assert not any(c.args[0]["type"] == "response.create" for c in ws.send_json.await_args_list)
    asyncio.run(check())


def test_weather_query_accepted_without_lexical_assumptions():
    tracker = live.TurnTracker()
    tracker.append({'delta': 'Привет, Кубик.', 'start_ms': 0, 'end_ms': 1400})
    tracker.append({'delta': 'Какая сейчас погода?', 'start_ms': 4000, 'end_ms': 5600})
    assert tracker.allow('enhanced_weather_info', 'Какая сейчас погода?')
    assert tracker.allow('enhanced_weather_info', 'Привет, Кубик! Какая сейчас погода?')
    # The source of a real tool request is the model, not arbitrary input text.
    tracker.append({'delta': 'Что насчёт завтра?', 'start_ms': 11000, 'end_ms': 13000})
    assert tracker.allow('enhanced_weather_info', 'Что насчёт завтра?')


@pytest.mark.parametrize("rejection", ["credit_balance_exhausted", "project_spend_limit_exceeded", "http_429", "invalid_request"])
def test_provider_admission_before_microphone(monkeypatch, rejection):
    async def check():
        audio = AsyncMock()
        ready = Mock()
        async def serve(request):
            if rejection == "http_429":
                return web.json_response({"error": {"code": "credit_balance_exhausted"}}, status=429)
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            assert (await ws.receive_json())["type"] == "session.start"
            await ws.send_json({"type": "error", "error": {"code": rejection}})
            return ws
        app = web.Application()
        app.router.add_get("/live", serve)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        monkeypatch.setattr(live, "ENDPOINT", "ws://127.0.0.1:%d/live" % site._server.sockets[0].getsockname()[1])
        monkeypatch.setenv("OPENAI_LIVE_API_KEY", "synthetic")
        try:
            session = live.OpenAILiveSession({}, audio, ready)
            if rejection == "invalid_request":
                with pytest.raises(RuntimeError) as caught:
                    await session.run(asyncio.Event())
                assert not isinstance(caught.value, live.OpenAILiveUnavailable)
            else:
                with pytest.raises(live.OpenAILiveUnavailable):
                    await session.run(asyncio.Event())
            audio.start.assert_not_awaited()
            audio.read.assert_not_awaited()
            ready.assert_not_called()
            audio.close.assert_awaited_once()
        finally:
            await runner.cleanup()
    asyncio.run(check())


def test_backend_quota_failure_is_not_replayed():
    async def check():
        session = live.OpenAILiveSession({}, AsyncMock(), Mock())
        with pytest.raises(live.OpenAILiveUnavailable, match="credit_balance_exhausted"):
            await session._backend_event(AsyncMock(), {
                "event":{"type": "response.failed", "response":{"error":{"code":"credit_balance_exhausted"}}}
            })
    asyncio.run(check())


def test_background_completion_is_native_commentary_after_quiet_and_ack(tmp_path):
    import json
    import time
    from types import SimpleNamespace
    from aiohttp import WSMsgType
    from src.async_jobs import JobStore

    async def check():
        store = JobStore(tmp_path / "jobs.db")
        rid = store.submit("wise_wizard")
        store.transition(rid, "queued", "complete", "private answer must not be sent")
        session = live.OpenAILiveSession(
            {"live_job_notice_quiet_seconds": 0.01}, AsyncMock(), Mock(), job_store=store)
        ws = AsyncMock()
        session.output_sounding = True
        session.last_activity = session.last_mic_sound = time.monotonic() - 10
        task = asyncio.create_task(session._send_job_notices(ws))
        await asyncio.sleep(0.05)
        ws.send_json.assert_not_awaited()
        session.output_sounding = False
        await asyncio.sleep(0.55)
        event = ws.send_json.call_args.args[0]
        assert event["type"] == "session.commentary.append"
        assert event["delegation_id"] is None
        assert "Wizard" in event["content"]
        assert "private answer" not in event["content"]
        assert store.next_notice()["id"] == rid
        async def incoming():
            yield SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps({
                "type": "session.commentary.appended", "client_event_id": event["event_id"]}))
        await session._receive(incoming())
        # Commentary acceptance is not playback. Only observed matching
        # transcript and drained audio may consume an occurrence.
        assert store.next_notice()["id"] == rid
        assert session.job_notice_accepted["id"] == rid
        session.audio.play.return_value = True
        session.audio.end_turn.return_value = True
        from src.async_jobs import notice_spoken_text
        session._transcript("session.output_transcript.delta", {"delta": notice_spoken_text(store.next_notice())})
        await session._play(b"\x01\x00" * 240)
        await session._play(bytes(24000))
        assert store.next_notice() is None
        session.closing = True
        await task
        ws.send_json.assert_awaited_once()
    asyncio.run(check())


def test_live_ack_then_close_leaves_reminder_pending(tmp_path):
    import datetime as dt
    import json
    import time
    from types import SimpleNamespace
    from aiohttp import WSMsgType
    from src.async_jobs import JobStore
    from src.reminder import ReminderRecord
    async def check():
        store = JobStore(tmp_path / "jobs.db")
        reminder = ReminderRecord.from_data({"id":"fixture","time":"2026-12-24T12:00:00Z","message":"Fixture"})
        rid = store.enqueue_reminder(reminder)
        session = live.OpenAILiveSession({"live_job_notice_quiet_seconds":0.01}, AsyncMock(), Mock(), job_store=store)
        ws = AsyncMock()
        session.last_activity = session.last_mic_sound = time.monotonic()-10
        task = asyncio.create_task(session._send_job_notices(ws))
        await asyncio.sleep(0.05)
        event = ws.send_json.call_args.args[0]
        assert "Fixture" in event["content"]
        async def incoming():
            for data in ({"type":"session.commentary.appended","client_event_id":event["event_id"]},
                         {"type":"session.closed"}):
                yield SimpleNamespace(type=WSMsgType.TEXT,data=json.dumps(data))
        await session._receive(incoming())
        assert store.next_notice()["id"] == rid
        session.closing = True
        await task
        assert JobStore(tmp_path / "jobs.db").next_notice()["id"] == rid
    asyncio.run(check())


def test_live_muse_answer_uses_same_full_result_event_as_nora(tmp_path):
    import time
    from src.async_jobs import JobStore

    async def check():
        store = JobStore(tmp_path / "jobs.db")
        rid = store.submit("muse_task")
        answer = "Публичная информация. " * 80 + "Последняя строка."
        store.transition(rid, "queued", "complete", answer)
        session = live.OpenAILiveSession({
            "live_job_notice_quiet_seconds": 0.01, "muse_name": "Степанида",
            "muse_enabled": True, "muse_eligible_adult_device": True,
        }, AsyncMock(), Mock(), job_store=store)
        ws = AsyncMock()
        session.last_activity = session.last_mic_sound = time.monotonic() - 10
        task = asyncio.create_task(session._send_job_notices(ws))
        try:
            await asyncio.sleep(0.05)
            event = ws.send_json.call_args.args[0]
            assert event["type"] == "session.commentary.append"
            assert answer in event["content"]
            assert "Степанида" in event["content"]
            assert session.job_notice_events[event["event_id"]]["paraphrasable"]
            assert store.next_notice()["id"] == rid
        finally:
            session.closing = True
            await task
    asyncio.run(check())


def test_manual_external_result_waits_for_live_audio_drain(tmp_path):
    from src.async_jobs import JobStore
    async def check():
        store = JobStore(tmp_path / "jobs.db")
        rid = store.submit("muse_task")
        store.transition(rid, "queued", "complete", "Завтра ожидается дождь.")
        cfg = {"muse_enabled": True, "muse_eligible_adult_device": True, "muse_name": "Степанида"}
        audio = AsyncMock()
        audio.play.return_value = True
        audio.end_turn.return_value = True
        session = live.OpenAILiveSession(cfg, audio, Mock(), job_store=store)
        store.read_answer(rid)
        assert not store.notice_pending(rid) and store.get(rid)["notified"] == 0
        session._transcript("session.output_transcript.delta", {"delta": "Степанида говорит, завтра будет дождь."})
        await session._play(b"\x01\x00" * 240)
        assert store.get(rid)["notified"] == 0
        await session._play(bytes(24000))
        assert store.get(rid)["notified"] == 1
    asyncio.run(check())
