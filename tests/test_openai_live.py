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
            wire['input'] = await ws.receive_json()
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
