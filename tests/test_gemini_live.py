import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from aiohttp import WSMsgType, web
import pytest

import src.gemini_live as live


def example_tool():
    return SimpleNamespace(
        name="weather",
        description="Read current weather",
        required=["place"],
        parameters=[SimpleNamespace(name="place", type="string", description="Town")],
        processor=AsyncMock(return_value={"degrees": 20}),
    )


def test_setup_default_and_configured_voice_and_shared_tool():
    tool = example_tool()
    assert live.build_setup({}, [], "Cubie")["setup"]["model"] == "models/gemini-live-1"

    def voice(payload):
        return payload["setup"]["generationConfig"]["speechConfig"]["voiceConfig"][
            "prebuiltVoiceConfig"
        ]["voiceName"]

    assert voice(live.build_setup({}, [tool], "Cubie")) == "Charon"
    setup = live.build_setup({"gemini_live_voice": "en-us-concierge-14"}, [tool], "Cubie", "resume")
    assert voice(setup) == "en-us-concierge-14"
    assert setup["setup"]["sessionResumption"]["handle"] == "resume"
    (declared,) = setup["setup"]["tools"][0]["functionDeclarations"]
    assert setup["setup"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}
    assert declared["behavior"] == "NON_BLOCKING"
    assert declared["name"] == tool.name
    assert declared["parameters"]["required"] == ["place"]


@pytest.mark.parametrize(("config", "expected"), [
    ({"gemini_live_thinking_level": " low "}, "LOW"),
    ({"gemini_live_thinking_level": "high"}, "HIGH"),
    ({"gemini_live_thinking_level": "minimal"}, None),
    ({"gemini_live_model": "models/gemini-live-1"}, "MEDIUM"),
    ({"gemini_live_model": "gemini-4-live"}, "MEDIUM"),
    ({"gemini_live_model": "gemini-2.5-flash-native-audio-preview"}, None),
])
def test_thinking_config_changes_only_supported_model_and_tool_behavior(config, expected):
    setup = live.build_setup(config, [example_tool()], "Cubie")["setup"]
    assert setup["generationConfig"].get("thinkingConfig") == (
        {"thinkingLevel": expected} if expected else None
    )
    tool = setup["tools"][0]["functionDeclarations"][0]
    assert tool.get("behavior") == ("NON_BLOCKING" if expected else None)


def test_invalid_thinking_level_fails_before_connection():
    with pytest.raises(ValueError, match="gemini_live_thinking_level"):
        live.build_setup({"gemini_live_thinking_level": "extra"}, [], "Cubie")


def test_invalid_tool_arguments_are_not_dispatched():
    tool = example_tool()
    result = asyncio.run(live.run_tool({"id": "1", "name": "weather"}, {"weather": tool}))
    assert "error" in result["response"]
    tool.processor.assert_not_called()


@pytest.mark.parametrize("level", ["minimal", "medium"])
def test_live_session_streams_audio_routes_tool_and_stops(monkeypatch, level):
    async def exercise():
        tool = example_tool()
        stop = asyncio.Event()
        ready = Mock()
        output = asyncio.Event()
        input_seen = asyncio.Event()
        wire = {}
        on_turn = Mock()

        async def serve(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            wire["setup"] = await ws.receive_json()
            await ws.send_json({"setupComplete": {}})
            wire["input"] = await ws.receive_json()
            input_seen.set()
            if level == "medium":
                await ws.send_json({"serverContent": {
                    "inputTranscription": {"text": "Bremen?"},
                    "outputTranscription": {"text": "Let me check."},
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "AgM="}}]
                    },
                }})
                await ws.send_json({"serverContent": {
                    "turnComplete": True, "interactionStatus": "IN_PROGRESS"
                }})
            await ws.send_json(
                {
                    "toolCall": {
                        "functionCalls": [
                            {"id": "weather-1", "name": "weather", "args": {"place": "Bremen"}},
                        ]
                    }
                }
            )
            wire["tool"] = await ws.receive_json()
            if level == "minimal":
                await ws.send_json({"serverContent": {
                    "inputTranscription": {"text": "Bremen?"}
                }})
            await ws.send_json({"serverContent": {"outputTranscription": {"text": "It's "}}})
            await ws.send_json(
                {
                    "serverContent": {
                        "outputTranscription": {"text": "20 degrees."},
                        "modelTurn": {
                            "parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "AAE="}}]
                        },
                        "turnComplete": True,
                        "interactionStatus": "IDLE",
                    }
                }
            )
            await ws.receive()
            return ws

        app = web.Application()
        app.router.add_get("/", serve)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        monkeypatch.setattr(live, "ENDPOINT", f"http://127.0.0.1:{port}/")
        monkeypatch.setenv("GEMINI_LIVE_API_KEY", "test-not-a-real-key")
        first = True

        async def read():
            nonlocal first
            if first:
                first = False
                return bytes(1280)
            await asyncio.Future()

        async def end_turn():
            output.set()

        audio = SimpleNamespace(
            start=AsyncMock(),
            read=read,
            play=AsyncMock(),
            end_turn=end_turn,
            interrupt=AsyncMock(),
            close=AsyncMock(),
        )
        session = live.GeminiLiveSession(
            {"gemini_live_thinking_level": level}, [tool], audio, "Cubie", ready, on_turn=on_turn
        )
        task = asyncio.create_task(session.run(stop))
        try:
            await asyncio.wait_for(input_seen.wait(), 2)
            await asyncio.wait_for(output.wait(), 2)
            stop.set()
            await asyncio.wait_for(task, 2)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await runner.cleanup()

        assert wire["setup"]["setup"]["inputAudioTranscription"] == {}
        assert wire["setup"]["setup"]["outputAudioTranscription"] == {}
        on_turn.assert_called_once_with("Bremen?", "It's 20 degrees.")
        assert wire["input"]["realtimeInput"]["audio"]["mimeType"] == "audio/pcm;rate=16000"
        (reply,) = wire["tool"]["toolResponse"]["functionResponses"]
        assert reply == {
            "id": "weather-1",
            "name": "weather",
            "response": {"result": {"degrees": 20}},
        }
        tool.processor.assert_awaited_once_with({"place": "Bremen"})
        audio.play.assert_awaited_once_with(bytes([0, 1]))
        audio.close.assert_awaited_once()
        ready.assert_called_once()

    asyncio.run(exercise())


def test_no_credentials_never_opens_microphone(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_LIVE_API_KEY", raising=False)

    async def exercise():
        audio = SimpleNamespace(start=AsyncMock())
        ready = Mock()
        session = live.GeminiLiveSession({}, [], audio, "Cubie", ready)
        await session.run(asyncio.Event())
        audio.start.assert_not_called()
        ready.assert_not_called()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("events_after_notice", "expected"),
    [
        ([], None),
        ([{"sessionResumptionUpdate": {"resumable": True, "newHandle": "fresh"}}], "fresh"),
    ],
)
def test_go_away_waits_for_safe_checkpoint(events_after_notice, expected):
    async def exercise():
        consumed = []
        events = [
            {"sessionResumptionUpdate": {"resumable": True, "newHandle": "old"}},
            {"sessionResumptionUpdate": {"resumable": False}},
            {"goAway": {"timeLeft": "5s"}},
            {"serverContent": {"turnComplete": True}},
            *events_after_notice,
        ]

        async def messages():
            for event in events:
                consumed.append(event)
                yield SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps(event))

        audio = SimpleNamespace(end_turn=AsyncMock())
        session = live.GeminiLiveSession(
            {"gemini_live_thinking_level": "minimal"}, [], audio, "Cubie", Mock()
        )
        await session._receive(messages())
        assert session.handle == expected
        assert consumed == events
        audio.end_turn.assert_awaited_once()

    asyncio.run(exercise())


def test_disconnect_after_tool_dispatch_does_not_rewind_to_pre_tool_checkpoint():
    async def exercise():
        tool = example_tool()
        ws_response = AsyncMock()

        class Socket:
            send_json = ws_response

            async def __aiter__(self):
                for event in [
                    {"sessionResumptionUpdate": {"resumable": True, "newHandle": "before-call"}},
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "side-effect",
                                    "name": "weather",
                                    "args": {"place": "Bremen"},
                                },
                            ]
                        }
                    },
                ]:
                    yield SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps(event))
                while not ws_response.await_count:
                    await asyncio.sleep(0)
                await asyncio.sleep(0)

        session = live.GeminiLiveSession({}, [tool], Mock(), "Cubie", Mock())
        await asyncio.wait_for(session._receive(Socket()), 0.5)
        assert not session.tool_tasks
        assert session.handle is None
        tool.processor.assert_awaited_once()

    asyncio.run(exercise())


def test_interruption_keeps_user_transcript_and_discards_partial_reply():
    async def exercise():
        async def messages():
            for content in (
                {"inputTranscription": {"text": "Remember the birds."}},
                {"outputTranscription": {"text": "I think"}},
                {"interrupted": True},
                {"turnComplete": True},
                {"inputTranscription": {"text": "Hello again."}},
                {"outputTranscription": {"text": "Hello!"}, "turnComplete": True},
            ):
                yield SimpleNamespace(
                    type=WSMsgType.TEXT, data=json.dumps({"serverContent": content})
                )

        audio = SimpleNamespace(interrupt=AsyncMock(), end_turn=AsyncMock())
        on_turn = Mock()
        session = live.GeminiLiveSession({}, [], audio, "Cubie", Mock(), on_turn=on_turn)
        await session._receive(messages())
        assert [call.args for call in on_turn.call_args_list] == [
            ("Remember the birds.", ""), ("Hello again.", "Hello!")
        ]
        audio.interrupt.assert_awaited_once()

    asyncio.run(exercise())


def test_thinking_playback_can_be_interrupted_while_audio_write_is_waiting():
    async def exercise():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def play(_):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        async def messages():
            for content in (
                {
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "AAE="}}]
                    },
                    "turnComplete": True,
                    "interactionStatus": "IDLE",
                },
                {"interrupted": True},
            ):
                yield SimpleNamespace(
                    type=WSMsgType.TEXT, data=json.dumps({"serverContent": content})
                )
                await started.wait()

        audio = SimpleNamespace(play=play, interrupt=AsyncMock(), end_turn=AsyncMock())
        session = live.GeminiLiveSession({}, [], audio, "Cubie", Mock())
        await asyncio.wait_for(session._receive(messages()), 1)
        assert cancelled.is_set()
        audio.interrupt.assert_awaited_once()
        audio.end_turn.assert_not_awaited()

    asyncio.run(exercise())


def test_opt_in_native_job_notice_waits_for_idle(tmp_path):
    import time
    from src.async_jobs import JobStore
    async def check():
        store = JobStore(tmp_path / "jobs.db")
        rid = store.submit("muse_task")
        store.transition(rid, "queued", "complete", "private result")
        session = live.GeminiLiveSession({"gemini_live_job_notices": True,
                                          "live_job_notice_quiet_seconds": 0.01},
                                         [], AsyncMock(), "Cubie", Mock(), job_store=store)
        ws = AsyncMock()
        session.last_job_activity = time.monotonic() - 10
        task = asyncio.create_task(session._send_job_notices(ws))
        await asyncio.sleep(0.05)
        ws.send_json.assert_not_awaited()
        session.job_notice_idle = True
        await asyncio.sleep(0.55)
        payload = ws.send_json.call_args.args[0]
        assert "Muse" in payload["realtimeInput"]["text"]
        assert "private result" not in payload["realtimeInput"]["text"]
        assert store.next_notice()["id"] == rid
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(check())
