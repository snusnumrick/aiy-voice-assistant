# ruff: noqa: E402

import asyncio
import base64
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, mock_open, patch
from types import SimpleNamespace

# Import and use the custom mock_aiy
from mock_aiy import mock_aiy

# Use the custom mock_aiy
sys.modules['aiy'] = mock_aiy
sys.modules['aiy.board'] = mock_aiy.board
sys.modules['aiy.leds'] = mock_aiy.leds
sys.modules['aiy.voice'] = mock_aiy.voice
sys.modules['aiy.voice.audio'] = mock_aiy.voice.audio

# Mock Google Cloud libraries comprehensively
mock_google = Mock()
mock_google.cloud = Mock()
mock_google.cloud.speech = Mock()
mock_google.cloud.speech_v1 = Mock()
mock_google.protobuf = Mock()
sys.modules['google'] = mock_google
sys.modules['google.cloud'] = mock_google.cloud
sys.modules['google.cloud.speech'] = mock_google.cloud.speech
sys.modules['google.cloud.speech_v1'] = mock_google.cloud.speech_v1
sys.modules['google.protobuf'] = mock_google.protobuf

# Mock other necessary modules
sys.modules['pydub'] = Mock()
sys.modules['speechkit'] = Mock()
sys.modules['yandex'] = Mock()

# Now it's safe to import from src
from src.conversation_manager import TOOL_FILLER_RESPONSE_KEY
from src.dialog import DialogManager, append_suffix, error_visual, synthesize_with_fallback
from src.tts_engine import ElevenLabsTTSEngine, Language, Tone, TTSEngine, YandexTTSEngine


class TestDialogModule(unittest.IsolatedAsyncioTestCase):
    async def test_live_click_turns_off_led_and_restores_button(self):
        manager = DialogManager.__new__(DialogManager)
        manager.button = SimpleNamespace(state=mock_aiy.board.ButtonState.DEPRESSED)
        manager.leds = Mock()
        manager.config = {}
        manager.response_player = Mock()
        manager.transcriber = SimpleNamespace(check_and_schedule_tasks=AsyncMock())
        manager.conversation_manager = SimpleNamespace(
            enabled_tools=[SimpleNamespace(name="internet_search")],
            get_system_prompt=lambda **kwargs: "You are Cubie.",
            store_live_memory=Mock(),
            record_live_turn=Mock(),
        )

        async def live_run(stop):
            self.assertTrue(callable(manager.button.when_pressed))
            manager.button.when_pressed()
            await asyncio.wait_for(stop.wait(), 0.5)

        with patch("src.dialog.GeminiLiveSession") as live:
            live.return_value.run = live_run
            await manager.run_gemini_live()

        self.assertIsNone(manager.button.when_pressed)
        self.assertEqual(manager.leds.update.call_count, 3)

    async def test_voice_exit_tool_stops_both_live_providers(self):
        from src.gemini_live import run_tool
        for provider in ("openai", "gemini"):
            dialog = DialogManager.__new__(DialogManager)
            dialog.button = SimpleNamespace(state=mock_aiy.board.ButtonState.DEPRESSED)
            dialog.leds = Mock()
            dialog.config = {"live_provider": provider}
            dialog.response_player = Mock()
            dialog.transcriber = SimpleNamespace(check_and_schedule_tasks=AsyncMock())
            dialog.conversation_manager = SimpleNamespace(
                enabled_tools=[SimpleNamespace(name="internet_search")],
                get_system_prompt=lambda **kwargs: "You are Cubie.",
                store_live_memory=Mock(), record_live_turn=Mock(),
            )
            with patch("src.dialog.OpenAILiveSession") as primary, patch("src.dialog.GeminiLiveSession") as fallback:
                target = primary if provider == "openai" else fallback
                async def voice_stop(stop):
                    tools = target.call_args.kwargs["tools"] if provider == "openai" else target.call_args.args[1]
                    bye = next(t for t in tools if t.name == "end_live_session")
                    self.assertFalse(stop.is_set())
                    result = await run_tool({"id":"bye", "name":"end_live_session", "args":{}}, {bye.name: bye})
                    self.assertIn("result", result["response"])
                    self.assertTrue(stop.is_set())
                target.return_value.run = voice_stop
                await dialog.run_gemini_live()
                self.assertIsNone(dialog.button.when_pressed)

    async def test_openai_unavailable_uses_gemini_without_replaying(self):
        from src.openai_live import OpenAILiveUnavailable

        for stopped in (False, True):
            dialog = DialogManager.__new__(DialogManager)
            dialog.button = SimpleNamespace(state=mock_aiy.board.ButtonState.DEPRESSED)
            dialog.leds = Mock()
            dialog.config = {"live_provider": "openai", "gemini_live_voice": "existing-voice"}
            dialog.response_player = Mock()
            dialog.transcriber = SimpleNamespace(check_and_schedule_tasks=AsyncMock())
            dialog.conversation_manager = SimpleNamespace(
                enabled_tools=[SimpleNamespace(name="internet_search")],
                get_system_prompt=lambda **kwargs: "You are Cubie. Saved fact.",
                store_live_memory=Mock(), record_live_turn=Mock(),
            )

            async def unavailable(stop):
                if stopped:
                    stop.set()
                raise OpenAILiveUnavailable("credit_balance_exhausted")

            with patch("src.dialog.OpenAILiveSession") as primary, patch("src.dialog.GeminiLiveSession") as fallback:
                primary.return_value.run = AsyncMock(side_effect=unavailable)
                fallback.return_value.run = AsyncMock()
                await dialog.run_gemini_live()
                primary.return_value.run.assert_awaited_once()
                if stopped:
                    fallback.assert_not_called()
                else:
                    fallback.return_value.run.assert_awaited_once_with(primary.return_value.run.call_args.args[0])
                    config, tools, audio, instructions, _ = fallback.call_args.args
                    self.assertEqual(config["gemini_live_voice"], "existing-voice")
                    self.assertEqual(config["live_provider"], "openai")
                    self.assertIn("Saved fact.", instructions)
                    self.assertEqual({tool.name for tool in tools}, {tool.name for tool in primary.call_args.kwargs["tools"]})
                    self.assertIsNot(audio, primary.call_args.args[1])
                self.assertIsNone(dialog.button.when_pressed)

    async def test_live_setup_uses_current_regular_prompt_with_memories(self):
        from src.conversation_manager import ConversationManager
        from src.gemini_live import build_setup, run_tool

        config = {"system_prompt": "Configured Cubie persona."}
        dialog = DialogManager.__new__(DialogManager)
        dialog.config = config
        dialog.button = SimpleNamespace(state=mock_aiy.board.ButtonState.DEPRESSED)
        dialog.leds = Mock()
        dialog.response_player = Mock()
        dialog.transcriber = SimpleNamespace(check_and_schedule_tasks=AsyncMock())
        with (
            patch("src.conversation_manager.WebSearcher"),
            patch("src.conversation_manager.ClaudeAIModel"),
            patch("src.conversation_manager.get_tool_usage_stats", return_value=None),
            patch("src.conversation_manager.get_current_datetime_english", return_value="Test time."),
            patch.object(ConversationManager, "load_facts", return_value=["Saved fact."]),
            patch.object(ConversationManager, "load_rules", return_value=["Saved rule."]),
        ):
            search_tool = SimpleNamespace(
                name="internet_search", description="Search the web", parameters=[], required=[],
                rule_instructions={
                    "russian": "Перед поиском скажи $tool_filler: Сейчас поищу$.",
                    "english": "Before searching say $tool_filler: Let me search$.",
                },
            )
            ordinary_tool = SimpleNamespace(
                name="example_tool", description="An example", parameters=[], required=[],
                rule_instructions={
                    "russian": "Ordinary tool instruction.",
                    "english": "Ordinary tool instruction.",
                },
            )
            manager = ConversationManager(
                config, Mock(), "UTC", enabled_tools=[search_tool, ordinary_tool]
            )
            dialog.conversation_manager = manager
            for language, fact in (
                ("ru", "First temporary fact."), ("en", "Updated temporary fact.")
            ):
                manager.optimize_prompt_internal_language = language
                manager.ephemeral_facts = [fact]
                regular_prompt = manager.get_system_prompt()
                expected = manager.get_system_prompt(native_audio=True)
                with patch("src.dialog.GeminiLiveSession") as live:
                    live.return_value.run = AsyncMock()
                    await dialog.run_gemini_live()
                live_config, live_tools, _, instructions, _ = live.call_args.args
                sent = build_setup(live_config, live_tools, instructions)
                prompt = sent["setup"]["systemInstruction"]["parts"][0]["text"]
                self.assertEqual(prompt.split("\nIn Live mode,", 1)[0], expected)
                self.assertIn("$tool_filler:", regular_prompt)
                self.assertNotIn("$tool_filler", prompt)
                self.assertNotIn("$lang:", prompt)
                self.assertIn("Call tools silently", prompt)
                self.assertIn("Ordinary tool instruction.", prompt)
                self.assertEqual(manager.get_system_prompt(), regular_prompt)
                for line in ("Test time.", "Configured Cubie persona.", "Saved fact.",
                             "Saved rule.", fact):
                    self.assertIn(line, prompt)
                if fact.startswith("Updated"):
                    self.assertNotIn("First temporary fact.", prompt)

            tool_map = {tool.name: tool for tool in live_tools}
            with (
                patch.object(manager, "save_facts") as save_facts,
                patch.object(manager, "save_rules") as save_rules,
            ):
                for call_id in ("1", "2"):
                    result = await run_tool(
                        {"id": call_id, "name": "cubie_remember", "args": {"text": "Loves maps."}},
                        tool_map,
                    )
                    self.assertEqual(result["response"]["result"], "Saved.")
                rule = "Use short examples."
                result = await run_tool(
                    {"id": "3", "name": "cubie_remember_rule", "args": {"text": rule}}, tool_map
                )
                self.assertEqual(result["response"]["result"], "Saved.")
                save_facts.assert_called_once_with(manager.facts)
                save_rules.assert_called_once_with(manager.rules)
                self.assertIn("Loves maps.", manager.get_system_prompt())
                self.assertIn(rule, manager.get_system_prompt())

            on_turn = live.call_args.kwargs["on_turn"]
            on_turn("We walked near the river.", "Sounds peaceful.")
            self.assertEqual(list(manager.message_history)[-2:], [
                {"role": "user", "content": "We walked near the river."},
                {"role": "assistant", "content": "Sounds peaceful."},
            ])

    def make_provider(self, provider="elevenlabs", model="eleven_multilingual_v2"):
        if provider == "yandex":
            engine = YandexTTSEngine.__new__(YandexTTSEngine)
            engine.use_async = True
            engine.lang_voices = {lang: "offline-voice" for lang in Language}
            engine.roles = {Tone.PLAIN: "neutral"}
            engine.yandex_tts_unsafe_mode = False
        else:
            engine = ElevenLabsTTSEngine.__new__(ElevenLabsTTSEngine)
            engine.model_id = model
            engine.voice_ids = {lang: "offline-voice" for lang in Language}
            engine.stability = 0.5
            engine.similarity_boost = 0.75
            engine.base_url = "https://offline.invalid"
            engine.query = {}
            engine.max_retries = 1
            engine._find_matching_history_item_async = AsyncMock(return_value=None)
            engine._find_matching_history_item = Mock(return_value=None)
            engine._convert_mp3_to_wav_async = AsyncMock()
            engine._convert_mp3_to_wav = Mock()
        engine.api_key = "offline-unused"
        return engine

    def provider_mocks(self):
        response = MagicMock()
        response.status = 200
        response.read = AsyncMock(return_value=b"offline-fixture")
        response.json = AsyncMock(return_value={"result": {"audioChunk": {
            "data": base64.b64encode(b"offline-fixture").decode()}}})
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=response)
        context.__aexit__ = AsyncMock(return_value=False)
        session = MagicMock()
        session.post.return_value = context
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=session)
        client.__aexit__ = AsyncMock(return_value=False)
        writer = MagicMock()
        writer.write = AsyncMock()
        file_context = MagicMock()
        file_context.__aenter__ = AsyncMock(return_value=writer)
        file_context.__aexit__ = AsyncMock(return_value=False)
        return session, client, file_context

    async def test_real_async_provider_payloads_use_the_selected_pause_format(self):
        cases = [
            ("yandex", None, "Before. <[small]> After."),
            ("elevenlabs", "eleven_multilingual_v2", 'Before. <break time="0.3s" /> After.'),
            ("elevenlabs", "eleven_flash_v2_5", 'Before. <break time="0.3s" /> After.'),
            ("elevenlabs", "eleven_v3", "Before. [short pause] After."),
            ("elevenlabs", "eleven_v4", "Before. [short pause] After."),
            ("elevenlabs", "unknown-model", "Before.   After."),
        ]
        for provider, model, expected in cases:
            with self.subTest(provider=provider, model=model):
                engine = self.make_provider(provider, model)
                session, client, file_context = self.provider_mocks()
                with patch("src.tts_engine.aiohttp.ClientSession", return_value=client), patch(
                    "src.tts_engine.aiofiles.open", return_value=file_context
                ), patch("src.tts_engine.log_tts_usage"):
                    self.assertTrue(await engine.synthesize_async(
                        session, "Before. <[small]> After.", "offline.wav", Tone.PLAIN, Language.ENGLISH,
                    ))
                session.post.assert_called_once()
                self.assertEqual(session.post.call_args.kwargs["json"]["text"], expected)
                if provider == "elevenlabs":
                    engine._find_matching_history_item_async.assert_awaited_once_with(session, expected, "offline-voice")

    async def test_mixed_language_stream_routes_actual_payloads_without_foreign_markup(self):
        from src.config import Config
        from src.conversation_manager import ConversationManager

        async def stream(messages):
            for chunk in ['$lang: ru$ Первое. <[sm', 'all]> Второе. $lang: en$ First. <[small]> Second.']:
                yield chunk

        model = Mock(spec=["get_response_async"])
        model.get_response_async = stream
        yandex = self.make_provider("yandex")
        eleven = self.make_provider()
        dialog = DialogManager.__new__(DialogManager)
        dialog.tts_engines = {Language.RUSSIAN: yandex, Language.ENGLISH: eleven}
        dialog.fallback_tts_engine = yandex
        session, client, file_context = self.provider_mocks()
        with (
            patch("src.conversation_manager.WebSearcher"),
            patch("src.conversation_manager.ClaudeAIModel"),
            patch("src.conversation_manager.get_tool_usage_stats", return_value=None),
            patch.object(ConversationManager, "load_facts", return_value=[]),
            patch.object(ConversationManager, "load_rules", return_value=[]),
            patch.object(ConversationManager, "save_rules"),
            patch("src.tts_engine.aiohttp.ClientSession", return_value=client),
            patch("src.tts_engine.aiofiles.open", return_value=file_context),
            patch("src.tts_engine.log_tts_usage"),
        ):
            manager = ConversationManager(Config(config_file="__missing__.json", user_config_file="__missing__.json",
                token_threshold=999999, sentence_buffer_max_length=500), model, timezone="UTC", tts_engine=yandex)
            async for batch in manager.get_response("Check"):
                for item in batch:
                    task, _ = dialog.create_synthesis_task(session, item, 1)
                    self.assertTrue(await task)
            self.assertNotIn("<[", manager.message_history[-1]["content"])
        payloads = [call.kwargs["json"]["text"] for call in session.post.call_args_list]
        self.assertEqual(payloads, [
            "Первое. <[small]> Второе.",
            'First. <break time="0.3s" /> Second.',
        ])

    def test_real_sync_payloads_and_sdk_preserve_provider_formats(self):
        text = "Before. <[small]> After."
        eleven = self.make_provider()
        with patch("src.tts_engine.requests.post") as post, patch(
            "builtins.open", mock_open()
        ), patch("src.tts_engine.os.remove"):
            post.return_value.content = b"offline-fixture"
            eleven.synthesize(text, "offline.wav", Tone.PLAIN, Language.ENGLISH)
        self.assertEqual(post.call_args.kwargs["json"]["text"], 'Before. <break time="0.3s" /> After.')
        yandex = self.make_provider("yandex")
        model = Mock()
        yandex.voice_model = Mock(return_value=model)
        with patch("src.tts_engine.log_tts_usage"):
            yandex.synthesize(text, "offline.wav", Tone.PLAIN, Language.RUSSIAN)
        model.synthesize.assert_called_once_with(text, raw_format=False)

    async def test_fallback_rerenders_the_original_canonical_text_for_both_directions(self):
        for fallback_provider in ("yandex", "elevenlabs"):
            with self.subTest(fallback_provider=fallback_provider):
                fallback = self.make_provider(fallback_provider)
                primary = self.make_tts_engine(success=False)
                primary.pause_format = "ssml" if fallback_provider == "yandex" else "yandex"
                session, client, file_context = self.provider_mocks()
                with patch("src.tts_engine.aiohttp.ClientSession", return_value=client), patch(
                    "src.tts_engine.aiofiles.open", return_value=file_context
                ), patch("src.tts_engine.log_tts_usage"):
                    self.assertTrue(await synthesize_with_fallback(
                        session, primary, fallback, "Before. <[small]> After.",
                        "offline.wav", Tone.PLAIN, Language.ENGLISH,
                    ))
                primary_text = primary.synthesize_async.await_args.args[1]
                fallback_text = session.post.call_args.kwargs["json"]["text"]
                yandex_text = "Before. <[small]> After."
                eleven_text = 'Before. <break time="0.3s" /> After.'
                self.assertEqual(primary_text, eleven_text if fallback_provider == "yandex" else yandex_text)
                self.assertEqual(fallback_text, yandex_text if fallback_provider == "yandex" else eleven_text)

    async def test_rendered_request_limits_never_split_an_ssml_tag(self):
        engine = self.make_provider()
        engine.max_text_length = lambda: 40
        session, client, file_context = self.provider_mocks()
        text = "First words " * 5 + "<[small]> " + "more words " * 5
        with patch("src.tts_engine.aiofiles.open", return_value=file_context), patch(
            "src.tts_synthesis.combine_audio_files"
        ):
            self.assertTrue(await synthesize_with_fallback(
                session, engine, self.make_tts_engine(), text, "offline.wav", Tone.PLAIN, Language.ENGLISH,
            ))
        payloads = [call.kwargs["json"]["text"] for call in session.post.call_args_list]
        self.assertGreater(len(payloads), 1)
        self.assertTrue(all(len(payload) <= 40 for payload in payloads))
        self.assertEqual(sum('<break time="0.3s" />' in payload for payload in payloads), 1)
        self.assertTrue(all(payload.count("<break") == payload.count("/>") for payload in payloads))
        self.assertEqual("".join(payloads).replace(" ", ""), engine.prepare_text(text).replace(" ", ""))

    async def test_pause_only_chunks_do_not_call_any_provider(self):
        primary = self.make_tts_engine()
        fallback = self.make_tts_engine()
        self.assertFalse(await synthesize_with_fallback(
            Mock(), primary, fallback, "<[small]>", "offline.wav", Tone.PLAIN, Language.ENGLISH,
        ))
        primary.synthesize_async.assert_not_awaited()
        fallback.synthesize_async.assert_not_awaited()

    async def test_tts_boundary_logs_one_error_even_when_primary_uses_fallback(self):
        primary = self.make_tts_engine(success=False)
        fallback = self.make_tts_engine()
        with self.assertLogs("src.response_metadata", level="ERROR") as captured:
            self.assertTrue(await synthesize_with_fallback(
                Mock(), primary, fallback, '$emotion:{"voice":invalid}$ Neutral reply.',
                "speech.wav", Tone.PLAIN, Language.ENGLISH,
            ))
        self.assertEqual([record.getMessage() for record in captured.records], [
            "Malformed service metadata removed: tag=emotion reason=invalid_json",
        ])

    async def test_split_model_response_reaches_actual_tts_without_metadata(self):
        from src.config import Config
        from src.conversation_manager import ConversationManager

        async def stream(messages):
            yield '$lang: en$ $emotion:{“light”:{“color”:[255,160,'
            yield '80]},“voice”:{“tone”:“plain”}} Neutral reply.'

        model = Mock(spec=["get_response_async"])
        model.get_response_async = stream
        with (
            patch("src.conversation_manager.WebSearcher"),
            patch("src.conversation_manager.ClaudeAIModel"),
            patch("src.conversation_manager.get_tool_usage_stats", return_value=None),
            patch.object(ConversationManager, "load_facts", return_value=[]),
            patch.object(ConversationManager, "load_rules", return_value=[]),
            patch.object(ConversationManager, "save_rules"),
        ):
            manager = ConversationManager(Config(
                config_file="__missing__.json", user_config_file="__missing__.json",
                token_threshold=999999,
            ), model, timezone="UTC", enabled_tools=[])
            dialog = DialogManager.__new__(DialogManager)
            primary = self.make_tts_engine(success=False)
            fallback = self.make_tts_engine()
            dialog.tts_engines = {Language.ENGLISH: primary, Language.RUSSIAN: primary}
            dialog.fallback_tts_engine = fallback
            session = Mock()
            with self.assertLogs("src.response_metadata", level="ERROR") as captured:
                async for batch in manager.get_response("Check"):
                    for item in batch:
                        task, info = dialog.create_synthesis_task(session, item, 1)
                        self.assertTrue(await task)
                        self.assertEqual(info["response_text"], "Neutral reply.")
            self.assertEqual(len(captured.records), 1)
            for engine in (primary, fallback):
                self.assertEqual(engine.synthesize_async.await_count, 1)
                self.assertEqual(engine.synthesize_async.await_args.args[1], "Neutral reply.")
            self.assertEqual(manager.message_history[-1]["content"].strip(), "Neutral reply.")

    async def test_actual_tts_engines_receive_only_speech_including_fallback(self):
        cases = [
            ('$lang: en$ $emotion:{“voice”:{“tone”:“plain”}} Neutral reply.', '  Neutral reply.'),
            ('$emotion:{"light":invalid} Neutral reply.', ' Neutral reply.'),
            ('Before. $emotion:{"light":', 'Before. '),
            ('$tool_filler: Please wait.$', 'Please wait.'),
            ('Prices are $5 and $10.', 'Prices are $5 and $10.'),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                primary = self.make_tts_engine(success=False)
                fallback = self.make_tts_engine()
                session = Mock()
                self.assertTrue(await synthesize_with_fallback(
                    session, primary, fallback, text, "speech.wav", Tone.PLAIN, Language.ENGLISH,
                ))
                for engine in (primary, fallback):
                    engine.synthesize_async.assert_awaited_once_with(
                        session, expected, "speech.wav", Tone.PLAIN, Language.ENGLISH,
                    )

    async def test_metadata_only_response_never_calls_tts(self):
        primary = self.make_tts_engine()
        fallback = self.make_tts_engine()
        self.assertFalse(await synthesize_with_fallback(
            Mock(), primary, fallback, '$emotion:{"light":', "speech.wav", Tone.PLAIN, Language.ENGLISH,
        ))
        primary.synthesize_async.assert_not_awaited()
        fallback.synthesize_async.assert_not_awaited()


    def make_tts_engine(self, max_length=-1, success=True):
        engine = Mock(spec=TTSEngine)
        engine.max_text_length.return_value = max_length
        engine.synthesize_async = AsyncMock(return_value=success)
        return engine

    def setUp(self):
        self.button = mock_aiy.board.Button()
        self.leds = mock_aiy.leds.Leds()
        self.tts_engines = Mock()
        self.fallback_tts_engine = Mock()
        self.conversation_manager = Mock()
        self.config = Mock()
        self.timezone = "UTC"

    def test_error_visual(self):
        error_visual(self.leds)
        self.leds.update.assert_called()
        self.assertEqual(self.leds.update.call_count, 2)

    def test_append_suffix(self):
        self.assertEqual(append_suffix("/path/to/file.wav", "_suffix"), "/path/to/file_suffix.wav")
        self.assertEqual(append_suffix("file.wav", "_suffix"), "file_suffix.wav")

    @patch('src.dialog.logger')
    @patch('aiohttp.ClientSession')
    async def test_synthesize_with_fallback_success(self, mock_session, mock_logger):
        tts_engine = self.make_tts_engine()
        fallback_tts_engine = self.make_tts_engine()

        result = await synthesize_with_fallback(mock_session, tts_engine, fallback_tts_engine, "Test text", "test.wav",
                                                Mock(), Mock())

        self.assertTrue(result)
        tts_engine.synthesize_async.assert_called_once()
        fallback_tts_engine.synthesize_async.assert_not_called()

    @patch('src.dialog.logger')
    @patch('aiohttp.ClientSession')
    async def test_synthesize_with_fallback_failure(self, mock_session, mock_logger):
        tts_engine = self.make_tts_engine(success=False)
        fallback_tts_engine = self.make_tts_engine(success=False)

        result = await synthesize_with_fallback(mock_session, tts_engine, fallback_tts_engine, "Test text", "test.wav",
                                                Mock(), Mock())

        self.assertFalse(result)
        tts_engine.synthesize_async.assert_called_once()
        fallback_tts_engine.synthesize_async.assert_called_once()

    async def test_yandex_fallback_splits_long_text_and_combines_in_order(self):
        texts = [
            "я" * 251,
            "Это длинное предложение без запятых. " * 20,
            "я" * 601,
        ]
        for text in texts:
            for primary_raises in (False, True):
                with self.subTest(text=text[:20], primary_raises=primary_raises):
                    primary = self.make_tts_engine(2500, success=False)
                    if primary_raises:
                        primary.synthesize_async.side_effect = RuntimeError("offline")
                    fallback = YandexTTSEngine.__new__(YandexTTSEngine)
                    fallback.yandex_tts_unsafe_mode = False
                    chunk_files = []

                    async def write_chunk(session, chunk, filename, tone, lang):
                        chunk_files.append(Path(filename))
                        Path(filename).write_text(chunk, encoding="utf-8")
                        return True

                    fallback._do_synthesize_async = AsyncMock(side_effect=write_chunk)

                    def combine(files, output):
                        Path(output).write_text(
                            " ".join(Path(file).read_text(encoding="utf-8") for file in files),
                            encoding="utf-8",
                        )

                    with tempfile.TemporaryDirectory() as directory:
                        output = str(Path(directory) / "speech.wav")
                        session = Mock()
                        with patch("src.tts_engine.log_tts_usage"), patch(
                            "src.tts_synthesis.combine_audio_files", side_effect=combine
                        ) as combine_audio:
                            result = await synthesize_with_fallback(
                                session, primary, fallback, text, output,
                                Tone.HAPPY, Language.RUSSIAN,
                            )

                        self.assertTrue(result)
                        primary.synthesize_async.assert_awaited_once_with(
                            session, text, output, Tone.HAPPY, Language.RUSSIAN
                        )
                        calls = fallback._do_synthesize_async.await_args_list
                        chunks = [call.args[1] for call in calls]
                        self.assertGreater(len(chunks), 1)
                        self.assertTrue(all(0 < len(chunk) <= 250 for chunk in chunks))
                        self.assertEqual("".join(chunks).replace(" ", ""), text.replace(" ", ""))
                        self.assertEqual(Path(output).read_text(encoding="utf-8"), " ".join(chunks))
                        self.assertTrue(all(call.args[0] is session for call in calls))
                        self.assertTrue(all(call.args[3:] == (Tone.HAPPY, Language.RUSSIAN) for call in calls))
                        combine_audio.assert_called_once_with([str(file) for file in chunk_files], output)
                        self.assertTrue(all(not file.parent.exists() for file in chunk_files))

    async def test_primary_splits_text_to_its_own_limit(self):
        primary = self.make_tts_engine(250)
        fallback = self.make_tts_engine()
        with patch("src.tts_synthesis.combine_audio_files") as combine_audio:
            result = await synthesize_with_fallback(
                Mock(), primary, fallback, "я" * 501, "speech.wav",
                Tone.PLAIN, Language.RUSSIAN,
            )

        self.assertTrue(result)
        self.assertEqual(
            [len(call.args[1]) for call in primary.synthesize_async.await_args_list],
            [250, 250, 1],
        )
        fallback.synthesize_async.assert_not_awaited()
        combine_audio.assert_called_once()

    async def test_fallback_preserves_short_and_unlimited_requests(self):
        for max_length, length in ((250, 249), (250, 250), (5000, 601), (-1, 601), (0, 601)):
            with self.subTest(max_length=max_length, length=length):
                primary = self.make_tts_engine(success=False)
                fallback = self.make_tts_engine(max_length)
                session = Mock()
                text = "я" * length
                with patch("src.tts_synthesis.combine_audio_files") as combine_audio:
                    result = await synthesize_with_fallback(
                        session, primary, fallback, text, "speech.wav",
                        Tone.PLAIN, Language.RUSSIAN,
                    )

                self.assertTrue(result)
                fallback.synthesize_async.assert_awaited_once_with(
                    session, text, "speech.wav", Tone.PLAIN, Language.RUSSIAN
                )
                combine_audio.assert_not_called()

    async def test_failed_or_cancelled_chunk_is_not_combined_and_temp_files_are_removed(self):
        for failure in (False, RuntimeError("offline"), asyncio.CancelledError()):
            with self.subTest(failure=failure):
                primary = self.make_tts_engine(success=False)
                fallback = self.make_tts_engine(250)
                chunk_files = []

                async def synthesize_chunk(session, text, filename, tone, lang):
                    chunk_files.append(Path(filename))
                    Path(filename).write_bytes(b"audio")
                    if len(chunk_files) == 2:
                        if isinstance(failure, BaseException):
                            raise failure
                        return failure
                    return True

                fallback.synthesize_async.side_effect = synthesize_chunk
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "speech.wav"
                    output.write_bytes(b"existing")
                    with patch("src.tts_synthesis.combine_audio_files") as combine_audio:
                        synthesis = synthesize_with_fallback(
                            Mock(), primary, fallback, "я" * 601, str(output),
                            Tone.PLAIN, Language.RUSSIAN,
                        )
                        if isinstance(failure, asyncio.CancelledError):
                            with self.assertRaises(asyncio.CancelledError):
                                await synthesis
                        else:
                            self.assertFalse(await synthesis)

                    combine_audio.assert_not_called()
                    self.assertEqual(len(chunk_files), 2)
                    self.assertTrue(all(not file.parent.exists() for file in chunk_files))
                    self.assertEqual(output.read_bytes(), b"existing")


class TestDialogManager(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.button = mock_aiy.board.Button()
        self.leds = mock_aiy.leds.Leds()
        self.tts_engines = Mock()
        self.fallback_tts_engine = Mock()
        self.conversation_manager = Mock()
        self.config = Mock()
        self.timezone = "UTC"
        self.response_player = Mock()

        # Mock SpeechTranscriber
        self.speech_transcriber_patcher = patch('src.dialog.SpeechTranscriber')
        self.combine_audio_files_patcher = patch('src.tools.combine_audio_files', return_value=None)

        self.mock_speech_transcriber = self.speech_transcriber_patcher.start()
        self.mock_combine_audio_files = self.combine_audio_files_patcher.start()

        self.dialog_manager = DialogManager(self.button, self.leds, self.tts_engines, self.fallback_tts_engine,
                                            self.conversation_manager, self.config, self.timezone, self.response_player)

    def tearDown(self):
        self.speech_transcriber_patcher.stop()
        self.combine_audio_files_patcher.stop()

    async def test_job_notice_waits_for_idle_and_marks_only_after_enqueue(self):
        manager = self.dialog_manager
        manager.button = SimpleNamespace(state=mock_aiy.board.ButtonState.DEPRESSED)
        manager.response_player.is_playing.return_value = False
        manager.async_jobs = Mock()
        job = {"id": "test", "state": "complete"}
        manager.async_jobs.store.next_notice.side_effect = lambda exclude=(): None if job["id"] in exclude else job
        manager.job_notifier = AsyncMock(return_value=False)
        manager.config.get.return_value = "ru"
        manager._check_job_notice(False)
        self.assertIsNone(manager.job_notice_task)
        manager._check_job_notice(True)
        await manager.job_notice_task
        manager.async_jobs.store.mark_notified.assert_not_called()
        manager.next_notice_check = 0
        manager.job_notifier.return_value = True
        manager._check_job_notice(True)
        manager.job_notifier.assert_awaited_once()  # failed notice is cooling down
        manager.next_notice_check = 0
        manager.notice_retry_after["test"] = 0
        manager._check_job_notice(True)
        await manager.job_notice_task
        manager.async_jobs.store.mark_notified.assert_called_once_with("test")
        manager.job_idle = True
        # On the physical Pi the AIY button begins in UNKNOWN until first edge.
        manager.button.state = "UNKNOWN"
        self.assertTrue(manager._can_play_job_notice())
        manager.button.state = mock_aiy.board.ButtonState.PRESSED
        self.assertFalse(manager._can_play_job_notice())
        manager.job_idle = False
        self.assertFalse(manager._can_play_job_notice())

    async def test_external_notice_uses_natural_answer_and_rechecks_manual_claim(self):
        from src.async_jobs import JobStore
        from tempfile import TemporaryDirectory
        manager = self.dialog_manager
        manager.button = SimpleNamespace(state=mock_aiy.board.ButtonState.DEPRESSED)
        manager.response_player.is_playing.return_value = False
        manager.job_idle = True
        manager.config = {"muse_enabled": True, "muse_eligible_adult_device": True, "muse_name": "Степанида"}
        manager.tts_engines = {Language.RUSSIAN: Mock()}
        with TemporaryDirectory() as directory:
            store = JobStore(Path(directory) / "jobs.db")
            rid = store.submit("muse_task")
            store.transition(rid, "queued", "complete", "Полный исходный ответ, ссылки и детали.")
            manager.async_jobs = SimpleNamespace(store=store)
            async def stream(job):
                yield "Степанида говорит: будет дождь."
            manager.conversation_manager.stream_background_answer = stream
            job = store.get(rid)

            async def synth(*args):
                self.assertEqual(args[3], "Степанида говорит: будет дождь.")
                store.read_answer(rid)
                return True

            with patch("src.dialog.synthesize_with_fallback", AsyncMock(side_effect=synth)) as synthesis:
                await manager._announce_job(job)
                self.assertEqual(store.get(rid)["notified"], 0)
                self.assertFalse(store.notice_pending(rid))
                store.finish_manual_reads("Степанида говорит: будет дождь.", manager.config, delivered=True)
                self.assertEqual(store.get(rid)["notified"], 1)
                await manager._announce_job(job)
                synthesis.assert_awaited_once()
                manager.response_player.add.assert_not_called()

    async def test_shared_synthesis_queue_keeps_one_tts_request_active(self):
        manager = self.dialog_manager
        manager.tts_engines = {Language.RUSSIAN: Mock()}
        started, release = asyncio.Event(), asyncio.Event()
        active = 0
        calls = []
        async def synth(*args):
            nonlocal active
            active += 1
            self.assertEqual(active, 1)
            calls.append(args[3])
            try:
                if len(calls) == 1:
                    started.set()
                    await release.wait()
                return True
            finally:
                active -= 1
        with patch("src.dialog.synthesize_with_fallback", AsyncMock(side_effect=synth)):
            a, _ = manager.create_synthesis_task(Mock(), {"text":"Первый.", "emotion":None,"language":"ru"},1)
            b, _ = manager.create_synthesis_task(Mock(), {"text":"Второй.", "emotion":None,"language":"ru"},2)
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.sleep(0)
            self.assertEqual(calls, ["Первый."])
            release.set()
            await asyncio.gather(a,b)
            self.assertEqual(calls, ["Первый.","Второй."])

    async def test_external_stream_enqueues_first_while_second_synthesizes_and_button_stops(self):
        from src.async_jobs import JobStore
        from tempfile import TemporaryDirectory
        manager = self.dialog_manager
        manager.button = SimpleNamespace(state=mock_aiy.board.ButtonState.DEPRESSED)
        manager.response_player.is_playing.return_value = False
        manager.job_idle = True
        manager.config = {"muse_enabled": True, "muse_eligible_adult_device": True, "muse_name": "Степанида"}
        manager.tts_engines = {Language.RUSSIAN: Mock()}
        with TemporaryDirectory() as directory:
            store = JobStore(Path(directory) / "jobs.db")
            rid = store.submit("muse_task")
            store.transition(rid, "queued", "complete", "Полный исходный ответ.")
            manager.async_jobs = SimpleNamespace(store=store)
            async def stream(job):
                yield "Степанида говорит: будет дождь."
                yield "Возьми зонт."
                yield "Третий фрагмент."
            manager.conversation_manager.stream_background_answer = stream
            second_started = asyncio.Event()
            synthesizing = 0
            max_parallel = 0
            calls = []
            async def synth(*args):
                nonlocal synthesizing, max_parallel
                synthesizing += 1
                max_parallel = max(max_parallel, synthesizing)
                text = args[3]
                calls.append(text)
                try:
                    if len(calls) == 2:
                        self.assertEqual(manager.response_player.add.call_count, 1)
                        second_started.set()
                        await asyncio.Future()
                    return True
                finally:
                    synthesizing -= 1
            with patch("src.dialog.synthesize_with_fallback", AsyncMock(side_effect=synth)):
                manager.job_notice_task = asyncio.create_task(manager._announce_job(store.get(rid)))
                await asyncio.wait_for(second_started.wait(), timeout=2)
                manager.button.state = mock_aiy.board.ButtonState.PRESSED
                manager._check_job_notice(False)
                await asyncio.gather(manager.job_notice_task, return_exceptions=True)
                self.assertEqual(max_parallel, 1)
                self.assertEqual(len(calls), 2)
                self.assertEqual(manager.response_player.add.call_count, 1)
                self.assertEqual(store.get(rid)["notified"], 1)

    async def test_process_completed_tasks(self):
        mock_task1 = asyncio.get_running_loop().create_future()
        mock_task1.set_result(True)
        mock_task2 = asyncio.get_running_loop().create_future()
        mock_task2.set_result(True)

        synthesis_tasks = [(mock_task1, {"emo": None, "audio_file_name": "test1.wav", "response_text": "Test 1"}),
                           (mock_task2, {"emo": None, "audio_file_name": "test2.wav", "response_text": "Test 2"})]

        next_response_index = await self.dialog_manager.process_completed_tasks(synthesis_tasks, 0)

        self.assertEqual(next_response_index, 2)
        # mock_task1.result.assert_called()
        # mock_task2.result.assert_called()

    async def test_process_completed_tasks_skips_stale_pre_tool_speech(self):
        task = asyncio.get_running_loop().create_future()
        task.set_result(True)
        response_info = {
            "emo": None,
            "audio_file_name": "stale.wav",
            "response_text": "Let me look.",
            "skip_playback": True,
        }

        next_response_index = await self.dialog_manager.process_completed_tasks(
            [(task, response_info)], 0
        )

        self.assertEqual(next_response_index, 1)
        self.dialog_manager.response_player.add.assert_not_called()

    async def test_process_completed_tasks_accepts_cancelled_filler(self):
        task = asyncio.get_running_loop().create_future()
        task.cancel()

        next_response_index = await self.dialog_manager.process_completed_tasks(
            [
                (
                    task,
                    {
                        "emo": None,
                        "audio_file_name": "cancelled.wav",
                        "response_text": "Let me look.",
                    },
                )
            ],
            0,
        )

        self.assertEqual(next_response_index, 1)
        self.dialog_manager.response_player.add.assert_not_called()

    async def test_discard_pending_tool_fillers_leaves_regular_speech_running(self):
        filler_task = asyncio.get_running_loop().create_future()
        regular_task = asyncio.get_running_loop().create_future()
        filler_info = {TOOL_FILLER_RESPONSE_KEY: True}
        regular_info = {TOOL_FILLER_RESPONSE_KEY: False}

        discarded = self.dialog_manager._discard_pending_tool_fillers(
            [(filler_task, filler_info), (regular_task, regular_info)]
        )

        self.assertEqual(discarded, 1)
        self.assertTrue(filler_task.cancelled())
        self.assertTrue(filler_info["skip_playback"])
        self.assertFalse(regular_task.cancelled())
        self.assertNotIn("skip_playback", regular_info)

    async def test_cleaning_routine(self):
        self.dialog_manager.conversation_manager.process_and_clean = AsyncMock()
        await self.dialog_manager.cleaning_routine()
        self.dialog_manager.conversation_manager.process_and_clean.assert_called_once()

    async def test_handle_successful_synthesis(self):
        response_info = {"emo": None, "audio_file_name": "test.wav", "response_text": "Test"}

        # Test that add() is called on the response player
        self.dialog_manager.handle_successful_synthesis(response_info)
        self.dialog_manager.response_player.add.assert_called_once_with((
            response_info["emo"],
            response_info["audio_file_name"],
            response_info["response_text"]
        ))

    @patch('aiohttp.ClientSession')
    async def test_main_loop_async(self, mock_session):
        self.dialog_manager.conversation_manager.save_dialog = Mock()
        self.dialog_manager.transcriber.transcribe_speech = AsyncMock(return_value="Test input")
        self.dialog_manager.process_ai_response = AsyncMock()

        # Make the main loop run only once
        async def mock_main_loop():
            self.dialog_manager.conversation_manager.save_dialog()
            await self.dialog_manager.transcriber.transcribe_speech(None)
            await self.dialog_manager.process_ai_response(mock_session, "Test input")
            raise Exception("Stop loop")

        self.dialog_manager.main_loop_async = mock_main_loop

        with self.assertRaises(Exception):
            await self.dialog_manager.main_loop_async()

        self.dialog_manager.conversation_manager.save_dialog.assert_called_once()
        self.dialog_manager.transcriber.transcribe_speech.assert_called_once()
        self.dialog_manager.process_ai_response.assert_called_once()

    @patch('aiohttp.ClientSession')
    async def test_process_ai_response(self, mock_session):
        async def mock_get_response(text):
            yield [{"text": "Test response", "emotion": None, "language": "en"}]

        self.dialog_manager.conversation_manager.get_response = mock_get_response
        self.dialog_manager.create_synthesis_task = Mock(return_value=(AsyncMock(), {}))
        self.dialog_manager.process_completed_tasks = AsyncMock(return_value=1)

        with patch("src.dialog.save_to_conversation", new=AsyncMock()):
            await self.dialog_manager.process_ai_response(mock_session, "Test input")

        self.dialog_manager.create_synthesis_task.assert_called_once()
        self.dialog_manager.process_completed_tasks.assert_called_once()
        self.dialog_manager.response_player.begin_response.assert_called_once()
        self.dialog_manager.response_player.finish_response.assert_called_once_with(completed=True)


if __name__ == '__main__':
    unittest.main()
