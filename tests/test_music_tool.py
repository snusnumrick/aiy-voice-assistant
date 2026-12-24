import asyncio
import base64
import json
import os
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from src.config import Config
from src.music_lights import analyze_music_audio
from src.music_tool import (
    ElevenLabsMusicTool,
    GeminiMusicTool,
    MiniMaxMusicTool,
    MusicTool,
    create_music_tool,
    normalize_music_provider,
)


class TestMusicToolFactory(unittest.TestCase):
    def _config(self, **kwargs):
        return Config(
            config_file="__missing_config__.json",
            user_config_file="__missing_user__.json",
            **kwargs,
        )

    @patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
    def test_factory_defaults_to_minimax(self, _mock_discover):
        tool = create_music_tool(self._config(), response_player=MagicMock())
        self.assertIsInstance(tool, MiniMaxMusicTool)
        self.assertIsInstance(tool, MusicTool)

    @patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
    def test_factory_uses_gemini_provider(self, _mock_discover):
        tool = create_music_tool(
            self._config(music_tool_provider="gemini"),
            response_player=MagicMock(),
        )
        self.assertIsInstance(tool, GeminiMusicTool)
        self.assertIsInstance(tool, MusicTool)

    def test_normalize_music_provider_accepts_lyria_alias(self):
        self.assertEqual(normalize_music_provider("lyria"), "gemini")

    @patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
    def test_exposes_generation_and_saved_music_tools(self, _mock_discover):
        tool = create_music_tool(self._config(), response_player=MagicMock())
        self.assertEqual(
            [definition.name for definition in tool.tool_definitions()],
            ["generate_music", "play_music"],
        )

    @patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
    def test_claude_schema_includes_style_constraints_for_both_providers(self, _mock_discover):
        from src.ai_models_with_tools import ClaudeAIModelWithTools

        for provider in ("minimax", "gemini", "elevenlabs", "mureka"):
            with self.subTest(provider=provider):
                tool = create_music_tool(
                    self._config(music_tool_provider=provider), response_player=MagicMock()
                )
                definition = tool.tool_definition()
                schema = ClaudeAIModelWithTools._create_tools_description([definition])[0]
                self.assertIn("no artist or band names", schema["description"])
                prompt = schema["input_schema"]["properties"]["prompt"]["description"]
                self.assertIn("generate_lyrics intent", prompt)
                self.assertIn("before the first call", prompt)
                self.assertIn("separate lyrics parameter", prompt)
                self.assertIn("Перед самым первым вызовом", definition.rule_instructions["russian"])
                self.assertIn("Before the very first call", definition.rule_instructions["english"])


class TestSavedMusicLibrary(unittest.TestCase):
    def _tool(self, music_dir, response_player=None):
        config = Config(
            config_file="__missing_config__.json",
            user_config_file="__missing_user__.json",
        )
        with patch("src.music_tool.MusicTool._discover_music_folder", return_value=music_dir):
            return MiniMaxMusicTool(config, response_player or MagicMock())

    def test_empty_query_plays_newest_saved_wav(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            music_dir = Path(temp_dir)
            old_song = music_dir / "old_song.wav"
            new_song = music_dir / "homework_pop.wav"
            old_song.write_bytes(b"old")
            new_song.write_bytes(b"new")
            os.utime(old_song, (1, 1))
            os.utime(new_song, (2, 2))
            player = MagicMock()
            tool = self._tool(music_dir, player)

            result = asyncio.run(tool.play_music_async({}))

            self.assertEqual(result, "Saved music queued after your spoken response: homework_pop")
            player.add_music.assert_called_once_with(
                (None, str(new_song), "saved music: homework_pop")
            )

    def test_query_filters_saved_music_by_filename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            music_dir = Path(temp_dir)
            (music_dir / "bedtime_lullaby.wav").write_bytes(b"lullaby")
            expected = music_dir / "homework_pop.wav"
            expected.write_bytes(b"pop")
            player = MagicMock()
            tool = self._tool(music_dir, player)

            result = asyncio.run(tool.play_music_async({"query": "homework"}))

            self.assertEqual(result, "Saved music queued after your spoken response: homework_pop")
            self.assertEqual(player.add_music.call_args.args[0][1], str(expected))

    def test_list_does_not_queue_audio(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            music_dir = Path(temp_dir)
            (music_dir / "song.wav").write_bytes(b"song")
            player = MagicMock()
            tool = self._tool(music_dir, player)

            result = asyncio.run(tool.play_music_async({"action": "list"}))

            self.assertEqual(result, "Saved music (1 shown): song")
            player.add_music.assert_not_called()


class TestAutomaticMusicLights(unittest.TestCase):
    def _tool(self, directory, **settings):
        config = Config(config_file="__missing_config__.json",
                        user_config_file="__missing_user__.json", **settings)
        with patch("src.music_tool.MusicTool._discover_music_folder", return_value=directory):
            return MiniMaxMusicTool(config, MagicMock())

    def _write_wav(self, path):
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(8000)
            audio.writeframes(b"\x00\x10\x00\xf0" * 8000)

    def test_saved_song_gets_automatic_timeline_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            song = Path(directory) / "song.wav"
            self._write_wav(song)
            tool = self._tool(Path(directory))
            emotion = {"voice": {"tone": "happy"}}
            tool._queue_existing_audio(song, emotion)
            queued = tool.response_player.add_music.call_args.args[0]
            self.assertEqual(queued[0]["voice"], emotion["voice"])
            self.assertEqual(queued[0]["light_track"][0]["time"], 0)
            self.assertEqual(queued[0]["light_track"][-1]["time"], 2)
            self.assertNotIn("light_track", emotion)
            self.assertTrue(Path(str(song) + ".light.json").exists())

    def test_generated_song_gets_timeline_from_decoded_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            song = Path(directory) / "song.mp3"
            song.write_bytes(b"provider mp3")
            tool = self._tool(Path(directory))
            decoded = MagicMock()
            decoded.export.side_effect = lambda path, format: self._write_wav(path)
            with patch("src.music_tool.HAS_PYDUB", True), \
                    patch("src.music_tool.shutil.which", return_value=None), \
                    patch("src.music_tool.AudioSegment") as segment:
                segment.from_mp3.return_value = decoded
                tool._queue_generated_audio(song, None)
            queued = tool.response_player.add_music.call_args.args[0]
            self.assertEqual(queued[1], str(song.with_suffix(".wav")))
            self.assertEqual(queued[0]["light_track"][-1]["time"], 2)
            self.assertTrue(Path(str(song) + ".light.json").exists())

    def test_generated_mp3_uses_direct_ffmpeg_without_pydub(self):
        with tempfile.TemporaryDirectory() as directory:
            song = Path(directory) / "song.mp3"
            song.write_bytes(b"provider mp3")
            tool = self._tool(Path(directory))
            with patch("src.music_tool.shutil.which", return_value="/usr/bin/ffmpeg"), \
                    patch("src.music_tool.subprocess.run") as run, \
                    patch("src.music_tool.AudioSegment") as segment:
                run.side_effect = lambda args, **kwargs: self._write_wav(args[-1])
                tool._queue_generated_audio(song, None)
            self.assertIn("pcm_s16le", run.call_args.args[0])
            segment.from_mp3.assert_not_called()
            self.assertEqual(tool.response_player.add_music.call_args.args[0][1],
                             str(song.with_suffix(".wav")))

    def test_lights_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            song = Path(directory) / "song.wav"
            self._write_wav(song)
            tool = self._tool(Path(directory), music_lights_enabled=False)
            with patch("src.music_tool.load_or_generate_light_track") as analyze:
                tool._queue_existing_audio(song, None)
            analyze.assert_not_called()
            self.assertIsNone(tool.response_player.add_music.call_args.args[0][0])

    def test_analysis_failure_keeps_song_and_original_light(self):
        with tempfile.TemporaryDirectory() as directory:
            song = Path(directory) / "song.wav"
            self._write_wav(song)
            tool = self._tool(Path(directory))
            emotion = {"light": {"color": [0, 0, 255]}}
            with patch("src.music_tool.load_or_generate_light_track", side_effect=ValueError):
                tool._queue_existing_audio(song, emotion)
            tool.response_player.add_music.assert_called_once_with(
                (emotion, str(song), "saved music: song")
            )

    def test_saved_and_generated_analysis_overlaps_design_and_uses_finished_plan(self):
        for generated in (False, True):
            with self.subTest(generated=generated), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                tool = self._tool(folder)
                wav = folder / "song.wav"
                self._write_wav(wav)
                song = folder / "song.mp3" if generated else wav
                if generated:
                    song.write_bytes(b"provider mp3")
                original = song.read_bytes()
                plan = {"segments": [{"start": 0, "color": [255, 0, 0], "pulse": "steady"}]}

                async def run():
                    loop = asyncio.get_running_loop()
                    audio_done = loop.create_future()
                    design_started = threading.Event()

                    async def design(path, config):
                        self.assertEqual(path, song)
                        design_started.set()
                        # Sequential design -> analysis would time out here.
                        await asyncio.wait_for(audio_done, timeout=2)
                        tool.response_player.add_music.assert_not_called()
                        source = song.stat()
                        Path(str(song) + ".light-plan.json").write_text(json.dumps({
                            "source": {"size": source.st_size, "mtime_ns": source.st_mtime_ns},
                            "plan": plan,
                        }))

                    def analyze(path):
                        self.assertTrue(design_started.is_set())
                        tool.response_player.add_music.assert_not_called()
                        result = analyze_music_audio(path)
                        loop.call_soon_threadsafe(audio_done.set_result, None)
                        return result

                    with patch("src.music_tool.prepare_light_design", side_effect=design), \
                            patch("src.music_tool.analyze_music_audio", side_effect=analyze) as measured, \
                            patch("src.music_lights.analyze_music_audio", side_effect=AssertionError("repeated analysis")):
                        if generated:
                            with patch.object(tool, "_process_generated_audio", return_value=song) as save, \
                                    patch.object(tool, "_decode_generated_audio", return_value=wav) as decode:
                                self.assertEqual(await tool._process_generated_audio_async(
                                    audio_data=b"mp3", prompt="style"
                                ), song)
                            self.assertFalse(save.call_args.kwargs["queue_audio"])
                            decode.assert_called_once_with(song)
                        else:
                            result = await tool.play_music_async({})
                            self.assertIn("Saved music queued", result)
                    measured.assert_called_once_with(wav)

                asyncio.run(run())
                queued = tool.response_player.add_music.call_args.args[0]
                self.assertEqual(queued[1], str(wav))
                self.assertEqual(queued[0]["light_track"][0]["color"], [255, 0, 0])
                cached = json.loads(Path(str(song) + ".light.json").read_text())
                self.assertEqual(cached["source"]["plan"], plan)
                self.assertEqual(song.read_bytes(), original)

    def test_async_cached_playback_skips_audio_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            song = Path(directory) / "song.wav"
            self._write_wav(song)
            tool = self._tool(Path(directory))
            tool._queue_existing_audio(song, None)
            expected = tool.response_player.add_music.call_args.args[0]
            tool.response_player.reset_mock()
            with patch("src.music_tool.analyze_music_audio", side_effect=AssertionError("cache miss")), \
                    patch("src.music_lights.analyze_music_audio", side_effect=AssertionError("cache miss")):
                result = asyncio.run(tool.play_music_async({}))
            self.assertIn("Saved music queued", result)
            tool.response_player.add_music.assert_called_once_with(expected)

    def test_async_analysis_failure_preserves_playback_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            song = Path(directory) / "song.wav"
            self._write_wav(song)
            tool = self._tool(Path(directory))
            emotion = {"light": {"color": [0, 0, 255]}}
            with patch("src.music_tool.analyze_music_audio", side_effect=ValueError) as analyze, \
                    patch("src.music_lights.analyze_music_audio", side_effect=AssertionError("repeated analysis")):
                result = asyncio.run(tool.play_music_async({"emotion": emotion}))
            self.assertIn("Saved music queued", result)
            analyze.assert_called_once()
            tool.response_player.add_music.assert_called_once_with(
                (emotion, str(song), "saved music: song")
            )


class TestMusicMetadata(unittest.TestCase):
    def test_readable_lyrics_removes_tags_and_preserves_stanzas(self):
        source = '[Verse]\nСЕрый подъЕЗД.\n\nДЕвочка: "СТОЙ!"\nпоДАрок'
        self.assertEqual(
            MusicTool._readable_lyrics(source),
            'Серый подъезд.\n\nДевочка: "Стой!"\nПодарок',
        )

    def test_stress_capitals_inside_sentences_are_removed(self):
        self.assertEqual(
            MusicTool._readable_lyrics('МАма ПРЯчет РУки. ПУдель беЖИТ.\nМАма: «Я не моГУ…»\nВ Этом ДОМе Окурок.'),
            'Мама прячет руки. Пудель бежит.\nМама: «Я не могу…»\nВ этом доме окурок.',
        )

    def test_section_tags_become_blank_lines(self):
        self.assertEqual(
            MusicTool._readable_lyrics("[Verse]\nFirst line\n[Chorus]\nSecond line\n\n[Outro]\nLast line"),
            "First line\n\nSecond line\n\nLast line",
        )

    @patch("src.music_tool.MP3")
    @patch("src.music_tool.AudioSegment")
    @patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
    def test_duration_metadata_never_decodes_audio(self, _discover, segment, mp3):
        from mutagen.id3 import ID3

        mp3.return_value.info.length = 195.030188
        tool = MiniMaxMusicTool(Config(config_file="__missing_config__.json",
                                       user_config_file="__missing_user__.json"), MagicMock())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.mp3"
            path.write_bytes(b"")
            tool._add_mp3_metadata(path, "style", "Lyrics", title="Song")
            self.assertEqual(str(ID3(path)["TLEN"]), "195030")
        segment.from_mp3.assert_not_called()

    @patch("src.music_tool.HAS_PYDUB", False)
    @patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
    def test_title_language_and_lyrics(self, _discover):
        from mutagen.id3 import ID3

        config = Config(config_file="__missing_config__.json", user_config_file="__missing_user__.json")
        tool = MiniMaxMusicTool(config, MagicMock())
        for lyrics, title, expected_title, language in (
            ("[Verse]\nТвой поДАрок\nВторая строка", "Подарок", "Подарок", "rus"),
            ("[Verse]\nТвой поДАрок", "", "Твой подарок", "rus"),
            ("[Verse]\nA quiet morning", "Morning", "Morning", "eng"),
            ("", "", "Generated instrumental", None),
        ):
            with self.subTest(title=title, lyrics=lyrics), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "test.mp3"
                path.write_bytes(b"")
                tool._add_mp3_metadata(path, "Long style description", lyrics, title=title)
                tags = ID3(path)
                self.assertEqual(str(tags["TIT2"]), expected_title)
                self.assertIn("Long style description", str(tags.getall("COMM")[0]))
                frames = tags.getall("USLT")
                if language:
                    self.assertEqual(frames[0].lang, language)
                    self.assertEqual(frames[0].text, tool._readable_lyrics(lyrics))
                else:
                    self.assertEqual(frames, [])


class TestMiniMaxMusicTool(unittest.TestCase):
    def _config(self, **kwargs):
        return Config(
            config_file="__missing_config__.json",
            user_config_file="__missing_user__.json",
            **kwargs,
        )

    @patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
    @patch("src.music_tool.MiniMaxMusicTool._process_generated_audio_async", return_value=Path("/tmp/out.mp3"))
    @patch("src.music_tool.aiohttp.ClientSession.get")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_generate_music_uses_minimax_endpoint(
        self,
        mock_post,
        mock_get,
        _mock_process_audio,
        _mock_discover,
    ):
        mock_post_response = AsyncMock()
        mock_post_response.raise_for_status = MagicMock()
        mock_post_response.text.return_value = (
            '{"data": {"audio": "https://example.com/generated.mp3"}, "base_resp": {"status_code": 0}}'
        )
        mock_post.return_value.__aenter__.return_value = mock_post_response

        mock_get_response = AsyncMock()
        mock_get_response.raise_for_status = MagicMock()
        mock_get_response.read.return_value = b"fake-mp3"
        mock_get.return_value.__aenter__.return_value = mock_get_response

        with patch.dict("os.environ", {"MINIMAX_API_KEY": "test-minimax-key"}, clear=False):
            tool = MiniMaxMusicTool(self._config(minimax_music_model="music-2.6-free"), MagicMock())
            result = asyncio.run(
                tool.generate_music_async(
                    {
                        "prompt": "Upbeat electronic music with warm synths",
                        "model": "music-2.6-pro",
                    }
                )
            )

        self.assertEqual(
            result,
            "Music generated and playing. Download URL (valid 24h): "
            "https://example.com/generated.mp3\nLocal MP3: /tmp/out.mp3",
        )
        called_url = mock_post.call_args.args[0]
        self.assertEqual(called_url, "https://api.minimax.io/v1/music_generation")
        self.assertEqual(
            mock_post.call_args.kwargs["headers"]["Authorization"],
            "Bearer test-minimax-key",
        )
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], "music-2.6-pro")


class TestGeminiMusicTool(unittest.TestCase):
    def _config(self, **kwargs):
        return Config(
            config_file="__missing_config__.json",
            user_config_file="__missing_user__.json",
            **kwargs,
        )

    @patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
    @patch("src.music_tool.GeminiMusicTool._process_generated_audio_async", return_value=Path("/tmp/gemini.mp3"))
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_generate_music_uses_gemini_model_override(
        self,
        mock_post,
        _mock_process_audio,
        _mock_discover,
    ):
        audio_b64 = base64.b64encode(b"fake-audio").decode("ascii")
        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.text.return_value = json.dumps(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "data": audio_b64,
                                        "mimeType": "audio/mpeg",
                                    }
                                },
                                {"text": "Generated chorus"},
                            ]
                        }
                    }
                ]
            }
        )
        mock_post.return_value.__aenter__.return_value = mock_response

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-gemini-key"}, clear=False):
            tool = GeminiMusicTool(
                self._config(gemini_music_model="lyria-3-pro-preview"),
                MagicMock(),
            )
            result = asyncio.run(
                tool.generate_music_async(
                    {
                        "prompt": "Dreamy ambient music with airy vocals",
                        "model": "lyria-3-clip-preview",
                    }
                )
            )

        self.assertEqual(
            result,
            "Music generated and playing. Local MP3: /tmp/gemini.mp3\n"
            "Generated lyrics/description:\nGenerated chorus",
        )
        called_url = mock_post.call_args.args[0]
        self.assertIn("/v1beta/models/lyria-3-clip-preview:generateContent", called_url)
        self.assertEqual(
            mock_post.call_args.kwargs["headers"]["x-goog-api-key"],
            "test-gemini-key",
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"],
            "Dreamy ambient music with airy vocals",
        )


class TestElevenLabsMusicTool(unittest.TestCase):
    def setUp(self):
        sleep = patch("src.tools.asyncio.sleep", new_callable=AsyncMock)
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)
        self.discover = patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
        self.discover.start()
        self.addCleanup(self.discover.stop)
        self.env = patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test-key"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def _tool(self, **kwargs):
        return create_music_tool(
            Config(config_file="__missing_config__.json", user_config_file="__missing_user__.json",
                   music_tool_provider="elevenlabs", **kwargs),
            MagicMock(),
        )

    def test_factory_and_aliases(self):
        self.assertIsInstance(self._tool(), ElevenLabsMusicTool)
        for alias in ("ElevenLabs", "eleven labs", "eleven_labs"):
            self.assertEqual(normalize_music_provider(alias), "elevenlabs")

    @patch("src.music_tool.ElevenLabsMusicTool._process_generated_audio_async", return_value=Path("/tmp/song.mp3"))
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_generation_preserves_lyrics_and_processes_binary_audio(self, post, process):
        response = AsyncMock()
        response.raise_for_status = MagicMock()
        response.status = 200
        response.read.return_value = b"mp3-audio"
        post.return_value.__aenter__.return_value = response
        lyrics = "[Verse]\nВ бумаге лежал твой поДАрок"
        emotion = {"voice": {"tone": "happy"}}
        tool = self._tool(elevenlabs_music_model="music_v1", elevenlabs_music_length_ms=60000,
                          elevenlabs_music_base_url="https://example.com/", elevenlabs_music_timeout=123)
        result = asyncio.run(tool.generate_music_async(
            {"prompt": "Warm acoustic folk", "lyrics": lyrics, "model": "music_v2", "emotion": emotion, "title": "Подарок"}
        ))
        self.assertEqual(result, "Music generated and playing. Local MP3: /tmp/song.mp3")
        self.assertEqual(post.call_args.args[0], "https://example.com/v1/music")
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["headers"]["xi-api-key"], "test-key")
        self.assertEqual(kwargs["params"], {"output_format": "mp3_44100_128"})
        self.assertEqual(kwargs["timeout"].total, 123)
        self.assertEqual(kwargs["json"], {
            "prompt": f"Warm acoustic folk\n\nSing these lyrics:\n{lyrics}",
            "model_id": "music_v2", "force_instrumental": False, "music_length_ms": 60000,
        })
        process.assert_called_once_with(
            title="Подарок", audio_data=b"mp3-audio", prompt="Warm acoustic folk", lyrics=lyrics, emotion=emotion,
            comment_lines=["Generated by ElevenLabs Music", "Model: music_v2"],
        )

    @patch("src.music_tool.ElevenLabsMusicTool._process_generated_audio_async")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_instrumental_and_empty_audio(self, post, process):
        response = AsyncMock()
        response.raise_for_status = MagicMock()
        response.status = 200
        response.read.return_value = b""
        post.return_value.__aenter__.return_value = response
        result = asyncio.run(self._tool().generate_music_async({"prompt": "Quiet ambient piano"}))
        self.assertEqual(result, "Error: No audio data received from API")
        self.assertEqual(post.call_args.kwargs["json"], {
            "prompt": "Quiet ambient piano", "model_id": "music_v1", "force_instrumental": True,
        })
        process.assert_not_called()

    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_validation_prevents_requests(self, post):
        for parameters in ({}, {"prompt": "short"}, {"prompt": "x" * 4101},
                           {"prompt": "x" * 4090, "lyrics": "поДАрок"}):
            with self.subTest(parameters=parameters):
                self.assertTrue(asyncio.run(self._tool().generate_music_async(parameters)).startswith("Error:"))
        for duration in (True, "60000", 2999, 600001):
            with self.subTest(duration=duration):
                result = asyncio.run(self._tool(elevenlabs_music_length_ms=duration).generate_music_async(
                    {"prompt": "Quiet ambient piano"}
                ))
                self.assertIn("elevenlabs_music_length_ms", result)
        tool = self._tool()
        tool.api_key = None
        self.assertIn("ELEVENLABS_API_KEY", asyncio.run(tool.generate_music_async({"prompt": "Quiet ambient piano"})))
        post.assert_not_called()

    @patch("src.music_tool.ElevenLabsMusicTool._process_generated_audio_async")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_error_body_and_retry_after_are_reported(self, post, process):
        response = AsyncMock()
        response.status = 429
        response.headers = {"Retry-After": "30"}
        post.return_value.__aenter__.return_value = response
        for body, expected in (
            ('{"detail":{"status":"system_busy","message":"Try later"}}', "system_busy: Try later"),
            ('{"error":{"code":"rate_limit_exceeded"}}', "rate_limit_exceeded"),
            ("Service busy", "Service busy"),
        ):
            with self.subTest(body=body):
                response.text.return_value = body
                result = asyncio.run(self._tool().generate_music_async({"prompt": "Quiet ambient piano"}))
                self.assertIn("HTTP 429", result)
                self.assertIn(expected, result)
                self.assertIn("Retry-After: 30", result)
                self.assertEqual(self.sleep.await_count, 2)
                self.sleep.reset_mock()
        process.assert_not_called()

    @patch("src.music_tool.ElevenLabsMusicTool._process_generated_audio_async", return_value=Path("/tmp/song.mp3"))
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_transient_error_retries_then_processes_once(self, post, process):
        for status in (429, 503):
            with self.subTest(status=status):
                post.reset_mock()
                process.reset_mock()
                self.sleep.reset_mock()
                failure = AsyncMock()
                failure.status = status
                failure.headers = {}
                failure.text.return_value = '{"detail":{"status":"system_busy","message":"Busy"}}'
                success = AsyncMock()
                success.status = 200
                success.raise_for_status = MagicMock()
                success.read.return_value = b"audio"
                contexts = []
                for response in (failure, success):
                    context = MagicMock()
                    context.__aenter__.return_value = response
                    contexts.append(context)
                post.side_effect = contexts
                result = asyncio.run(self._tool().generate_music_async({"prompt": "Quiet ambient piano"}))
                self.assertIn("Music generated and playing", result)
                self.assertEqual(post.call_count, 2)
                self.sleep.assert_awaited_once()
                self.assertGreaterEqual(self.sleep.call_args.args[0], 2)
                process.assert_called_once()

    @patch("src.music_tool.ElevenLabsMusicTool._process_generated_audio_async")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_permanent_errors_do_not_retry(self, post, process):
        for status in (400, 401, 403, 422):
            with self.subTest(status=status):
                post.reset_mock()
                response = AsyncMock()
                response.status = status
                response.headers = {}
                response.text.return_value = '{"detail":{"status":"invalid_request","message":"Rejected"}}'
                post.return_value.__aenter__.return_value = response
                result = asyncio.run(self._tool().generate_music_async({"prompt": "Quiet ambient piano"}))
                self.assertIn(f"HTTP {status}", result)
                post.assert_called_once()
        self.sleep.assert_not_awaited()
        process.assert_not_called()

    @patch("src.music_tool.ElevenLabsMusicTool._process_generated_audio_async")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_http_and_connection_errors(self, post, process):
        import aiohttp

        response = AsyncMock()
        response.status = 200
        response.raise_for_status = MagicMock(side_effect=aiohttp.ClientResponseError(
            MagicMock(), (), status=429, message="Too many requests"
        ))
        post.return_value.__aenter__.return_value = response
        result = asyncio.run(self._tool().generate_music_async({"prompt": "Quiet ambient piano"}))
        self.assertIn("HTTP 429", result)
        post.side_effect = aiohttp.ClientConnectionError("Connection failed")
        result = asyncio.run(self._tool().generate_music_async({"prompt": "Quiet ambient piano"}))
        self.assertIn("Failed to connect to ElevenLabs", result)
        process.assert_not_called()


if __name__ == "__main__":
    unittest.main()

class TestMurekaMusicTool(unittest.TestCase):
    def setUp(self):
        self.discover = patch("src.music_tool.MusicTool._discover_music_folder", return_value=Path("/tmp"))
        self.discover.start()
        self.addCleanup(self.discover.stop)
        self.env = patch.dict(os.environ, {"FAL_KEY": "test-fal-key"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def _tool(self, **settings):
        return create_music_tool(Config(config_file="__missing_config__.json",
                                       user_config_file="__missing_user__.json",
                                       music_tool_provider="mureka", **settings), MagicMock())

    @staticmethod
    def _response(status=200, body=None, audio=None):
        response = AsyncMock()
        response.status = status
        response.json.return_value = body
        response.read.return_value = audio
        context = MagicMock()
        context.__aenter__.return_value = response
        return context

    def test_factory_and_aliases(self):
        self.assertEqual(normalize_music_provider("fal"), "mureka")
        self.assertEqual(normalize_music_provider("mureka-9.5"), "mureka")
        self.assertIn("Mureka", self._tool().provider_display_name)

    @patch("src.music_tool.MusicTool._process_generated_audio_async", return_value=Path("/tmp/song.mp3"))
    @patch("src.music_tool.aiohttp.ClientSession.get")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_sends_separate_lyrics_single_mp3_and_downloads_without_auth(self, post, get, process):
        post.return_value = self._response(body={
            "request_id": "request-1",
            "status_url": "https://queue.fal.run/mureka/v9.5/requests/request-1/status",
            "response_url": "https://queue.fal.run/mureka/v9.5/requests/request-1",
        })
        get.side_effect = [
            self._response(body={"status":"COMPLETED"}),
            self._response(body={"audio":{"url":"https://v3b.fal.media/files/song.mp3"}, "song_id":"song-1"}),
            self._response(audio=b"mp3-audio"),
        ]
        lyrics="[Verse]\nВ бумаге лежал твой поДАрок"
        result=asyncio.run(self._tool(mureka_music_duration=195).generate_music_async(
            {"prompt":"Warm acoustic folk", "lyrics":lyrics, "title":"Подарок"}))
        self.assertIn("Music generated and playing", result)
        self.assertEqual(post.call_count,1)
        self.assertEqual(post.call_args.args[0],"https://queue.fal.run/mureka/v9.5/generate/song")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"],"Key test-fal-key")
        self.assertEqual(post.call_args.kwargs["json"],{"prompt":"Warm acoustic folk","lyrics":lyrics,
                   "duration":195,"num_outputs":1,"output_format":"mp3"})
        self.assertNotIn("Authorization",get.call_args.kwargs.get("headers",{}))
        self.assertEqual(process.call_args.kwargs["lyrics"],lyrics)
        self.assertEqual(process.call_args.kwargs["audio_data"],b"mp3-audio")

    @patch("src.music_tool.MusicTool._process_generated_audio_async", return_value=Path("/tmp/song.mp3"))
    @patch("src.music_tool.aiohttp.ClientSession.get")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_instrumental_uses_dedicated_endpoint_not_prompt_song(self, post, get, process):
        post.return_value=self._response(body={"request_id":"r","status_url":"https://queue.fal.run/mureka/v9.5/requests/r/status","response_url":"https://queue.fal.run/mureka/v9.5/requests/r"})
        get.side_effect=[self._response(body={"status":"COMPLETED"}),self._response(body={"audio":{"url":"https://v3b.fal.media/files/song.mp3"}}),self._response(audio=b"mp3")]
        result=asyncio.run(self._tool().generate_music_async({"prompt":"Gentle piano instrumental"}))
        self.assertIn("Music generated and playing", result)
        self.assertTrue(post.call_args.args[0].endswith("/generate/instrumental"))
        self.assertEqual(post.call_args.kwargs["json"],{"prompt":"Gentle piano instrumental","num_outputs":1,"output_format":"mp3"})

    @patch("src.music_tool.ElevenLabsMusicTool.generate_music_async",new_callable=AsyncMock,return_value="Music generated and playing. Local MP3: /tmp/fallback.mp3")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_missing_key_fallback(self,post,fallback):
        tool=self._tool()
        tool.api_key=None
        result=asyncio.run(tool.generate_music_async({"prompt":"Warm acoustic folk","lyrics":"[Verse]\nOne line","model":"mureka-9.5"}))
        self.assertIn("fallback",result)
        fallback.assert_awaited_once_with({"prompt":"Warm acoustic folk","lyrics":"[Verse]\nOne line"})
        post.assert_not_called()

    @patch("src.music_tool.ElevenLabsMusicTool.generate_music_async",new_callable=AsyncMock,return_value="Music generated and playing. Local MP3: /tmp/fallback.mp3")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_definite_rejection_fallback_but_not_ambiguous_submit(self,post,fallback):
        tool=self._tool()
        post.return_value=self._response(status=402)
        params={"prompt":"Warm acoustic folk","lyrics":"One line"}
        result=asyncio.run(tool.generate_music_async(params))
        fallback.assert_awaited_once()
        self.assertIn("fallback",result)
        post.reset_mock()
        fallback.reset_mock()
        post.side_effect=asyncio.TimeoutError()
        result=asyncio.run(tool.generate_music_async(params))
        self.assertTrue(result.startswith("Error:"))
        self.assertEqual(post.call_count,1)
        fallback.assert_not_called()

    @patch("src.music_tool.ElevenLabsMusicTool.generate_music_async",new_callable=AsyncMock)
    @patch("src.music_tool.aiohttp.ClientSession.get")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_accepted_request_failure_not_resubmitted_or_fallback(self,post,get,fallback):
        post.return_value=self._response(body={"request_id":"r","status_url":"https://queue.fal.run/mureka/v9.5/requests/r/status","response_url":"https://queue.fal.run/mureka/v9.5/requests/r"})
        get.return_value=self._response(status=500)
        result=asyncio.run(self._tool().generate_music_async({"prompt":"Warm acoustic folk","lyrics":"One line"}))
        self.assertTrue(result.startswith("Error:"))
        self.assertEqual(post.call_count,1)
        fallback.assert_not_called()

    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_validation_prevents_charge(self,post):
        tool=self._tool()
        for params in ({},{"prompt":"p"*1025,"lyrics":"test"},{"prompt":"Warm acoustic folk","lyrics":"x"*5001},{"prompt":"Warm acoustic folk","model":"untrusted/model"}):
            self.assertTrue(asyncio.run(tool.generate_music_async(params)).startswith("Error:"))
        post.assert_not_called()

    def test_mureka_tool_warns_conversation_not_to_retry_ambiguous_jobs(self):
        definition=self._tool().tool_definition()
        self.assertIn("do not call generate_music again",definition.rule_instructions["english"])
        self.assertIn("gender",[p.name for p in definition.parameters])

    @patch("src.music_tool.MusicTool._process_generated_audio_async", return_value=Path("/tmp/song.mp3"))
    @patch("src.music_tool.asyncio.sleep",new_callable=AsyncMock)
    @patch("src.music_tool.aiohttp.ClientSession.get")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_queue_polling_and_vocal_gender(self,post,get,sleep,process):
        post.return_value=self._response(body={"request_id":"r","status_url":"https://queue.fal.run/mureka/v9.5/requests/r/status","response_url":"https://queue.fal.run/mureka/v9.5/requests/r"})
        get.side_effect=[self._response(body={"status":"IN_QUEUE"}),self._response(body={"status":"IN_PROGRESS"}),
                         self._response(body={"status":"COMPLETED"}),self._response(body={"audio":{"url":"https://v3b.fal.media/files/song.mp3"}}),self._response(audio=b"mp3")]
        result=asyncio.run(self._tool().generate_music_async({"prompt":"Warm acoustic folk","lyrics":"One line","gender":"female"}))
        self.assertIn("Music generated and playing",result)
        self.assertEqual(post.call_count,1)
        self.assertEqual(sleep.await_count,2)
        self.assertEqual(post.call_args.kwargs["json"]["gender"],"female")
        self.assertNotIn("duration",post.call_args.kwargs["json"])

    @patch("src.music_tool.aiohttp.ClientSession.get")
    @patch("src.music_tool.aiohttp.ClientSession.post")
    def test_queue_credentials_never_sent_to_untrusted_url(self,post,get):
        post.return_value=self._response(body={"request_id":"r","status_url":"https://other.example/requests/r/status","response_url":"https://queue.fal.run/mureka/v9.5/requests/r"})
        result=asyncio.run(self._tool().generate_music_async({"prompt":"Warm acoustic folk","lyrics":"One line"}))
        self.assertTrue(result.startswith("Error:"))
        get.assert_not_called()

    @patch("src.music_tool.MurekaMusicTool")
    def test_factory_selects_elevenlabs_before_initializing_mureka_without_key(self, mureka):
        for unavailable_key in (None, "", "   "):
            with self.subTest(key=unavailable_key), patch.dict(os.environ):
                if unavailable_key is None:
                    os.environ.pop("FAL_KEY", None)
                else:
                    os.environ["FAL_KEY"] = unavailable_key
                tool = self._tool()
                self.assertIsInstance(tool, ElevenLabsMusicTool)
        mureka.assert_not_called()


class TestBackgroundMusic(unittest.TestCase):
    def test_background_prepare_does_not_play_or_decode(self):
        from src.music_tool import _DEFER_MUSIC_PLAYBACK
        async def run():
            tool = object.__new__(MiniMaxMusicTool)
            tool.response_player = MagicMock()
            with patch.object(tool, "_process_generated_audio", return_value=Path("/tmp/mock-existing.mp3")) as save, \
                    patch.object(tool, "_prepare_music_audio", new_callable=AsyncMock) as prepare:
                token = _DEFER_MUSIC_PLAYBACK.set(True)
                try:
                    self.assertEqual(await tool._process_generated_audio_async(audio_data=b"fixture", prompt="mock"), Path("/tmp/mock-existing.mp3"))
                finally:
                    _DEFER_MUSIC_PLAYBACK.reset(token)
                self.assertFalse(save.call_args.kwargs["queue_audio"])
                prepare.assert_not_called()
                tool.response_player.add_music.assert_not_called()
            self.assertFalse(_DEFER_MUSIC_PLAYBACK.get())
        asyncio.run(run())

    def test_background_result_is_saved_name_only(self):
        from src.music_tool import _music_success_prefix
        with tempfile.TemporaryDirectory() as directory:
            tool = object.__new__(MiniMaxMusicTool)
            tool.music_dir = Path(directory)
            result_file = tool.music_dir / "existing-fixture.mp3"
            result_file.touch()
            async def fake_provider(args):
                return f"{_music_success_prefix()} Local MP3: {result_file}"
            with patch.object(tool, "generate_music_async", side_effect=fake_provider):
                result = json.loads(asyncio.run(tool.generate_music_background_async({})))
            self.assertEqual(result, {"ok": True, "saved_name": "existing-fixture"})
