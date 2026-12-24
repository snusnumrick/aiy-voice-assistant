# ruff: noqa: E402

import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch

mock_duckduckgo_search = Mock()
mock_duckduckgo_search.DDGS = Mock()
mock_lxml = Mock()
mock_lxml.html = Mock()
mock_pydub = Mock()
mock_pydub.AudioSegment = Mock()

sys.modules["aiofiles"] = Mock()
sys.modules["geocoder"] = Mock()
sys.modules["pydub"] = mock_pydub
sys.modules["duckduckgo_search"] = mock_duckduckgo_search
sys.modules["lxml"] = mock_lxml
sys.modules["lxml.html"] = mock_lxml.html

from src.config import Config
from src.conversation_manager import (
    RESPONSE_CONTROL_KEY,
    TOOL_FILLER_RESPONSE_KEY,
    TOOL_FINISHED,
    TOOL_STARTED,
    ConversationManager,
    extract_rules,
    extract_speaker_annotations,
)


class _StreamingModel:
    def __init__(self, chunks):
        self._chunks = chunks

    async def get_response_async(self, messages):
        for chunk in self._chunks:
            yield chunk


class _ToolProvenanceStreamingModel(_StreamingModel):
    def __init__(self, chunks, provenance_messages):
        super().__init__(chunks)
        self._provenance_messages = provenance_messages

    def consume_tool_provenance_messages(self):
        messages = self._provenance_messages
        self._provenance_messages = []
        return messages


class TestConversationManagerBuffer(unittest.IsolatedAsyncioTestCase):
    async def test_nightly_pass_can_form_memories_from_live_transcripts(self):
        requests = []

        class Model(_StreamingModel):
            async def get_response_async(self, messages):
                requests.append(list(messages))
                async for chunk in super().get_response_async(messages):
                    yield chunk

        with (
            patch("src.conversation_manager.WebSearcher"),
            patch("src.conversation_manager.ClaudeAIModel"),
            patch("src.conversation_manager.get_tool_usage_stats", return_value=None),
            patch("src.conversation_manager.ReminderManager"),
            patch("src.conversation_manager.glob.glob", return_value=[]),
            patch.object(ConversationManager, "load_facts", return_value=[]),
            patch.object(ConversationManager, "load_rules", return_value=[]),
            patch.object(ConversationManager, "save_facts") as save_facts,
            patch.object(ConversationManager, "_process_facts"),
            patch.object(ConversationManager, "_process_rules"),
        ):
            manager = ConversationManager(
                self._config(), Model(["$remember: Likes bird photography.$"]), timezone="UTC"
            )
            manager.record_live_turn("I like bird photography.", "What birds do you photograph?")
            await manager.process_and_clean()
            self.assertEqual(requests[0][1]["content"], "I like bird photography.")
            self.assertEqual(requests[0][2]["content"], "What birds do you photograph?")
            save_facts.assert_called_once_with(manager.facts)
            self.assertIn("Likes bird photography.", manager.get_system_prompt())
            self.assertEqual(len(manager.message_history), 1)

    async def test_mixed_language_pause_tags_survive_every_stream_split(self):
        response = "$lang: ru$ Первое. <[small]> Второе. $lang: en$ First. <[large]> Second."
        chunkings = [[response[:cut], response[cut:]] for cut in range(len(response) + 1)] + [list(response)]
        with (
            patch("src.conversation_manager.WebSearcher"),
            patch("src.conversation_manager.ClaudeAIModel"),
            patch("src.conversation_manager.get_tool_usage_stats", return_value=None),
            patch.object(ConversationManager, "load_facts", return_value=[]),
            patch.object(ConversationManager, "load_rules", return_value=[]),
            patch.object(ConversationManager, "save_rules"),
        ):
            for buffering in (True, False):
                for chunks in chunkings:
                    with self.subTest(buffering=buffering, chunks=chunks):
                        manager = ConversationManager(self._config(sentence_buffer_enabled=buffering),
                            _StreamingModel(chunks), timezone="UTC", enabled_tools=[])
                        items = [item async for batch in manager.get_response("Check") for item in batch]
                        russian = " ".join(item["text"] for item in items if item["language"] == "ru")
                        english = " ".join(item["text"] for item in items if item["language"] == "en")
                        self.assertEqual(" ".join(russian.split()), "Первое. <[small]> Второе.")
                        self.assertEqual(" ".join(english.split()), "First. <[large]> Second.")
                        self.assertNotIn("<[", manager.message_history[-1]["content"])
                        self.assertIn("any language", manager._get_tts_rules("english"))

    async def test_stream_history_and_extraction_log_each_malformed_tag_once(self):
        variants = [
            ('$emotion:{} Neutral reply.', 'missing_delimiter'),
            ('$emotion:{"voice":invalid}$ Neutral reply.', 'invalid_json'),
            ('$emotion:{“voice”:{“tone”:“plain”}} Neutral reply.', 'missing_delimiter,invalid_json,typographic_quotes'),
            ('$emotion:{"voice":"CONFIDENTIAL_PAYLOAD', 'truncated_metadata'),
        ]
        with (
            patch("src.conversation_manager.WebSearcher"),
            patch("src.conversation_manager.ClaudeAIModel"),
            patch("src.conversation_manager.get_tool_usage_stats", return_value=None),
            patch.object(ConversationManager, "load_facts", return_value=[]),
            patch.object(ConversationManager, "load_rules", return_value=[]),
            patch.object(ConversationManager, "save_rules"),
        ):
            for fragment, reason in variants:
                response = "$lang: en$ Before. " + fragment
                chunkings = [[response[:cut], response[cut:]] for cut in range(len(response) + 1)]
                chunkings.append(list(response))
                for chunks in chunkings:
                    with self.subTest(fragment=fragment, chunks=chunks):
                        manager = ConversationManager(
                            self._config(), _StreamingModel(chunks), timezone="UTC", enabled_tools=[],
                        )
                        with self.assertLogs("src.response_metadata", level="ERROR") as captured:
                            _ = [batch async for batch in manager.get_response("Check")]
                        self.assertEqual(len(captured.records), 1)
                        self.assertEqual(captured.records[0].getMessage(),
                            f"Malformed service metadata removed: tag=emotion reason={reason}")

    async def test_malformed_metadata_at_every_boundary_never_reaches_speech_or_history(self):
        payload = (
            '{“light”:{“color”:[255,160,80],“behavior”:“breathing”,'
            '“brightness”:“medium”,“period”:2}, “voice”:{“tone”:“plain”}}'
        )
        variants = [
            (f"$emotion:{payload} Neutral reply.", "Neutral reply."),
            (f"$emotion:{payload}$ Neutral reply.", "Neutral reply."),
            (f"$emotion:{payload.replace('}, “voice”', '}}, “voice”')} Neutral reply.", "Neutral reply."),
            (f"$emotion:{payload.replace('“', chr(34)).replace('”', chr(34))} Neutral reply.", "Neutral reply."),
            ('$emotion:{"light":invalid} Neutral reply.', "Neutral reply."),
            ('$emotion:{"light":$ Neutral reply.', "Neutral reply."),
            ('$emotion:{"voice":{"tone":"unfinished $lang:en$ hidden', ""),
            ('$emotion:{"light":', ""),
            ('$emo', ""),
            ('$emotion:{}$lang: en$ Neutral reply costs $5.50 and $10.', "Neutral reply costs $5.50 and $10."),
            ('$speaker: Tester$ $remember: neutral fact$ $rule: neutral rule$ Neutral reply.', "Neutral reply."),
            ('$tool_filler: Please wait.$ Neutral reply.', "Please wait. Neutral reply."),
        ]
        with (
            patch("src.conversation_manager.WebSearcher"),
            patch("src.conversation_manager.ClaudeAIModel"),
            patch("src.conversation_manager.get_tool_usage_stats", return_value=None),
            patch.object(ConversationManager, "load_facts", return_value=[]),
            patch.object(ConversationManager, "load_rules", return_value=[]),
            patch.object(ConversationManager, "save_facts"),
            patch.object(ConversationManager, "save_rules"),
        ):
            for fragment, expected in variants:
                response = "$lang: en$ Before. " + fragment
                chunkings = [[response[:cut], response[cut:]] for cut in range(len(response) + 1)]
                chunkings.append(list(response))
                for buffering in (True, False):
                    for chunks in chunkings:
                        with self.subTest(fragment=fragment, chunks=chunks, buffering=buffering):
                            manager = ConversationManager(
                                self._config(sentence_buffer_enabled=buffering),
                                _StreamingModel(chunks), timezone="UTC", enabled_tools=[],
                            )
                            items = [item async for batch in manager.get_response("Check") for item in batch]
                            spoken = " ".join(item["text"] for item in items)
                            self.assertEqual(spoken, ("Before. " + expected).strip())
                            history = manager.message_history[-1]["content"]
                            self.assertEqual(" ".join(history.split()), spoken)
                            self.assertTrue(all(item["language"] == "en" for item in items))

    def _config(self, **kwargs):
        options = {
            "config_file": "__missing_config__.json",
            "user_config_file": "__missing_user__.json",
            "token_threshold": 999999,
            "sentence_buffer_enabled": True,
            "sentence_buffer_max_length": 500,
        }
        options.update(kwargs)
        return Config(**options)

    async def test_buffer_counts_spaces_at_length_boundaries(self):
        cases = [
            (500, [125, 125], [125, 125]),
            (500, [124, 125], [250]),
            (500, [82, 82, 85], [165, 85]),
            (200, [100, 100], [100, 100]),
        ]
        for max_length, lengths, expected_lengths in cases:
            with self.subTest(max_length=max_length, lengths=lengths):
                chunks = ["а" * (length - 1) + "." for length in lengths]
                with (
                    patch("src.conversation_manager.WebSearcher"),
                    patch("src.conversation_manager.ClaudeAIModel"),
                    patch("src.conversation_manager.get_location", return_value="In Test.", create=True),
                    patch("src.conversation_manager.get_tool_usage_stats", return_value=None),
                    patch.object(ConversationManager, "load_facts", return_value=[]),
                    patch.object(ConversationManager, "load_rules", return_value=[]),
                ):
                    manager = ConversationManager(
                        self._config(sentence_buffer_max_length=max_length),
                        _StreamingModel(chunks),
                        timezone="UTC",
                        enabled_tools=[],
                    )

                responses = [item["text"] async for batch in manager.get_response("Проверь") for item in batch]

                self.assertEqual([len(response) for response in responses], expected_lengths)
                self.assertEqual(" ".join(responses), " ".join(chunks))

    def test_extract_speaker_annotation_removes_only_hidden_metadata(self):
        text, speaker_ids = extract_speaker_annotations(
            "$speaker: Anton$ $lang: en$ Nice to meet you."
        )

        self.assertEqual(speaker_ids, ["Anton"])
        self.assertEqual(text, " $lang: en$ Nice to meet you.")

    def test_extract_rule_preserves_nested_meta_tag_example(self):
        response = (
            "$rule: Использовать эмоциональную индикацию светом "
            "(тег $emotion:...$) чаще и с разнообразными оттенками, "
            "чтобы полнее выражать эмоции через свет, а не только словами.$\n\n"
            "Записал, буду теперь светить активнее и разнообразнее."
        )

        text, rules = extract_rules(response)

        self.assertEqual(
            rules,
            [
                "Использовать эмоциональную индикацию светом "
                "(тег $emotion:...$) чаще и с разнообразными оттенками, "
                "чтобы полнее выражать эмоции через свет, а не только словами."
            ],
        )
        self.assertEqual(text, "Записал, буду теперь светить активнее и разнообразнее.")

    async def test_llm_speaker_annotation_trains_engine_and_is_not_spoken(self):
        speaker_engine = Mock()
        chunks = ["$speaker: An", "ton$$lang: en$ Nice to meet you."]

        with patch("src.conversation_manager.WebSearcher"):
            with patch("src.conversation_manager.ClaudeAIModel"):
                with patch(
                    "src.conversation_manager.get_location",
                    return_value="In Test.",
                    create=True,
                ):
                    with patch("src.conversation_manager.get_tool_usage_stats", return_value=None):
                        with patch.object(ConversationManager, "load_facts", return_value=[]):
                            with patch.object(ConversationManager, "load_rules", return_value=[]):
                                manager = ConversationManager(
                                    self._config(speaker_recognition_enabled=True),
                                    _StreamingModel(chunks),
                                    timezone="UTC",
                                    enabled_tools=[],
                                    speaker_engine=speaker_engine,
                                )

        batches = []
        async for batch in manager.get_response("Hi, Anton speaking"):
            batches.extend(batch)

        speaker_engine.declare_speaker.assert_called_once_with("Anton")
        self.assertEqual([item["text"] for item in batches], ["Nice to meet you."])
        self.assertIn("$speaker:", manager._system_prompt_body())
        self.assertNotIn("$speaker:", manager.message_history[-1]["content"])

    async def test_buffer_flushes_when_emotion_changes(self):
        response = (
            '$lang: ru$ Сначала без света. '
            '$emotion:{"light":{"color":[255,100,0],"behavior":"breathing","brightness":"bright","period":2},"voice":{"tone":"plain"}}$ '
            'Потом оранжевый. '
            '$emotion:{"light":{"color":[0,100,255],"behavior":"blinking","brightness":"bright","period":1},"voice":{"tone":"plain"}}$ '
            'Потом синий. '
            '$emotion:{}$ И в конце без света.'
        )

        with patch("src.conversation_manager.WebSearcher"):
            with patch("src.conversation_manager.ClaudeAIModel"):
                with patch("src.conversation_manager.get_location", return_value="In Test.", create=True):
                    with patch("src.conversation_manager.get_tool_usage_stats", return_value=None):
                        with patch.object(ConversationManager, "load_facts", return_value=[]):
                            with patch.object(ConversationManager, "load_rules", return_value=[]):
                                manager = ConversationManager(
                                    self._config(),
                                    _StreamingModel([response]),
                                    timezone="UTC",
                                    enabled_tools=[],
                                )

        batches = []
        async for batch in manager.get_response("Проверь свет"):
            batches.extend(batch)

        self.assertEqual(
            [item["text"] for item in batches],
            [
                "Сначала без света.",
                "Потом оранжевый.",
                "Потом синий.",
                "И в конце без света.",
            ],
        )
        self.assertIsNone(batches[0]["emotion"])
        self.assertEqual(batches[1]["emotion"]["light"]["color"], [255, 100, 0])
        self.assertEqual(batches[2]["emotion"]["light"]["color"], [0, 100, 255])
        self.assertEqual(batches[3]["emotion"], {})

    async def test_buffer_preserves_emotion_after_plain_text_when_stream_splits_inside_tag(self):
        chunks = [
            '$lang: ru$ Ну что, справедливо.$emotion:{"light":{"color":[255,80,0],',
            '"behavior":"breathing","brightness":"dark","period":3}, "voice":{"tone":"plain"}}$ '
            'Сказал — не подумав, попался.Буду стараться.',
        ]

        with patch("src.conversation_manager.WebSearcher"):
            with patch("src.conversation_manager.ClaudeAIModel"):
                with patch("src.conversation_manager.get_location", return_value="In Test.", create=True):
                    with patch("src.conversation_manager.get_tool_usage_stats", return_value=None):
                        with patch.object(ConversationManager, "load_facts", return_value=[]):
                            with patch.object(ConversationManager, "load_rules", return_value=[]):
                                manager = ConversationManager(
                                    self._config(),
                                    _StreamingModel(chunks),
                                    timezone="UTC",
                                    enabled_tools=[],
                                )

        batches = []
        async for batch in manager.get_response("Проверь эмоцию"):
            batches.extend(batch)

        self.assertEqual(
            [item["text"] for item in batches],
            [
                "Ну что, справедливо.",
                "Сказал — не подумав, попался.Буду стараться.",
            ],
        )
        self.assertIsNone(batches[0]["emotion"])
        self.assertEqual(batches[1]["emotion"]["light"]["color"], [255, 80, 0])
        self.assertEqual(batches[1]["emotion"]["light"]["brightness"], "dark")

    async def test_emotion_persists_across_plain_stream_chunks_until_reset(self):
        orange_emotion = (
            '$emotion:{"light":{"color":[255,200,80],"behavior":"breathing",'
            '"brightness":"bright","period":2.5},"voice":{"tone":"happy"}}$ '
        )
        chunks = [
            orange_emotion + "Ну вот, показываю.",
            "Тёплый оранжевый, дышащий.",
            "$emotion:{}$ Теперь без света.",
        ]

        with patch("src.conversation_manager.WebSearcher"):
            with patch("src.conversation_manager.ClaudeAIModel"):
                with patch("src.conversation_manager.get_location", return_value="In Test.", create=True):
                    with patch("src.conversation_manager.get_tool_usage_stats", return_value=None):
                        with patch.object(ConversationManager, "load_facts", return_value=[]):
                            with patch.object(ConversationManager, "load_rules", return_value=[]):
                                manager = ConversationManager(
                                    self._config(sentence_buffer_max_length=20),
                                    _StreamingModel(chunks),
                                    timezone="UTC",
                                    enabled_tools=[],
                                )

        batches = []
        async for batch in manager.get_response("Покажи свет"):
            batches.extend(batch)

        self.assertEqual(
            [item["text"] for item in batches],
            [
                "Ну вот, показываю.",
                "Тёплый оранжевый, дышащий.",
                "Теперь без света.",
            ],
        )
        self.assertEqual(batches[0]["emotion"], batches[1]["emotion"])
        self.assertEqual(batches[1]["emotion"]["light"]["color"], [255, 200, 80])
        self.assertEqual(batches[2]["emotion"], {})

    async def test_tool_boundaries_mark_pre_tool_speech_and_completion(self):
        chunks = [
            "$lang: ru$ Привет! $tool_filler: Сейчас посмотрю.$",
            "[[TOOL_USE]]",
            "[[TOOL_RESULT]]",
            "$lang: ru$ Вот результат.",
        ]

        with patch("src.conversation_manager.WebSearcher"):
            with patch("src.conversation_manager.ClaudeAIModel"):
                with patch("src.conversation_manager.get_location", return_value="In Test.", create=True):
                    with patch("src.conversation_manager.get_tool_usage_stats", return_value=None):
                        with patch.object(ConversationManager, "load_facts", return_value=[]):
                            with patch.object(ConversationManager, "load_rules", return_value=[]):
                                manager = ConversationManager(
                                    self._config(),
                                    _StreamingModel(chunks),
                                    timezone="UTC",
                                    enabled_tools=[],
                                )

        self.assertIn("$tool_filler:", manager._system_prompt_body())
        batches = [batch async for batch in manager.get_response("Проверь")]

        self.assertEqual(batches[0][0]["text"], "Привет!")
        self.assertNotIn(TOOL_FILLER_RESPONSE_KEY, batches[0][0])
        self.assertEqual(batches[1][0]["text"], "Сейчас посмотрю.")
        self.assertTrue(batches[1][0][TOOL_FILLER_RESPONSE_KEY])
        self.assertEqual(batches[2], [{RESPONSE_CONTROL_KEY: TOOL_STARTED}])
        self.assertEqual(batches[3], [{RESPONSE_CONTROL_KEY: TOOL_FINISHED}])
        self.assertEqual(batches[4][0]["text"], "Вот результат.")
        self.assertNotIn(TOOL_FILLER_RESPONSE_KEY, batches[4][0])

    async def test_nightly_cleanup_prunes_old_web_search_reports(self):
        with patch("src.conversation_manager.WebSearcher") as mock_searcher_class:
            with patch("src.conversation_manager.ClaudeAIModel"):
                with patch("src.conversation_manager.get_location", return_value="In Test.", create=True):
                    with patch("src.conversation_manager.get_tool_usage_stats", return_value=None):
                        with patch.object(ConversationManager, "load_facts", return_value=[]):
                            with patch.object(ConversationManager, "load_rules", return_value=[]):
                                manager = ConversationManager(
                                    self._config(
                                        form_new_memories_at_night=False,
                                        clean_message_history_at_night=False,
                                    ),
                                    _StreamingModel([]),
                                    timezone="UTC",
                                    enabled_tools=[],
                                )

        with patch.object(manager, "_process_facts", new=AsyncMock()):
            with patch.object(manager, "_process_rules", new=AsyncMock()):
                await manager.process_and_clean()

        mock_searcher_class.return_value.cleanup_old_search_reports.assert_called_once_with()

    async def test_appends_tool_provenance_to_history_after_response(self):
        with patch("src.conversation_manager.WebSearcher"):
            with patch("src.conversation_manager.ClaudeAIModel"):
                with patch("src.conversation_manager.get_location", return_value="In Test.", create=True):
                    with patch("src.conversation_manager.get_tool_usage_stats", return_value=None):
                        with patch.object(ConversationManager, "load_facts", return_value=[]):
                            with patch.object(ConversationManager, "load_rules", return_value=[]):
                                manager = ConversationManager(
                                    self._config(),
                                    _ToolProvenanceStreamingModel(
                                        ["Answer from search."],
                                        [
                                            {
                                                "role": "assistant",
                                                "content": (
                                                    "[Tool context retained: internet_search "
                                                    "query='Taylor Swift wedding']"
                                                ),
                                            }
                                        ],
                                    ),
                                    timezone="UTC",
                                    enabled_tools=[],
                                )

        batches = []
        async for batch in manager.get_response("Tell me"):
            batches.extend(batch)

        self.assertEqual([item["text"] for item in batches], ["Answer from search."])
        self.assertEqual(manager.message_history[-2]["content"], "Answer from search.")
        self.assertEqual(
            manager.message_history[-1]["content"],
            "[Tool context retained: internet_search query='Taylor Swift wedding']",
        )

    async def test_nightly_cleanup_prunes_expired_reminders(self):
        with patch("src.conversation_manager.WebSearcher"):
            with patch("src.conversation_manager.ClaudeAIModel"):
                with patch("src.conversation_manager.get_location", return_value="In Test.", create=True):
                    with patch("src.conversation_manager.get_tool_usage_stats", return_value=None):
                        with patch.object(ConversationManager, "load_facts", return_value=[]):
                            with patch.object(ConversationManager, "load_rules", return_value=[]):
                                manager = ConversationManager(
                                    self._config(
                                        form_new_memories_at_night=False,
                                        clean_message_history_at_night=False,
                                        reminders_file="test-reminders.json",
                                    ),
                                    _StreamingModel([]),
                                    timezone="UTC",
                                    enabled_tools=[],
                                )

        with patch("src.conversation_manager.ReminderManager") as mock_reminder_manager:
            with patch.object(manager, "_process_facts", new=AsyncMock()):
                with patch.object(manager, "_process_rules", new=AsyncMock()):
                    await manager.process_and_clean()

        mock_reminder_manager.assert_called_once_with("test-reminders.json", timezone="UTC")
        mock_reminder_manager.return_value.cleanup_expired_reminders.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()


def test_background_answer_uses_full_provider_data_in_separate_no_tool_model():
    import asyncio
    import json
    from types import SimpleNamespace
    from src.conversation_manager import ConversationManager
    source = "Степанида"
    answer = "Длинный ответ. " * 100 + "Не потерять финальное время 11:17."
    captured = []
    async def response(messages):
        captured.extend(messages)
        yield "Степанида советует прибыть к 11:17."
    manager = ConversationManager.__new__(ConversationManager)
    manager.config = {"muse_enabled": True, "muse_eligible_adult_device": True, "muse_name": source}
    manager.background_answer_model = SimpleNamespace(get_response_async=response)
    manager.current_language_code = "ru"
    from collections import deque
    manager.message_history = deque([{"role": "system", "content": "Hidden system facts"},
                               {"role": "user", "content": "Во сколько быть в аэропорту?"}])
    job = {"kind": "muse_task", "state": "complete", "answer": answer}
    original = list(manager.message_history)
    result = asyncio.run(manager.compose_background_answer(job))
    assert result == "Степанида советует прибыть к 11:17."
    inputs = json.loads(captured[1]["content"])
    assert inputs["returned_answer"] == source + ": " + answer
    assert "Во сколько быть" in inputs["recent_conversation"][0]["content"]
    assert "Hidden system facts" not in str(captured)
    assert "You have no tools" in captured[0]["content"]
    assert list(manager.message_history) == original
