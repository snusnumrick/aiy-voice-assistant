import datetime as dt
import json
import os
import tempfile
import unittest

import pytz
from pydantic import ValidationError

from src.reminder import ReminderDraft, ReminderManager, ReminderUpdateRequest


class TestReminderManager(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.reminders_file = os.path.join(self.temp_dir.name, "reminders.json")
        self.timezone = pytz.timezone("UTC")
        self.manager = ReminderManager(self.reminders_file, timezone=self.timezone)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_add_reminder_normalizes_naive_time_to_timezone(self):
        reminder = self.manager.add_reminder(
            ReminderDraft.from_data(
                {
                    "message": "Call mom",
                    "when": "2026-04-23T09:30:00",
                    "fact_text": "Напомнил: позвонить маме.",
                }
            )
        )

        self.assertEqual(reminder.time.isoformat(), "2026-04-23T09:30:00+00:00")

        with open(self.reminders_file, encoding="utf-8") as f:
            payload = json.load(f)

        self.assertEqual(payload[0]["time"], "2026-04-23T09:30:00+00:00")
        self.assertEqual(payload[0]["fact_text"], "Напомнил: позвонить маме.")

    def test_load_skips_invalid_reminder_records(self):
        with open(self.reminders_file, "w", encoding="utf-8") as f:
            json.dump(
                [
                    {"id": "1", "time": "not-a-date", "message": "broken"},
                    {"id": "2", "time": "2026-04-23T09:30:00+00:00", "message": "ok"},
                ],
                f,
            )

        reminders = self.manager.list_reminders()

        self.assertEqual(len(reminders), 1)
        self.assertEqual(reminders[0].id, "2")
        self.assertEqual(reminders[0].message, "ok")

    def test_check_due_marks_non_recurring_reminder_done(self):
        self.manager.add_reminder(
            ReminderDraft.from_data(
                {
                    "message": "Stretch",
                    "when": "2026-04-23T09:30:00+00:00",
                }
            )
        )

        due = self.manager.check_due(dt.datetime(2026, 4, 23, 9, 31, tzinfo=self.timezone))

        self.assertEqual(len(due), 1)
        self.assertEqual(due[0].message, "Stretch")
        self.assertTrue(self.manager.list_reminders()[0].done)

    def test_cleanup_expired_reminders_removes_done_entries_only(self):
        with open(self.reminders_file, "w", encoding="utf-8") as f:
            json.dump(
                [
                    {
                        "id": "1",
                        "time": "2026-04-23T09:30:00+00:00",
                        "message": "already fired",
                        "done": True,
                    },
                    {
                        "id": "2",
                        "time": "2026-04-23T09:30:00+00:00",
                        "message": "missed but still pending",
                        "done": False,
                    },
                    {
                        "id": "3",
                        "time": "2026-04-24T09:30:00+00:00",
                        "message": "future reminder",
                    },
                ],
                f,
            )

        removed = self.manager.cleanup_expired_reminders()

        self.assertEqual(removed, 1)
        self.assertEqual(
            [reminder.id for reminder in self.manager.list_reminders()],
            ["2", "3"],
        )


class TestReminderRequests(unittest.TestCase):
    def test_update_request_rejects_invalid_time_format(self):
        with self.assertRaises(ValidationError):
            ReminderUpdateRequest.from_data(
                {
                    "id": "123",
                    "time": "definitely-not-a-time",
                }
            )

    # Existing reminder schema is still accepted by the shared delivery queue.


def test_due_reminder_occurrence_is_persistent_and_deduplicated(tmp_path):
    from src.async_jobs import JobStore, notice_content
    file = tmp_path / "reminders.json"
    file.write_text(json.dumps([
        {"id":"42","time":"2026-04-23T09:30:00+00:00","message":"Fixture reminder","recurring":True},
        {"id":"43","time":"2026-04-23T09:30:00+00:00","message":"One-shot fixture"},
    ]))
    manager = ReminderManager(file, timezone=pytz.UTC)
    store = JobStore(tmp_path / "jobs.sqlite3")
    now = dt.datetime(2026,4,23,9,31,tzinfo=pytz.UTC)
    original = file.read_text()
    manager.check_due(now, on_due=store.enqueue_reminder)
    rows = manager.list_reminders()
    assert rows[0].time.isoformat() == "2026-04-24T09:30:00+00:00"
    assert rows[1].done
    # Simulated crash after durable enqueue but before parent schedule save.
    file.write_text(original)
    manager.check_due(now, on_due=store.enqueue_reminder)
    store = JobStore(tmp_path / "jobs.sqlite3")
    first = store.next_notice()
    assert first["kind"] == "reminder"
    assert "Fixture reminder" in notice_content(first)
    assert store.list() == []
    store.mark_notified(first["id"])
    second = store.next_notice()
    assert second["id"] != first["id"]
    store.mark_notified(second["id"])
    assert store.next_notice() is None
    manager.check_due(now, on_due=store.enqueue_reminder)
    assert store.next_notice() is None


def test_enqueue_failure_does_not_advance_schedule(tmp_path):
    file = tmp_path / "reminders.json"
    file.write_text(json.dumps([{"id":"42","time":"2026-04-23T09:30:00+00:00","message":"Fixture"}]))
    manager = ReminderManager(file,timezone=pytz.UTC)
    def fail(reminder):
        raise OSError("fixture failure")
    manager.check_due(dt.datetime(2026,4,23,9,31,tzinfo=pytz.UTC),on_due=fail)
    assert not manager.list_reminders()[0].done


def test_idle_delivery_preserves_bell_and_speech_and_waits_for_idle(tmp_path):
    import asyncio
    from unittest.mock import AsyncMock, Mock
    from src.reminder.announcer import ReminderAnnouncer
    from src.reminder.models import ReminderRecord
    bell = tmp_path / "bell.wav"
    bell.touch()
    # Mock the existing hardware and synthesizer; no real sound is produced.
    player = Mock()
    announcer = ReminderAnnouncer({"reminder_bell_file":str(bell),"reminder_speech_delay_sec":0},
                                  player, Mock(), {}, Mock())
    speech = tmp_path / "speech.wav"
    reminder = ReminderRecord.from_data({"id":"notice","time":"2026-04-23T09:30:00+00:00","message":"Fixture","bell_repeat":2})
    async def check():
        speech.touch()
        announcer._synthesize_speech = AsyncMock(return_value=str(speech))
        assert not await announcer.notify_reminder_idle(reminder, lambda:False)
        player.add.assert_not_called()
        assert not speech.exists()
        speech.touch()
        assert await announcer.notify_reminder_idle(reminder, lambda:True)
        items = [call.args[0] for call in player.add.call_args_list]
        assert sum(item[2] == "reminder_bell" for item in items) == 2
        assert items[-1][1] == str(speech)
        assert "Fixture" in items[-1][2]
    asyncio.run(check())


def test_long_background_notice_uses_shared_tts_pipeline(tmp_path):
    """Actual Yandex limit enforcement, mock transport, one complete queued WAV."""
    import asyncio
    import re
    from pathlib import Path
    from unittest.mock import AsyncMock, Mock, patch
    from src.reminder.announcer import ReminderAnnouncer
    from src.tts_engine import Language, YandexTTSEngine

    answer = ("Нора: 24 декабря действует праздничное расписание.\n"
              "04:49 — прибытие 06:01\n05:14 — прибытие 06:26\n"
              + "Следующее отправление через полчаса. " * 14
              + "Официальное расписание: https://example.invalid/timetable")
    engine = YandexTTSEngine.__new__(YandexTTSEngine)
    engine.yandex_tts_unsafe_mode = False
    chunks = []

    async def fake_transport(session, text, filename, tone, lang):
        assert 0 < len(text) <= 250
        chunks.append(text)
        Path(filename).write_text(text)
        return True

    def fake_combine(files, filename):
        Path(filename).write_text(" ".join(Path(file).read_text() for file in files))

    engine._do_synthesize_async = AsyncMock(side_effect=fake_transport)
    fallback = Mock()
    player = Mock()
    announcer = ReminderAnnouncer({}, player, Mock(), {Language.RUSSIAN: engine}, fallback)
    with patch("src.tts_engine.log_tts_usage"), patch("src.tts_synthesis.combine_audio_files", side_effect=fake_combine):
        assert asyncio.run(announcer.notify_job(answer, lambda: True))
    player.add.assert_called_once()
    _, audio_path, original = player.add.call_args.args[0]
    try:
        assert len(chunks) > 1
        assert re.sub(r"\s+", "", "".join(chunks)) == re.sub(r"\s+", "", answer)
        assert original == answer
        fallback.synthesize_async.assert_not_called()
    finally:
        Path(audio_path).unlink(missing_ok=True)
