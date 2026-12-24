import asyncio
import json
import time
from functools import wraps
from unittest.mock import AsyncMock

from experiments.dotmail_poc.relay import Queue
from src.async_jobs import AsyncJobs, CoroutineAdapter, JobStore
from src.dotmail_jobs import KIND, AsyncJobTools, classify_muse, classify_text, create_async_jobs


def async_test(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))
    return wrapped


class FakeRelay:
    def __init__(self, queue):
        self.queue = queue
        self.submits = 0

    async def submit(self, rid, payload):
        assert payload == {}
        self.submits += 1
        self.queue.submit(rid, "capital-portugal")
        return "pending", None

    async def status(self, rid):
        data = self.queue.get(rid)
        if data["status"] == "demo-complete":
            return "complete", data["answer"]
        return "pending", None


@async_test
async def test_relay_submit_returns_immediately_and_survives_restart(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    relay = FakeRelay(Queue(tmp_path / "relay.db"))
    manager = AsyncJobs(store, {KIND: relay})
    tools = AsyncJobTools(manager)
    start = time.monotonic()
    response = json.loads(await tools.submit({}))
    assert time.monotonic() - start < 0.5
    rid = response["job_id"]
    assert response["status"] == "queued"
    assert relay.submits == 0
    await manager.tick()
    assert store.get(rid)["state"] == "waiting"
    assert relay.submits == 1
    assert store.next_notice() is None
    # Restart the Cubie-side queue, keeping the relay alive.
    store = JobStore(tmp_path / "jobs.db")
    manager = AsyncJobs(store, {KIND: relay})
    relay.queue.approve_demo(rid)
    await manager.tick()
    assert relay.submits == 1
    assert store.get(rid)["answer"] == "Lisbon"
    assert store.next_notice()["id"] == rid
    store.mark_notified(rid)
    assert JobStore(tmp_path / "jobs.db").next_notice() is None


@async_test
async def test_lost_ack_never_replays(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    rid = store.submit(KIND)
    adapter = AsyncMock()
    adapter.submit.side_effect = TimeoutError
    adapter.status.return_value = ("complete", "Lisbon")
    # avoid dynamic mock retain
    adapter.retain = AsyncMock()
    await AsyncJobs(store, {KIND: adapter}).tick()
    assert store.get(rid)["state"] == "dispatching"
    await AsyncJobs(JobStore(tmp_path / "jobs.db"), {KIND: adapter}).tick()
    adapter.submit.assert_awaited_once()
    adapter.status.assert_awaited_once_with(rid)
    assert store.get(rid)["state"] == "complete"


@async_test
async def test_parallel_jobs_and_local_cancel(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    release = asyncio.Event()
    async def slow(args):
        await release.wait()
        return args["question"]
    async def quick(args):
        return "quick answer"
    a = CoroutineAdapter(slow, classify_text)
    b = CoroutineAdapter(quick, classify_text)
    manager = AsyncJobs(store, {"wizard": a, "muse": b})
    rid = store.submit("wizard", {"question": "long task"})
    assert store.submit("wizard") is None
    other = store.submit("muse", {})
    await manager.tick()
    await asyncio.sleep(0)
    await manager.tick()
    assert store.get(other)["answer"] == "quick answer"
    assert store.get(rid)["state"] == "waiting"
    assert "payload" not in store.get(rid)
    assert store.cancel(rid) == "waiting"
    await manager.tick()
    assert rid not in a.running
    assert store.get(rid)["state"] == "cancelled"


@async_test
async def test_unrecoverable_in_process_job_unknown_after_restart(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    rid = store.submit("wizard")
    store.transition(rid, "queued", "dispatching")
    processor = AsyncMock()
    await AsyncJobs(store, {"wizard": CoroutineAdapter(processor, classify_text)}).tick()
    assert store.get(rid)["state"] == "unknown"
    processor.assert_not_awaited()


def test_optional_setup_no_files_or_tools(tmp_path):
    path = tmp_path / "jobs.db"
    assert create_async_jobs({"async_jobs_file": str(path)}) is None
    assert not path.exists()
    jobs = create_async_jobs({"async_jobs_enabled": True, "async_jobs_file": str(path),
                              "dotmail_jobs_enabled": True, "dotmail_adult_device": False})
    assert path.exists()
    assert KIND not in jobs.adapters
    assert "submit_nora_test" not in {t.name for t in AsyncJobTools(jobs).definitions()}


def test_muse_result_validation():
    assert classify_muse('{"ok":true,"reply":"answer"}') == ("complete", "answer")
    assert classify_muse('{"ok":false,"sent":"not_sent"}') == ("failed", None)
    assert classify_muse('{"ok":false,"sent":"unknown","reply":"partial"}') == ("unknown", None)


def test_background_tools_visible_in_selected_profiles():
    from src.llm_optimization import PROFILE_CHAT_ONLY, PROFILE_RESEARCH, resolve_tools_for_profile
    available = {"wise_wizard", "submit_wise_wizard_job", "submit_muse_task_job",
                 "muse_task", "list_background_jobs", "background_job_status"}
    assert "background_job_status" in resolve_tools_for_profile(PROFILE_CHAT_ONLY, available)
    assert "submit_wise_wizard_job" in resolve_tools_for_profile(PROFILE_RESEARCH, available)
    assert "submit_muse_task_job" in resolve_tools_for_profile(PROFILE_RESEARCH, available)
    assert "submit_nora_test" not in resolve_tools_for_profile(PROFILE_RESEARCH, available)


@async_test
async def test_song_pipeline_is_one_job_and_preserves_exact_text(tmp_path):
    from src.ai_models_with_tools import Tool, ToolParameter
    from src.async_jobs import notice_content
    store = JobStore(tmp_path / "jobs.db")
    manager = AsyncJobs(store, {})
    lyrics = AsyncMock(return_value="\u0422\u0415\u0421\u0422\n[Chorus]\nfixture")
    music = AsyncMock(return_value='{"ok":true,"saved_name":"fixture-recording"}')
    lp = [ToolParameter(name=n,type="string",description=n) for n in ("intent","audience","existing_lyrics")]
    mp = [ToolParameter(name=n,type="string",description=n) for n in ("prompt","title","lyrics")]
    l = Tool(name="generate_lyrics",description="lyrics",iterative=True,processor=lyrics,parameters=lp,required=["intent"])
    m = Tool(name="generate_music",description="music",iterative=True,processor=music,parameters=mp,required=["prompt"])
    tool = AsyncJobTools(manager).wrap_song(l,m,music)
    result = json.loads(await tool.processor({"intent":"fixture intent","audience":"unknown","prompt":"fixture style","title":"fixture"}))
    rid = result["job_id"]
    lyrics.assert_not_awaited()
    music.assert_not_awaited()
    await manager.tick()
    await asyncio.sleep(0)
    await manager.tick()
    lyrics.assert_awaited_once_with({"intent":"fixture intent","audience":"unknown"})
    music.assert_awaited_once_with({"prompt":"fixture style","title":"fixture","lyrics":"\u0422\u0415\u0421\u0422\n[Chorus]\nfixture"})
    assert store.get(rid)["state"] == "complete"
    assert "fixture-recording" in store.get(rid)["answer"]
    assert "fixture style" not in notice_content(store.next_notice())
    assert "song" in notice_content(store.next_notice())
    store.mark_notified(rid)
    assert store.next_notice() is None
    assert len(store.list()) == 1


@async_test
async def test_song_pipeline_does_not_dispatch_music_after_lyrics_error(tmp_path):
    from src.ai_models_with_tools import Tool, ToolParameter
    store = JobStore(tmp_path / "jobs.db")
    manager = AsyncJobs(store, {})
    lyrics = AsyncMock(return_value="Error generating lyrics: fixture")
    music = AsyncMock()
    l = Tool(name="generate_lyrics",description="lyrics",iterative=True,processor=lyrics,
             parameters=[ToolParameter(name="intent",type="string",description="intent")],required=["intent"])
    m = Tool(name="generate_music",description="music",iterative=True,processor=music,
             parameters=[ToolParameter(name="prompt",type="string",description="prompt")],required=["prompt"])
    tool = AsyncJobTools(manager).wrap_song(l,m,music)
    rid = json.loads(await tool.processor({"intent":"fixture intent","prompt":"fixture style"}))["job_id"]
    await manager.tick()
    await asyncio.sleep(0)
    await manager.tick()
    music.assert_not_awaited()
    assert store.get(rid)["state"] == "failed"

def test_song_pipeline_blocks_conflicting_background_jobs(tmp_path):
    from src.llm_optimization import PROFILE_CREATIVE, resolve_tools_for_profile
    store = JobStore(tmp_path / "jobs.db")
    rid = store.submit("song")
    assert store.submit("generate_lyrics") is None
    assert store.submit("generate_music") is None
    assert store.submit("wise_wizard") is not None
    assert store.cancel(rid) == "queued"
    assert store.submit("generate_lyrics") is not None
    assert store.submit("song") is None
    assert "submit_song_job" in resolve_tools_for_profile(PROFILE_CREATIVE, {"submit_song_job"})


def test_configured_dot_tool_is_visible_without_hardcoded_name():
    from src.llm_optimization import PROFILE_CHAT_ONLY, resolve_tools_for_profile
    assert "submit_dot_task_job" in resolve_tools_for_profile(PROFILE_CHAT_ONLY, {"submit_dot_task_job"})
    assert "submit_dot_task_job" not in resolve_tools_for_profile(PROFILE_CHAT_ONLY, set())


def test_async_enabled_replaces_slow_sync_tool_and_retains_delegation_rule(tmp_path):
    from src.ai_models_with_tools import Tool, ToolParameter
    store=JobStore(tmp_path/"jobs.db")
    manager=AsyncJobs(store,{})
    original=Tool(name="muse_task",description="Ask the configured Muse assistant using muse_task.",
                  iterative=True,processor=AsyncMock(),required=["task"],
                  parameters=[ToolParameter(name="task",type="string",description="public read-only request")],
                  rule_instructions={"english":"Use muse_task only for public research.","russian":"Только открытая информация."})
    tools=[original]
    AsyncJobTools(manager).install(tools,original,classify_muse)
    assert [t.name for t in tools]==["submit_muse_task_job"]
    rule=tools[0].rule_instructions["english"]
    assert "public research" in rule
    assert "do not independently answer" in rule.lower()
    assert "do not poll" in rule.lower()


def test_notification_names_distinguish_old_test_from_new_dot_task():
    from src.async_jobs import notice_spoken_text
    config={"reminders_language":"ru","dotmail_agent_name":"Нора","muse_name":"Степанида"}
    old=notice_spoken_text({"kind":KIND,"state":"complete"},config)
    new=notice_spoken_text({"kind":"dotmail-task","state":"complete"},config)
    muse=notice_spoken_text({"kind":"muse_task","state":"complete"},config)
    assert "тест" in old.lower() and "Лиссабон" not in old
    assert "Нора" in new and "тест" not in new.lower()
    assert "Степанида" in muse
    assert old!=new


def test_released_dot_result_is_spoken_not_a_vague_status():
    from src.async_jobs import notice_spoken_text, notice_content
    cfg={"reminders_language":"ru","dotmail_agent_name":"Нора","dotmail_adult_device":True,
         "dotmail_jobs_enabled":True,"dotmail_general_tasks_enabled":True}
    completed={"kind":"dotmail-task","state":"complete","answer":"Завтра облачно."}
    assert notice_spoken_text(completed,cfg)=="Нора: Завтра облачно."
    assert "Завтра облачно." in notice_content(completed,cfg)
    pending={"kind":"dotmail-task","state":"waiting","answer":None}
    assert "готов" not in notice_spoken_text(pending,cfg)
    # A released reply must not be spoken if the adult account is disabled.
    cfg["dotmail_adult_device"]=False
    assert "Завтра облачно." not in notice_spoken_text(completed,cfg)
    test={"kind":KIND,"state":"complete","answer":"Lisbon"}
    assert "Лиссабон" in notice_spoken_text(test,{"reminders_language":"ru"})


def test_nora_answer_is_passed_in_full_not_shortened():
    from src.async_jobs import notice_spoken_text, notice_content, notice_expected_text
    cfg={"dotmail_agent_name":"Нора","dotmail_adult_device":True,"dotmail_jobs_enabled":True,"dotmail_general_tasks_enabled":True}
    answer="Long test text. " * 100 + "Unique final sentence."
    completed={"kind":"dotmail-task","state":"complete","answer":answer}
    assert notice_spoken_text(completed,cfg)=="Нора: "+answer
    assert answer in notice_content(completed,cfg)
    assert notice_expected_text(completed,cfg)=="Нора"


@async_test
async def test_trusted_home_dot_acknowledges_same_request_without_duplicate(tmp_path):
    from types import SimpleNamespace
    from src.dotmail_jobs import GENERAL_KIND
    store=JobStore(tmp_path/"jobs.db")
    adapter=SimpleNamespace(automatic=True,agent_name="Нора",aliases=["Нору"])
    tools=AsyncJobTools(AsyncJobs(store,{GENERAL_KIND:adapter}))
    first=json.loads(await tools.submit_general({"task":"weather tomorrow"}))
    again=json.loads(await tools.submit_general({"task":"Weather  tomorrow"}))
    different=json.loads(await tools.submit_general({"task":"other question"}))
    assert first["status"]=="queued"
    assert "No per-request approval" in first["note"]
    assert again["status"]=="already_queued" and again["job_id"]==first["job_id"]
    assert different["status"]=="previous_request_pending"
    assert len(store.list())==1
    tool=next(t for t in tools.definitions() if t.name=="submit_dot_task_job")
    assert "No per-request approval" in tool.description
    assert "consequential actions" in tool.description

@async_test
async def test_muse_provider_session_checkpoint_survives_restart(tmp_path):
    import uuid
    from src.ai_models_with_tools import Tool, ToolParameter
    from src.async_jobs import provider_session
    store = JobStore(tmp_path / "jobs.db")
    manager = AsyncJobs(store, {})
    seen = []
    async def processor(args):
        sid = provider_session.get()
        assert args == {"task": "public fact"}
        assert store.get(rid)["provider_session_id"] == sid
        seen.append(sid)
        return '{"ok":false,"sent":"accepted"}'
    original = Tool(name="muse_task", description="Public research", iterative=True,
                    processor=processor, required=["task"],
                    parameters=[ToolParameter(name="task", type="string", description="task")])
    tool = AsyncJobTools(manager).wrap(original, classify_muse)
    rid = json.loads(await tool.processor({"task": "public fact"}))["job_id"]
    assert store.get(rid)["provider_session_id"] is None
    await manager.tick()
    await asyncio.sleep(0)
    await manager.tick()
    expected = str(uuid.UUID(rid))
    assert seen == [expected]
    job = JobStore(tmp_path / "jobs.db").get(rid)
    assert job["state"] == "unknown" and job["provider_session_id"] == expected
    assert provider_session.get() is None

@async_test
async def test_muse_one_hour_is_not_cut_short_by_default_queue_timeout(tmp_path):
    from src.ai_models_with_tools import Tool, ToolParameter
    jobs = create_async_jobs({"async_jobs_enabled": True, "async_jobs_file": str(tmp_path/"db"),
                              "muse_task_timeout_seconds": 3600})
    release = asyncio.Event()
    async def processor(args):
        await release.wait()
        return '{"ok":true,"reply":"answer"}'
    original = Tool(name="muse_task", description="Public research", iterative=True,
                    processor=processor, required=["task"],
                    parameters=[ToolParameter(name="task", type="string", description="task")])
    tool = AsyncJobTools(jobs).wrap(original, classify_muse)
    rid = json.loads(await tool.processor({"task":"public fact"}))["job_id"]
    await jobs.tick()
    with jobs.store.connect() as db:
        db.execute("UPDATE jobs SET created=? WHERE id=?", (time.time()-1800, rid))
    await jobs.tick()
    assert jobs.store.get(rid)["state"] == "waiting"
    assert jobs.adapters["muse_task"].timeout == 3720
    release.set()
    await asyncio.sleep(0)
    await jobs.tick()
    assert jobs.store.get(rid)["answer"] == "answer"


def test_muse_and_nora_share_external_agent_delivery_policy():
    from src.async_jobs import ExternalAssistantAdapter, MuseAssistantAdapter, notice_spoken_text, notice_content, notice_expected_text, notice_has_full_answer
    from src.dotmail_jobs import DotmailAdapter
    assert issubclass(MuseAssistantAdapter, ExternalAssistantAdapter)
    assert issubclass(DotmailAdapter, ExternalAssistantAdapter)
    cfg = {"muse_name": "Степанида", "muse_enabled": True, "muse_eligible_adult_device": True}
    answer = "Длинный ответ. " * 100 + "Последнее предложение."
    complete = {"kind": "muse_task", "state": "complete", "answer": answer}
    assert notice_spoken_text(complete, cfg) == "Степанида: " + answer
    assert answer in notice_content(complete, cfg)
    assert "not merely that it is ready" in notice_content(complete, cfg)
    assert notice_expected_text(complete, cfg) == "Степанида"
    assert notice_has_full_answer(complete, cfg)
    for invalid in ({**complete, "state": "unknown"}, {**complete, "answer": ""}):
        assert not notice_has_full_answer(invalid, cfg)
    for flag in ("muse_enabled", "muse_eligible_adult_device"):
        denied = {**cfg, flag: False}
        assert not notice_has_full_answer(complete, denied)
        assert answer not in notice_content(complete, denied)


@async_test
async def test_manual_answer_reservation_suppresses_duplicate_only_after_delivery(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    tools = AsyncJobTools(AsyncJobs(store, {}))
    cfg = {"dotmail_agent_name": "Нора", "dotmail_adult_device": True,
           "dotmail_jobs_enabled": True, "dotmail_general_tasks_enabled": True,
           "muse_name": "Степанида", "muse_enabled": True, "muse_eligible_adult_device": True}
    for kind, name in (("dotmail-task", "Нора"), ("muse_task", "Степанида")):
        rid = store.submit(kind)
        store.transition(rid, "queued", "complete", "Выходить из дома в 9:15.")
        status = json.loads(await tools.status({"job_id": rid}))
        assert status["state"] == "complete" and "answer" not in status
        assert store.next_notice()["id"] == rid
        result = json.loads(await tools.read_answer({"job_id": rid}))
        assert result["answer"] == "Выходить из дома в 9:15."
        assert store.next_notice() is None and not store.notice_pending(rid)
        assert store.get(rid)["notified"] == 0
        # The manual turn was interrupted; release rather than lose the result.
        store.finish_manual_reads(delivered=False)
        assert store.next_notice()["id"] == rid
        await tools.read_answer({"job_id": rid})
        store.finish_manual_reads(name + ": ответ готов.", cfg, delivered=True)
        assert store.next_notice()["id"] == rid
        await tools.read_answer({"job_id": rid})
        store.finish_manual_reads(name + " советует выйти в девять пятнадцать.", cfg, delivered=True)
        assert store.get(rid)["notified"] == 1 and store.next_notice() is None
        # Explicit rereading never deletes the answer.
        assert json.loads(await tools.read_answer({"job_id": rid}))["answer"] == result["answer"]
