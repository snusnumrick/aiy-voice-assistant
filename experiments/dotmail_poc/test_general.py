"""General relay tests: no external email or account access."""
import asyncio
import json
import sqlite3
from email import policy
from email.message import EmailMessage
from unittest.mock import AsyncMock, patch

import pytest

from experiments.dotmail_poc import gog_probe,poc,relay_worker
from experiments.dotmail_poc.relay import Queue,RelayError,GENERAL
from src.async_jobs import AsyncJobs,JobStore
from src.dotmail_jobs import AsyncJobTools,DotmailAdapter,GENERAL_KIND,KIND

SENDER="owner@example.com"
RECIPIENT="person@dotmail.com"
RID="1"*32


def test_migration_and_general_is_opt_in(tmp_path):
    db=tmp_path/"relay"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE requests(id TEXT PRIMARY KEY, operation TEXT NOT NULL, status TEXT NOT NULL, answer TEXT)")
        c.execute("INSERT INTO requests VALUES (?,?,?,?)",("2"*32,"capital-portugal","complete","Lisbon"))
    q=Queue(db)
    assert q.get("2"*32)=={"id":"2"*32,"status":"complete","answer":"Lisbon"}
    with pytest.raises(RelayError):
        q.submit(RID,GENERAL,"Find something")
    q=Queue(db,allow_general=True)
    status=q.submit(RID,GENERAL,"Find something")
    assert status=={"id":RID,"status":"pending","operation":GENERAL}
    assert q.get_for_owner(RID)["task"]=="Find something"
    assert q.submit(RID,GENERAL,"Find something")==status
    with pytest.raises(RelayError):
        q.submit(RID,GENERAL,"Different task")
    with pytest.raises(RelayError):
        q.submit("3"*32,GENERAL,"Bad\x1b[31m output")
    with pytest.raises(RelayError):
        q.submit("3"*32,GENERAL,"x"*2049)
    with pytest.raises(RelayError):
        q.approve_demo(RID)
    with pytest.raises(RelayError):
        Queue(db).claim_real(RID)
    q.claim_real(RID)
    with pytest.raises(RelayError):
        q.claim_real(RID)
    assert q.get(RID)["status"]=="executing"
    q.finish_real(RID,"complete","A reviewed answer")
    assert q.get(RID)["answer"]=="A reviewed answer"
    with pytest.raises(RelayError):
        q.claim_real(RID)


def test_general_draft_exact_and_staged_reply_private(tmp_path):
    draft=tmp_path/"file.eml"
    task="Find a public opening time.\nCheck the source."
    req=relay_worker.load_or_prepare_draft(draft,SENDER,RECIPIENT,task)
    req2=relay_worker.load_or_prepare_draft(draft,SENDER,RECIPIENT,task)
    assert req.as_bytes(policy=policy.SMTP)==req2.as_bytes(policy=policy.SMTP)
    assert "normal owner request" in req.get_content()
    assert task in req.get_content().replace("\r\n","\n")
    reply_path=tmp_path/"answer.json"
    relay_worker.stage_reply(reply_path,RID,req,"Reviewed result")
    assert reply_path.stat().st_mode&0o777==0o600
    assert relay_worker.load_staged_reply(reply_path,RID,req2)=="Reviewed result"
    with pytest.raises(ValueError):
        relay_worker.load_staged_reply(reply_path,"2"*32,req)
    with pytest.raises(ValueError):
        relay_worker.load_or_prepare_draft(draft,SENDER,RECIPIENT,"Altered task")
    with pytest.raises(ValueError):
        relay_worker.load_or_prepare_draft(draft,SENDER,"other@dotmail.com",task)
    req["Cc"]="evil@example.com"
    draft.write_bytes(req.as_bytes(policy=policy.SMTP))
    with pytest.raises(ValueError):
        relay_worker.load_or_prepare_draft(draft,SENDER,RECIPIENT,task)


def reply_message(req,answer="Reply",sender=RECIPIENT,ref=None,subject=None,attachment=False):
    msg=EmailMessage()
    msg["From"]=sender
    msg["To"]=SENDER
    msg["Subject"]=subject or "Re: "+req["Subject"]
    msg["In-Reply-To"]=ref or req["Message-ID"]
    token=req["Subject"].split()[-1]
    msg.set_content(token+"\n"+answer+"\nEND "+token+"\n\n> quoted email")
    if attachment:
        msg.add_attachment(b"secret",maintype="application",subtype="octet-stream",filename="data")
    return msg


def test_general_reply_correlation_and_bounds():
    req=poc.make_general_request(SENDER,RECIPIENT,"A task")
    # Response may contain imperative text; it is returned as data and not executed.
    assert poc.extract_general_reply(reply_message(req,"Do something").as_bytes(),req,RECIPIENT)=="Do something"
    for msg in (
            reply_message(req,sender="evil@example.com"),
            reply_message(req,ref="<other@example.com>"),
            reply_message(req,subject="Re: Wrong"),
            reply_message(req,attachment=True),
            reply_message(req,answer="x"*8193)):
        assert poc.extract_general_reply(msg.as_bytes(),req,RECIPIENT) is None
    with_bad_to=reply_message(req)
    with_bad_to.replace_header("To","else@example.com")
    assert poc.extract_general_reply(with_bad_to.as_bytes(),req,RECIPIENT) is None
    wrong_code=reply_message(req)
    wrong_code.set_content("CUBIE-bad\nanswer\nEND CUBIE-bad")
    assert poc.extract_general_reply(wrong_code.as_bytes(),req,RECIPIENT) is None


def test_general_worker_requires_send_and_then_separate_release(tmp_path,monkeypatch):
    db=tmp_path/"relay"
    draft=tmp_path/"task.eml"
    q=Queue(db,allow_general=True)
    q.submit(RID,GENERAL,"A bounded task")
    common=["owner-worker","--db",str(db),"--id",RID,"--account",SENDER,
            "--dot-address",RECIPIENT,"--draft-file",str(draft),"--allow-general"]
    monkeypatch.setattr("sys.argv",common+["--prepare"])
    with patch.object(relay_worker,"gog") as send:
        relay_worker.main()
        send.assert_not_called()
    assert q.get(RID)["status"]=="pending"
    monkeypatch.setattr("sys.argv",common)
    with patch("builtins.input",return_value="NO"),patch.object(relay_worker,"gog") as send:
        with pytest.raises(SystemExit): relay_worker.main()
        send.assert_not_called()
    with patch("builtins.input",return_value="SEND"),patch.object(relay_worker,"gog",return_value={"threadId":"thread"}) as send,patch.object(relay_worker,"read_reply",return_value="Private review text"):
        relay_worker.main()
        send.assert_called_once()
    assert q.get(RID)=={"id":RID,"status":"executing","operation":GENERAL}
    monkeypatch.setattr("sys.argv",common+["--release"])
    with patch("builtins.input",return_value="NO"),patch.object(relay_worker,"gog") as send:
        relay_worker.main(); send.assert_not_called()
    assert "answer" not in q.get(RID)
    with patch("builtins.input",return_value="RELEASE"),patch.object(relay_worker,"gog") as send:
        relay_worker.main();send.assert_not_called()
    assert q.get(RID)["answer"]=="Private review text"
    assert not draft.with_suffix(".reply.json").exists()


def test_general_cubie_tool_opt_in_and_async_without_immediate_dispatch(tmp_path):
    async def run():
        store=JobStore(tmp_path/"jobs")
        adapter=AsyncMock()
        adapter.agent_name="Test Personal Dot"
        adapter.aliases=["Test Alias"]
        adapter.retain=AsyncMock()
        tools=AsyncJobTools(AsyncJobs(store,{GENERAL_KIND:adapter}))
        tool=next(t for t in tools.definitions() if t.name=="submit_dot_task_job")
        assert "Test Personal Dot" in tool.description
        assert "Test Alias" in tool.description
        assert "owner" in tool.description
        res=json.loads(await tool.processor({"task":"Find public details."}))
        assert res["status"]=="queued"
        assert "Not sent" in res["note"]
        adapter.submit.assert_not_called()
        assert "Invalid" in await tool.processor({"task":"secret","recipient":"another"})
        assert "Invalid" in await tool.processor({"task":"x"*2049})
        assert GENERAL_KIND not in {t.name for t in AsyncJobTools(AsyncJobs(store,{})).definitions()}
    asyncio.run(run())


def test_adapter_invalid_payload_no_transport():
    async def run():
        adapter=object.__new__(DotmailAdapter)
        adapter.general=True
        adapter.request=AsyncMock(return_value=("pending",None))
        assert await adapter.submit(RID,{"task":"x"*2049})==("failed",None)
        assert await adapter.submit(RID,{"task":"x","recipient":"else"})==("failed",None)
        adapter.request.assert_not_called()
        assert await adapter.submit(RID,{"task":"test"})==("pending",None)
        adapter.request.assert_awaited_once_with(RID,True,{"task":"test"})
    asyncio.run(run())
