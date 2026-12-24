import time
from unittest.mock import Mock, patch
from email import policy
from email.message import EmailMessage
from experiments.dotmail_poc.auto_worker import AutomaticWorker, extract_authenticated_reply, prepare_auto_draft
from experiments.dotmail_poc.relay import Queue, GENERAL

SENDER="owner@example.com"
RECIPIENT="agent@dotmail.com"
RID="a"*32
TASK="What is the weather tomorrow?"


def test_auto_worker_sends_once_and_returns_reply_after_restart(tmp_path):
    q=Queue(tmp_path/"queue.db", allow_general=True)
    q.submit(RID,GENERAL,TASK)
    send=Mock(return_value={"threadId":"a1b2c3"})
    receive=Mock(return_value=None)
    w=AutomaticWorker(q,tmp_path,SENDER,RECIPIENT,send=send,receive=receive)
    w.step()
    assert q.get(RID)["status"]=="executing"
    assert send.call_count==1
    assert receive.call_count==1
    receive.return_value="Fixture result"
    w2=AutomaticWorker(q,tmp_path,SENDER,RECIPIENT,send=send,receive=receive)
    w2.step()
    assert send.call_count==1
    assert q.get(RID)["answer"]=="Fixture result"
    w2.step()
    assert send.call_count==1
    assert send.call_args.args[0]==SENDER
    assert send.call_args.args[1]==["gmail","send","--raw-file=-"]


def test_ambiguous_send_never_retried(tmp_path):
    q=Queue(tmp_path/"queue.db",allow_general=True)
    q.submit(RID,GENERAL,TASK)
    send=Mock(side_effect=TimeoutError)
    w=AutomaticWorker(q,tmp_path,SENDER,RECIPIENT,send=send,receive=Mock())
    w.step()
    w.step()
    assert send.call_count==1 and q.get(RID)["status"]=="unknown"


def test_authentication_and_correlation_required(tmp_path):
    req=prepare_auto_draft(tmp_path/"task.eml",SENDER,RECIPIENT,TASK)
    reply=EmailMessage()
    reply["From"]=RECIPIENT
    reply["To"]=SENDER
    reply["Subject"]="Re: "+str(req["Subject"])
    reply["In-Reply-To"]=req["Message-ID"]
    token=req["Subject"].split()[-1]
    reply.set_content(token+"\nFixture answer\nEND "+token)
    assert extract_authenticated_reply(reply.as_bytes(policy=policy.SMTP),req,RECIPIENT) is None
    reply["Authentication-Results"]="mx.google.com; dkim=pass header.i=@dotmail.com; dmarc=pass (p=REJECT) header.from=dotmail.com"
    assert extract_authenticated_reply(reply.as_bytes(policy=policy.SMTP),req,RECIPIENT)=="Fixture answer"
    del reply["Authentication-Results"]
    reply["Authentication-Results"]="mx.google.com; dkim=pass header.i=@evil.example; dmarc=fail header.from=dotmail.com"
    assert extract_authenticated_reply(reply.as_bytes(policy=policy.SMTP),req,RECIPIENT) is None


def test_owner_template_and_previous_exact_draft(tmp_path):
    from experiments.dotmail_poc.relay_worker import load_or_prepare_draft
    p=tmp_path/"existing.eml"
    first=load_or_prepare_draft(p,SENDER,RECIPIENT,TASK)
    assert prepare_auto_draft(p,SENDER,RECIPIENT,TASK).as_bytes(policy=policy.SMTP)==first.as_bytes(policy=policy.SMTP)
    p=tmp_path/"auto.eml"
    new=prepare_auto_draft(p,SENDER,RECIPIENT,TASK)
    assert "does not approve separate consequential actions" in new.get_content()
    assert prepare_auto_draft(p,SENDER,RECIPIENT,TASK).as_bytes(policy=policy.SMTP)==new.as_bytes(policy=policy.SMTP)

def test_one_hour_reply_deadline_persists_across_worker_restart(tmp_path):
    q=Queue(tmp_path/"queue.db", allow_general=True)
    q.submit(RID,GENERAL,TASK)
    send=Mock(return_value={"threadId":"a1b2c3"})
    receive=Mock(return_value=None)
    start=time.time()
    with patch("experiments.dotmail_poc.auto_worker.time.time",return_value=start):
        AutomaticWorker(q,tmp_path,SENDER,RECIPIENT,send=send,receive=receive).step()
    with patch("experiments.dotmail_poc.auto_worker.time.time",return_value=start+3599):
        AutomaticWorker(q,tmp_path,SENDER,RECIPIENT,send=send,receive=receive).step()
        assert q.get(RID)["status"]=="executing"
    with patch("experiments.dotmail_poc.auto_worker.time.time",return_value=start+3601):
        AutomaticWorker(q,tmp_path,SENDER,RECIPIENT,send=send,receive=receive).step()
        assert q.get(RID)["status"]=="no-reply"
    assert send.call_count==1
