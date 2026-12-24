"""Local owner-approved worker for the fixed public-capital proof, not a server."""
import argparse
import os
import json
import hashlib
import re
import time
from pathlib import Path
from email.parser import BytesParser
from email.utils import parseaddr
from .relay import Queue, GENERAL, TEST, bounded_text, MAX_TASK_BYTES, MAX_ANSWER_BYTES
from .poc import make_request, make_general_request, general_body, extract_general_reply
from .gog_probe import gog, read_reply
from .env_config import load_local_environment, add_address_arguments, validate_addresses
from email import policy



def load_or_prepare_draft(path, sender, recipient, task=None):
    """Persist a draft bound to the exact queued task and local addresses."""
    if task is not None and not bounded_text(task,MAX_TASK_BYTES):
        raise ValueError("Invalid task")
    path = Path(path)
    if not path.exists():
        msg = make_request(sender, recipient) if task is None else make_general_request(sender,recipient,task)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(msg.as_bytes(policy=policy.SMTP))
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError("Draft must be a private regular file")
    raw = path.read_bytes()
    if len(raw) > 16384:
        raise ValueError("Draft too large")
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    subject = str(msg["Subject"] or "")
    prefix = "Cubie isolated mail test" if task is None else "Cubie delegated task"
    match = re.fullmatch(prefix+r" (CUBIE-[a-f0-9]{24})", subject)
    permitted = {"from", "to", "subject", "message-id", "content-type",
                 "content-transfer-encoding", "mime-version"}
    if (not match or any(k.lower() not in permitted for k in msg.keys())
            or len(msg.get_all("From", [])) != 1 or len(msg.get_all("To", [])) != 1
            or str(msg["From"]) != sender or str(msg["To"]) != recipient
            or parseaddr(msg["From"])[1] != sender or parseaddr(msg["To"])[1] != recipient
            or not msg["Message-ID"] or msg.is_multipart()
            or msg.get_content_type() != "text/plain"):
        raise ValueError("Draft must be the exact scope-limited mail test")
    expected = ("Reply by email with only the capital city of Portugal and the code "
                + match.group(1) + ". No other actions.")
    if task is not None:
        expected=general_body(task,match.group(1))
    if msg.get_content().strip().replace("\r\n","\n") != expected.strip():
        raise ValueError("Unexpected draft text")
    return msg



def stage_reply(path, rid, req, reply):
    if not bounded_text(reply,MAX_ANSWER_BYTES):
        raise ValueError("Invalid reply")
    raw=json.dumps({"id":rid,"draft":hashlib.sha256(req.as_bytes(policy=policy.SMTP)).hexdigest(),
                    "reply":reply},ensure_ascii=False).encode("utf-8")
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(raw)


def load_staged_reply(path,rid,req):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077 or path.stat().st_size>65536:
        raise ValueError("Reply must be a private regular file")
    data=json.loads(path.read_bytes())
    if (not isinstance(data,dict) or set(data)!={"id","draft","reply"} or data["id"]!=rid
            or data["draft"]!=hashlib.sha256(req.as_bytes(policy=policy.SMTP)).hexdigest()
            or not bounded_text(data["reply"],MAX_ANSWER_BYTES)):
        raise ValueError("Staged reply not bound to this exact draft")
    return data["reply"]


def main():
    load_local_environment()
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("db","id"):p.add_argument("--"+k,required=True)
    add_address_arguments(p)
    p.add_argument("--draft-file",type=Path)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--allow-general",action="store_true")
    p.add_argument("--reject",action="store_true")
    p.add_argument("--show-reply",action="store_true")
    p.add_argument("--release",action="store_true")
    p.add_argument("--withhold",action="store_true")
    a=p.parse_args()
    validate_addresses(p, a)
    if a.prepare and a.draft_file is None:
        p.error("--prepare requires --draft-file")
    q=Queue(a.db,allow_general=a.allow_general)
    record=q.get_for_owner(a.id)
    general=record["operation"]==GENERAL
    if general and not a.allow_general:
        raise SystemExit("General tasks not enabled; no email.")
    if a.show_reply or a.release or a.withhold:
        if not general or record["status"]!="executing" or a.draft_file is None:
            raise SystemExit("No executing general request with a private draft.")
        req=load_or_prepare_draft(a.draft_file,a.account,a.dot_address,record["task"])
        result_path=a.draft_file.with_suffix(".reply.json")
        reply=load_staged_reply(result_path,a.id,req)
        if a.withhold:
            q.finish_real(a.id,"withheld")
        else:
            print("Correlated answer (untrusted text):\n"+reply,flush=True)
            if a.show_reply:
                return
            if input("Type RELEASE to disclose this exact answer to Cubie: ").strip()!="RELEASE":
                print("Not released; reply stays in local owner-only storage.")
                return
            q.finish_real(a.id,"complete",reply)
        result_path.unlink()
        print("Reply released to Cubie." if a.release and not a.withhold else "Reply withheld.")
        return
    if record["status"]!="pending":
        raise SystemExit("Request is not pending; no email.")
    if a.reject:
        q.reject_pending(a.id)
        print("Rejected pending request; no email sent.")
        return
    if general and a.draft_file is None:
        p.error("General requests require a stable private --draft-file")
    req=(load_or_prepare_draft(a.draft_file,a.account,a.dot_address,record["task"])
         if a.draft_file is not None else make_request(a.account,a.dot_address))
    print(req["From"],req["To"],req["Subject"],req.get_content(),sep="\n",flush=True)
    if a.prepare:
        print("Prepared only; no email sent.",flush=True)
        return
    if input("Type SEND to approve exactly this single message: ").strip()!="SEND":
        raise SystemExit("Not sent; request remains pending.")
    q.claim_real(a.id)
    try:
        result=gog(a.account,["gmail","send","--raw-file=-"],raw=req.as_bytes(policy=policy.SMTP),read_only=False)
        tid=result.get("threadId") or result.get("thread_id") or result.get("message",{}).get("threadId")
        if not tid: raise RuntimeError("No thread ID")
        started=time.monotonic()
        while time.monotonic()-started<120:
            reply=(read_reply(a.account,tid,req,a.dot_address,extract_general_reply) if general
                   else read_reply(a.account,tid,req,a.dot_address))
            if reply:
                if general:
                    # Do not expose private reply to the sandbox/relay until a
                    # separately reviewed local RELEASE command.
                    stage_reply(a.draft_file.with_suffix(".reply.json"),a.id,req,reply)
                    print("Correlated answer staged locally; use --show-reply, then --release or --withhold.",flush=True)
                    return
                q.finish_real(a.id,"complete","Lisbon")
                print("Correlated answer released in %.1fs"%(time.monotonic()-started))
                return
            time.sleep(3)
        q.finish_real(a.id,"no-reply")
    except (Exception, KeyboardInterrupt):
        q.finish_real(a.id,"unknown")
        raise SystemExit("Delivery or result uncertain; no automatic retry")


if __name__=="__main__":main()
