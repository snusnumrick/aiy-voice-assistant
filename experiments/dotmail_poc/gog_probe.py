"""Owner-operated isolated one-message Gog CLI probe; no public network listener."""
import argparse
import base64
import json
import subprocess
import time
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr

from .poc import make_request, extract_reply
from .env_config import load_local_environment, add_address_arguments, validate_addresses


def gog(account, command, *, raw=None, dry_run=False, read_only=True):
    # An explicit fixed command allowlist, no shell or caller-controlled extra args.
    operation = ".".join(command[:2])
    if operation not in {"gmail.send", "gmail.raw", "gmail.thread"}:
        raise ValueError("Unsupported operation")
    if operation == "gmail.thread" and (len(command) < 3 or command[2] != "get"):
        raise ValueError("Only thread reads are allowed")
    exact = "gmail.thread.get" if operation == "gmail.thread" else operation
    argv = ["gog", "--account="+account, "--no-input", "--json",
            "--enable-commands-exact="+exact]
    if read_only:
        argv += ["--readonly", "--gmail-no-send"]
    if dry_run:
        argv.append("--dry-run")
    result = subprocess.run(argv + command, input=raw, capture_output=True,
                            timeout=30, check=True)
    return json.loads(result.stdout)


def read_raw(account, message_id):
    message = gog(account, ["gmail", "raw", message_id, "--format=raw"])
    raw = message.get("raw", "")
    if not isinstance(raw, str) or len(raw) > 100000:
        return None
    try:
        return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    except ValueError:
        return None


def read_reply(account, thread_id, req, dot, extractor=extract_reply):
    data = gog(account, ["gmail", "thread", "get", thread_id])
    thread = data.get("thread", data)
    messages = thread.get("messages", [])
    # Gmail replaces the caller-supplied RFC822 Message-ID during send.
    # Retrieve canonical identity only from the SENT member of the exact
    # returned thread, then match the actual request nonce and address/body.
    canonical = None
    for item in messages:
        if "SENT" not in item.get("labelIds", []):
            continue
        raw = read_raw(account, item["id"])
        if not raw:
            continue
        sent = BytesParser(policy=policy.default).parsebytes(raw)
        part = sent.get_body(preferencelist=("plain",))
        if (len(sent.get_all("From",[]))==1 and len(sent.get_all("To",[]))==1
                and not sent.get_all("Cc") and not sent.get_all("Bcc")
                and str(sent["To"] or "").casefold()==dot.casefold()
                and not any(p.get_filename() or p.get_content_disposition()=="attachment" for p in sent.walk())
                and parseaddr(sent["From"] or "")[1].casefold() == account.casefold()
                and parseaddr(sent["To"] or "")[1].casefold() == dot.casefold()
                and str(sent["Subject"] or "") == str(req["Subject"])
                and part is not None
                and part.get_content().strip() == req.get_content().strip()
                and sent["Message-ID"]):
            if canonical is not None:
                raise RuntimeError("Multiple matching sent messages; no automatic retry")
            canonical = sent
    if canonical is None:
        return None
    for item in messages:
        if "INBOX" not in item.get("labelIds", []):
            continue
        raw = read_raw(account, item["id"])
        if raw:
            response = extractor(raw, canonical, dot)
            if response:
                return response
    return None


def main():
    load_local_environment()
    p=argparse.ArgumentParser(description=__doc__)
    add_address_arguments(p)
    p.add_argument("--send",action="store_true")
    a=p.parse_args()
    validate_addresses(p, a)
    req=make_request(a.account,a.dot_address)
    if a.send:
        print(req["From"],req["To"],req["Subject"],req.get_content(),sep="\n")
        if input("Type SEND to approve exactly this one message: ").strip()!="SEND":
            raise SystemExit("Cancelled")
    result=gog(a.account,["gmail","send","--raw-file=-"],
               raw=req.as_bytes(policy=policy.SMTP), dry_run=not a.send, read_only=False)
    if not a.send:
        if not result.get("dry_run"):
            raise SystemExit("Expected dry-run confirmation")
        print("Gog dry-run accepted. No email sent.")
        return
    tid=result.get("threadId") or result.get("thread_id") or result.get("message",{}).get("threadId")
    if not tid:
        raise SystemExit("No thread ID; no automatic replacement")
    started=time.monotonic()
    while time.monotonic()-started<120:
        reply=read_reply(a.account,tid,req,a.dot_address)
        if reply:
            print("Correlated reply received:",reply)
            return
        time.sleep(3)
    print("No matching reply; no automatic resend")


if __name__=="__main__":
    main()
