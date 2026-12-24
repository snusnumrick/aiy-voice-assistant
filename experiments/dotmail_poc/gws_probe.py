"""Owner-operated GWS relay probe. No network listener or arbitrary command input."""
import argparse
import base64
import json
import subprocess
import time
from email import policy

from .poc import make_request, extract_reply
from .env_config import load_local_environment, add_address_arguments, validate_addresses


def gws(method, params, data=None, dry_run=False):
    # Caller supplies only fixed method names and validated request fields.
    cmd = ["gws", "gmail", "users", *method, "--params", json.dumps(params), "--format", "json"]
    if data is not None:
        cmd.extend(["--json", json.dumps(data)])
    if dry_run:
        cmd.append("--dry-run")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=25, check=True)
    response = json.loads(result.stdout)
    if "error" in response:
        raise RuntimeError("Gmail CLI rejected the request; no replacement send.")
    return response


def request_body(req):
    return {"raw": base64.urlsafe_b64encode(req.as_bytes(policy=policy.SMTP)).decode("ascii")}


def read_reply(thread_id, req, dot_address):
    response = gws(["threads", "get"], {"userId":"me", "id":thread_id, "format":"full"})
    for msg in response.get("messages", []):
        if "INBOX" not in msg.get("labelIds", []):
            continue
        raw = gws(["messages","get"], {"userId":"me","id":msg["id"],"format":"raw"}).get("raw", "")
        if not isinstance(raw, str) or len(raw) > 100000:
            continue
        try:
            data = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
        except ValueError:
            continue
        answer = extract_reply(data, req, dot_address)
        if answer:
            return answer
    return None


def main():
    load_local_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="Perform one owner-approved public-knowledge test")
    add_address_arguments(parser, account=False)
    args = parser.parse_args()
    validate_addresses(parser, args, account=False)
    if not args.send:
        req=make_request("owner@example.com", args.dot_address)
        result=gws(["messages","send"], {"userId":"me"}, request_body(req), dry_run=True)
        assert result.get("dry_run") is True
        print("GWS send schema accepted in dry run. No mail sent.")
        return
    if args.dot_address == "example@dotmail.com":
        parser.error("Specify the real Dotmail recipient before sending.")
    profile = gws(["getProfile"], {"userId":"me"})
    sender = profile.get("emailAddress")
    if not isinstance(sender,str) or "@" not in sender:
        raise SystemExit("No verified profile; no request.")
    req = make_request(sender, args.dot_address)
    print(req["From"], req["To"], req["Subject"], req.get_content(), sep="\n")
    if input("Type SEND to approve exactly this one message: ").strip() != "SEND":
        raise SystemExit("No message sent.")
    started=time.monotonic()
    result=gws(["messages","send"], {"userId":"me"}, request_body(req))
    thread=result.get("threadId")
    if not isinstance(thread,str):
        raise SystemExit("No thread ID; delivery uncertain; do not resend.")
    while time.monotonic()-started < 120:
        reply=read_reply(thread, req, args.dot_address)
        if reply:
            print("Correlated reply after %.1fs: %s" % (time.monotonic()-started, reply))
            return
        time.sleep(3)
    print("No correlated reply; do not resend automatically.")


if __name__ == "__main__":
    main()
