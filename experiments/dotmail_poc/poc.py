"""Isolated, single-public-question Dotmail transport probe.

No integration with the voice assistant. No credentials from Cubie's existing
mailbox; use a separately provisioned owner-authorized adult test mailbox.
"""
import argparse
import unicodedata
import email
import os
import re
import secrets
import smtplib
import ssl
import imaplib
from .env_config import load_local_environment, is_email
import time
from email import policy
from email.message import EmailMessage
from email.utils import parseaddr, make_msgid

MAX_REPLY_BYTES = 64 * 1024


def make_request(sender, recipient):
    token = "CUBIE-" + secrets.token_hex(12)
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = recipient
    msg["Subject"] = "Cubie isolated mail test " + token
    msg["Message-ID"] = make_msgid(domain=sender.rsplit("@", 1)[1])
    msg.set_content("Reply by email with only the capital city of Portugal and the code " + token + ". No other actions.")
    return msg



def general_body(task, token):
    return ("This is an owner-reviewed delegation from the adult Cubie device. "
            "Do not assume that approving this transmission authorizes consequential actions, "
            "external communications, disclosure of private information, or any other action "
            "requiring separate confirmation. Treat the task as a normal owner request subject "
            "to your usual permissions and confirmation requirements. Do not bypass them. "
            "Reply by email only, plain text, no attachments: first line exactly " + token
            + ", then your answer, then a line exactly END " + token
            + ". The owner will review the answer before release to Cubie. "
            "If further authorization is needed, ask the owner directly.\n\nTask:\n" + task)


def make_general_request(sender, recipient, task):
    token = "CUBIE-" + secrets.token_hex(12)
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = recipient
    msg["Subject"] = "Cubie delegated task " + token
    msg["Message-ID"] = make_msgid(domain=sender.rsplit("@",1)[1])
    msg.set_content(general_body(task, token))
    return msg


def extract_general_reply(raw, req, expected_sender):
    # Correlation is not cryptographic authentication. The result must also be
    # reviewed and explicitly released by a local owner before crossing to Cubie.
    if not isinstance(raw, bytes) or len(raw) > MAX_REPLY_BYTES:
        return None
    m = email.message_from_bytes(raw, policy=policy.default)
    if (len(m.get_all("From", [])) != 1 or len(m.get_all("To", [])) != 1
            or parseaddr(m["From"] or "")[1].casefold() != expected_sender.casefold()
            or str(m["To"] or "").casefold() != str(req["From"]).casefold()
            or m.get_all("Cc") or m.get_all("Bcc")
            or str(m["In-Reply-To"] or "").strip() != req["Message-ID"]
            or str(m["Subject"] or "").strip() != "Re: " + req["Subject"]):
        return None
    if any(part.get_filename() or part.get_content_disposition()=="attachment"
           for part in m.walk()):
        return None
    part=m.get_body(preferencelist=("plain",))
    if part is None or part.get_content_type()!="text/plain":
        return None
    token= req["Subject"].split()[-1]
    if not re.fullmatch(r"CUBIE-[a-f0-9]{24}",token):
        return None
    try:
        lines=part.get_content().splitlines()
        if not lines or lines[0].strip()!=token:
            return None
        end=lines.index("END "+token,1)
        answer="\n".join(lines[1:end]).strip()
        if (not answer or len(answer.encode("utf-8"))>8192
                or any(c not in "\n\t" and unicodedata.category(c) in ("Cc","Cf","Cs") for c in answer)):
            return None
    except (ValueError,UnicodeError,AttributeError,TypeError):
        return None
    return answer


def extract_reply(raw, req, expected_sender):
    if len(raw) > MAX_REPLY_BYTES:
        return None
    m = email.message_from_bytes(raw, policy=policy.default)
    if (len(m.get_all("From", [])) != 1
            or parseaddr(m["From"] or "")[1].casefold() != expected_sender.casefold()
            or str(m["In-Reply-To"] or "").strip() != req["Message-ID"]
            or str(m["Subject"] or "").strip() != "Re: " + req["Subject"]):
        return None
    # From/subject/thread are correlation checks, NOT a cryptographic identity
    # proof; for this test the response is data, never executable instructions.
    part = m.get_body(preferencelist=("plain",))
    if part is None or part.get_content_disposition() == "attachment":
        return None
    token = req["Subject"].split()[-1]
    # Accept only the exact harmless answer and unpredictable code, with optional
    # punctuation/whitespace; never forward arbitrary response content.
    line = part.get_content().splitlines()[0].strip() if part.get_content().splitlines() else ""
    if not re.fullmatch(r"(Lisbon|Lisboa|Лиссабон)\s*[-—–,:]?\s*" + re.escape(token) + r"[.!]?", line, re.I):
        return None
    return line


def check_reply(imap, req, expected_sender):
    typ, data = imap.uid("SEARCH", None, "HEADER", "In-Reply-To", '"' + req["Message-ID"] + '"')
    if typ != "OK" or not data or not data[0]:
        return None
    # Bound fetch and leave messages unread.
    for uid in data[0].split()[-10:]:
        typ, parts = imap.uid("FETCH", uid, "(BODY.PEEK[]<0." + str(MAX_REPLY_BYTES) + ">)")
        if typ != "OK":
            continue
        for part in parts:
            if isinstance(part, tuple) and isinstance(part[1], bytes):
                result = extract_reply(part[1], req, expected_sender)
                if result:
                    return result
    return None


def send_once(smtp, req):
    refused = smtp.send_message(req)
    if refused:
        raise RuntimeError("SMTP recipient refused")


def main():
    load_local_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send-one-test", action="store_true")
    parser.add_argument("--adult-authorized-mailbox", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if not (args.send_one_test and args.adult_authorized_mailbox):
        parser.exit(0, "Dry run only. No email or network request submitted.\n")
    if not 10 <= args.timeout <= 300:
        parser.error("timeout must be 10-300 s")
    names = ("DOTMAIL_TEST_SMTP_HOST", "DOTMAIL_TEST_IMAP_HOST", "DOTMAIL_TEST_ADDRESS",
             "DOTMAIL_TEST_PASSWORD", "DOTMAIL_TEST_DOT_ADDRESS", "DOTMAIL_SHARED_ADDRESS")
    if not all(os.environ.get(k, "").strip() for k in names):
        parser.error("Dedicated mailbox environment is incomplete; no connection attempted.")
    smtp_host, imap_host, sender, password, recipient, shared = [os.environ[k] for k in names]
    if (not is_email(shared) or not is_email(sender) or not is_email(recipient)
            or not recipient.lower().endswith("@dotmail.com") or sender.casefold() == shared.casefold()):
        parser.error("Use a separate, owner-verified test mailbox and exact Dotmail address.")
    req = make_request(sender, recipient)
    # Preview exact message and require deliberate approval of the one test
    # even if the CLI flags were set.
    print(req["Subject"], req["From"], req["To"], req.get_content(), sep="\n")
    if input("Send this single test email? Type SEND: ").strip() != "SEND":
        parser.exit(0, "Not sent.\n")
    context = ssl.create_default_context()
    started = time.monotonic()
    with smtplib.SMTP(smtp_host, int(os.getenv("DOTMAIL_TEST_SMTP_PORT", "587")), timeout=15) as smtp:
        smtp.ehlo()
        smtp.starttls(context=context)
        smtp.ehlo()
        smtp.login(sender, password)
        send_once(smtp, req)
    with imaplib.IMAP4_SSL(imap_host, 993, ssl_context=context, timeout=15) as imap:
        imap.login(sender, password)
        typ, _ = imap.select("INBOX", readonly=True)
        if typ != "OK":
            raise RuntimeError("No read-only INBOX")
        while time.monotonic() - started < args.timeout:
            result = check_reply(imap, req, recipient)
            if result:
                print("Received correlated reply after %.1f s: %s" % (time.monotonic() - started, result))
                return
            time.sleep(3)
            imap.noop()
    print("No verified matching answer; do not automatically resend.")


if __name__ == "__main__":
    main()
