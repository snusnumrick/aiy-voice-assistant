#!/usr/bin/env python3
"""Independent, text-only Muse gadget experiment. No Cubie imports or daemon."""
from __future__ import annotations

import argparse
import asyncio
import getpass
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import select
import stat
import sys
import time
import uuid

# Pin the vendored implementation rather than importing a system-wide SDK.
sys.path.insert(0, str(Path(__file__).resolve().parent / ".deps"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
from musegadget import config, identity, tls
from musegadget.link_client import Outcome
from musegadget.service import Service, send_and_wait

class UserError(RuntimeError):
    """A deliberately safe local diagnostic."""

STATE = Path.home() / ".local" / "state" / "cubie-muse-poc"


class DenyExecutor:
    """Neither advertise nor execute any device-side commands."""

    def specs(self, **kwargs):
        return {}

    def run(self, name, params, timeout_ms=None):
        return {"ok": False, "error": "Text-only gadget: device commands disabled"}


class ObservedLink:
    """Observe timing only; forward the SDK's stream and correlation unchanged."""
    def __init__(self, session, session_id, timing, started):
        self.session = session
        self.session_id = session_id
        self.timing = timing
        self.started = started

    def __getattr__(self, key):
        return getattr(self.session, key)

    async def subscribe_chat(self, session_id=None, *, opened=None):
        async for event in self.session.subscribe_chat(session_id, opened=opened):
            payload = event.get("payload")
            if isinstance(payload, dict) and (payload.get("session_id") or event.get("session_id")) == self.session_id:
                when = round(time.monotonic() - self.started, 3)
                kind = event.get("event")
                if kind in ("message.assistant", "delta.text_append", "delta.message_done") and any(
                        isinstance(payload.get(key), str) and payload[key].strip()
                        for key in ("text", "display_text", "content", "transcript")):
                    self.timing.setdefault("first_text_event_s", when)
                if kind in ("message.assistant", "delta.message_done"):
                    self.timing.setdefault("first_done_event_s", when)
                if kind == "task.status" and payload.get("status") in ("completed", "finished", "failed", "cancelled", "succeeded"):
                    self.timing.setdefault("task_terminal_event_s", when)
            yield event


class TextService(Service):
    """Reuse the SDK's authenticated session and token lifecycle, for one task."""

    def __init__(self, ident, token, prompt, session_id, wait_seconds):
        super().__init__(ident, DenyExecutor(), token, display_name="Cubie text POC",
                         model_id="cubie-text-poc", model_name="Cubie text POC", guide=None)
        self.prompt = prompt
        self.session_id = session_id
        self.wait_seconds = wait_seconds
        self.attempted = False
        self.result = None
        self.timing = {}
        self.started = time.monotonic()

    async def serve(self, session, vm, stop):
        runner = asyncio.create_task(session.run(stop))
        try:
            await session.wait_registered(timeout=30)
        except Exception:
            # Reconnection is allowed BEFORE a submission, never after it.
            stop.set()
            return await runner
        try:
            if self.attempted:
                return Outcome.STOPPED
            self.attempted = True
            self.timing["registered_s"] = round(time.monotonic() - self.started, 3)
            self.result = await exchange(session, self.prompt, self.session_id,
                                         self.wait_seconds, self.timing, self.started)
        except Exception as exc:
            # Transport failure may follow an accepted request; do not resend.
            self.result = {"ok": False, "sent": "unknown",
                           "error": type(exc).__name__}
        finally:
            self.stop()
            stop.set()
            await asyncio.gather(runner, return_exceptions=True)
        return Outcome.STOPPED


async def exchange(session, prompt, session_id, wait_seconds, timing, started):
    """One correlated SDK request; never repeat it after an ambiguous outcome."""
    async def measured_send():
        timing["send_started_s"] = round(time.monotonic() - started, 3)
        result = await session.send_chat(prompt, session_id)
        if result.get("ok"):
            timing["ack_s"] = round(time.monotonic() - started, 3)
        return result
    result = await send_and_wait(
        ObservedLink(session, session_id, timing, started), measured_send,
        session_id, wait_seconds,
    )
    timing["reply_finished_s"] = round(time.monotonic() - started, 3)
    return result


_WORKER_LINE_LIMIT = 128_000


def read_request(idle):
    """One private pipe, one request at a time; EOF or idle ends the worker."""
    if not select.select([sys.stdin.buffer], [], [], idle)[0]:
        return None
    line = sys.stdin.buffer.readline(_WORKER_LINE_LIMIT + 1)
    if not line:
        return None
    if len(line) > _WORKER_LINE_LIMIT or not line.endswith(b"\n"):
        raise UserError("Invalid worker frame")
    data = json.loads(line)
    if not isinstance(data, dict) or set(data) != {"session_id", "task", "wait"}:
        raise UserError("Invalid worker request")
    task, wait = data["task"], data["wait"]
    if (not isinstance(task, str) or not task.strip() or len(task.encode()) > 16000
            or type(wait) is not int or not 1 <= wait <= 3600):
        raise UserError("Invalid worker task")
    return str(uuid.UUID(data["session_id"])), task, wait


async def worker(idle):
    """Lazy SDK process with a single connected service and bounded idle life."""
    token = token_check()
    if config.pairing_problem(config.load_json(config.PAIRING_FILE)):
        raise UserError("No usable pairing; pair interactively first.")
    service = Service(identity.load_or_create(), DenyExecutor(), token,
                      display_name="Cubie text POC", model_id="cubie-text-poc",
                      model_name="Cubie text POC", guide=None)
    return await worker_loop(service, idle)


async def worker_loop(service, idle, read=read_request, emit=None):
    """Separate protocol loop from credential loading for encrypted offline tests."""
    if emit is None:
        emit = lambda record: print(json.dumps(record, ensure_ascii=False), flush=True)
    runner = None
    try:
        while True:
            request = await asyncio.to_thread(read, idle)
            if request is None:
                return 0
            session_id, task, wait = request
            started = time.monotonic()
            timing = {}
            warm = service._routable() is not None
            if runner is None:
                runner = asyncio.create_task(service.run())
            # Only reconnect BEFORE sending. A dead/expired connection can
            # never cause an already-attempted request to be resubmitted.
            until = started + 90
            while service._routable() is None and not runner.done() and time.monotonic() < until:
                await asyncio.sleep(.05)
            session = service._routable()
            if session is None:
                result = {"ok": False, "sent": "not_sent", "error": "Muse not connected"}
            else:
                timing["registered_s"] = round(time.monotonic() - started, 3)
                try:
                    result = await exchange(session, task, session_id, wait, timing, started)
                except Exception as exc:
                    result = {"ok": False, "sent": "unknown", "error": type(exc).__name__}
            record = {"session_id": session_id, "elapsed_s": round(time.monotonic()-started, 3),
                      **result, "timing": timing, "warm": warm}
            emit(record)
            # A partial or ambiguous answer must end this client lifecycle.
            if not result.get("ok") or result.get("partial") or not isinstance(result.get("reply"), str):
                return 2
    finally:
        service.stop()
        if runner is not None:
            await asyncio.gather(runner, return_exceptions=True)


def state_setup():
    # Use only a dedicated, user-owned, private directory.
    if os.geteuid() == 0:
        raise UserError("Run as an ordinary account, not root")
    os.environ.pop(config.CUSTOM_SERVER_HOSTS_ENV, None)
    os.environ.pop(config.SDK_TOKEN_ENV, None)
    os.environ[config.STATE_DIR_ENV] = str(STATE)
    if STATE.exists():
        s = STATE.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.geteuid() or s.st_mode & 0o077:
            raise UserError("State directory must be a private, owned directory (0700)")


def check_network_dependencies():
    version = importlib.metadata.version("websockets")
    if version != "15.0.1":
        raise UserError("Run bootstrap.sh with the chosen Python interpreter first.")


def token_check():
    token = config.sdk_token()
    if not token:
        raise UserError("No SDK token: pair interactively first")
    return token


def pair_adult():
    from musegadget.pair import PairOutcome, pair

    if platform.system() != "Linux":
        raise UserError("Initial phone pairing needs Linux with BlueZ")
    # Do not replace an existing paired identity, or prompt for tokens unnecessarily.
    if config.load_json(config.PAIRING_FILE):
        raise UserError("Already paired; leave the existing pairing intact")
    token = config.sdk_token()
    if not token:
        if not sys.stdin.isatty():
            raise UserError("Enter the SDK token on a private terminal")
        token = getpass.getpass("Muse SDK token: ").strip()
        # Validate with upstream's token parser; keep it out of process argv.
        os.environ[config.SDK_TOKEN_ENV] = token
        try:
            token = token_check()
            identity.load_or_create()
            # Create without following symlinks or overwriting another token.
            fd = os.open(STATE / config.SDK_TOKEN_FILE,
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w") as file:
                file.write(token + "\n")
                file.flush()
                os.fsync(file.fileno())
        finally:
            os.environ.pop(config.SDK_TOKEN_ENV, None)
    result = pair(on_open=lambda window: print(
        f"Pair {window.ble_name} using your own Muse phone app (developer devices enabled).",
        flush=True))
    print(result.outcome.value)
    return 0 if result.outcome is PairOutcome.PAIRED else 1


async def ask(prompt, wait, session_id=None):
    token = token_check()
    pairing = config.load_json(config.PAIRING_FILE)
    problem = config.pairing_problem(pairing)
    if problem:
        raise UserError("No usable pairing; pair interactively first.")
    # Dedicated conversation per submission, never the user's main thread.
    session_id = str(uuid.UUID(session_id)) if session_id else str(uuid.uuid4())
    print(json.dumps({"session_id": session_id, "status": "connecting"}), flush=True)
    service = TextService(identity.load_or_create(), token, prompt, session_id, wait)
    started = time.monotonic()
    try:
        await asyncio.wait_for(service.run(), timeout=90 + wait)
    except asyncio.TimeoutError:
        pass
    finally:
        service.stop()
    result = service.result
    if result is None:
        result = {"ok": False, "sent": "unknown" if service.attempted else "not_sent",
                  "error": "No task result before deadline. Do not automatically resend."}
    record = {"session_id": session_id, "elapsed_s": round(time.monotonic()-started, 3),
              **result, "timing": service.timing}
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return 0 if record.get("ok") and record.get("reply") is not None and not record.get("partial") else 2


def doctor():
    report = {"python": platform.python_version(), "machine": platform.machine(),
              "os": platform.platform(), "openssl": __import__("ssl").OPENSSL_VERSION}
    try:
        report["os_release"] = Path("/etc/os-release").read_text().splitlines()[0]
    except OSError:
        pass
    for name in ("cryptography", "websockets"):
        try:
            report[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report[name] = "missing"
    try:
        context = tls.client_context()
        report["tls"] = "ok"
        report["tls_ca_count"] = context.cert_store_stats()["x509_ca"]
        report["tls_hostname_verification"] = context.check_hostname
        report["tls_chain_verification"] = context.verify_mode.name
    except tls.TrustStoreError:
        report["tls"] = "untrusted system certificate store; do not connect"
    for name in ("dbus", "gi"):
        try:
            __import__(name)
            report[name] = "available"
        except ImportError:
            report[name] = "unavailable (needed only for initial Bluetooth pairing)"
    report["pairing"] = "present" if config.load_json(config.PAIRING_FILE) else "absent"
    print(json.dumps(report, indent=2))
    return 0 if report["tls"] == "ok" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("doctor", help="local-only checks (no network or device changes)")
    sub.add_parser("selftest", help="offline encrypted protocol test")
    p = sub.add_parser("pair", help="explicit phone pairing for an eligible adult's own account")
    p.add_argument("--adult-account", action="store_true", required=True)
    w = sub.add_parser("worker", help="serve private serial pipe requests with idle expiry")
    w.add_argument("--adult-account", action="store_true", required=True)
    w.add_argument("--idle", type=int, required=True)
    a = sub.add_parser("ask", help="submit one task and wait for result")
    a.add_argument("--adult-account", action="store_true", required=True)
    a.add_argument("--wait", type=int, default=3600, choices=range(1, 3601), metavar="SECONDS")
    a.add_argument("--session-id", type=lambda value: str(uuid.UUID(value)), help="Preallocated unique conversation ID")
    source = a.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt-file", type=Path,
                        help="read private task text from a file instead of command arguments")
    source.add_argument("--prompt-stdin", action="store_true",
                        help="read task text from stdin (no command argument or file)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    # Do not emit potentially private text from unanticipated upstream failures.
    logging.getLogger("musegadget").setLevel(logging.CRITICAL)
    try:
        state_setup()
        if args.mode == "doctor":
            return doctor()
        if args.mode == "selftest":
            from selftest import run
            return run()
        check_network_dependencies()
        if args.mode == "pair":
            return pair_adult()
        if args.mode == "worker":
            if not 1 <= args.idle <= 3600:
                raise UserError("Invalid idle timeout")
            return asyncio.run(worker(args.idle))
        if args.prompt_stdin:
            raw = sys.stdin.buffer.read(16001)
            if len(raw) > 16000:
                raise UserError("Task must be 1–16000 UTF-8 bytes")
            prompt = raw.decode("utf-8").strip()
        else:
            prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        if not prompt or len(prompt.encode()) > 16000:
            raise UserError("Task must be 1–16000 UTF-8 bytes")
        return asyncio.run(ask(prompt, args.wait, args.session_id))
    except UserError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, ImportError, tls.TrustStoreError) as exc:
        # Do not emit upstream exception messages that might contain input/credentials.
        print(f"Stopped: {type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
