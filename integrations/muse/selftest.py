"""No network, Bluetooth, credentials, files or system changes: encrypted mock VM."""
from __future__ import annotations
import asyncio
import json

from fake_vm import FakeVm, Pipe
from musegadget.identity import Identity
from musegadget.link_client import LinkSession, Outcome
from musegadget.noise import ApplicationResponse, BodyChunk, Header, ServiceFrame
from poc import DenyExecutor, TextService, worker_loop
from musegadget.service import Service

SESSION = "00000000-0000-4000-8000-000000000001"
PROMPT = "What is 2 + 2? Reply just with the answer."


def event(name, message_id=None, **data):
    payload = {"session_id": SESSION, **data}
    if message_id:
        payload["message_id"] = message_id
    return {"type": "event", "event": name, "payload": payload}


async def check(mode):
    service = TextService(Identity("02:00:00:ab:cd:ef"), None, PROMPT, SESSION,
                          1 if mode in ("timeout", "unacknowledged") else 5)
    queues = asyncio.Queue(), asyncio.Queue()
    client, server = Pipe(*queues), Pipe(*reversed(queues))
    vm = FakeVm(server)

    async def connect(url, headers):
        assert url.startswith("wss://mock.invalid/")
        assert headers == {"Authorization": "Bearer mock-only"}
        return client

    session = LinkSession(noise_host="mock.invalid", vm_id="test",
                          vm_auth_token="mock-only", device=service.describe(),
                          run_command=service.run_command, connect=connect)
    stop = asyncio.Event()
    task = asyncio.create_task(service.serve(session, {}, stop))
    try:
        await vm.handshake()
        await vm.accept_control_stream()
        reg = await vm.next_message()
        assert reg["method"] == "link.register"
        assert reg["params"]["commands_v2"] == {}
        assert "guide" not in reg["params"]["commands_v2"]
        await vm.send_message({"type": "res", "id": reg["id"], "ok": True})
        # Even a VM that ignores the advertised capability list cannot run commands.
        await vm.send_message({"method": "link.invoke", "id": "test-deny",
                               "command": "system.run", "params": {"command": "not executed"}})
        subscribe = None
        denied = False
        while not (subscribe and denied):
            frame = await vm.next_frame()
            if frame.kind == "request":
                assert frame.value.path == "/chat/subscribe"
                assert json.loads(frame.value.body) == {"session_id": SESSION}
                subscribe = frame
            elif frame.kind == "body_chunk":
                for message in vm.messages.feed(frame.value.data):
                    if message.get("id") == "test-deny":
                        assert message.get("ok") is False
                        denied = True
        await vm.send_frame(ServiceFrame.response(
            subscribe.stream_id, ApplicationResponse(
                status=404 if mode == "fresh_chat" else 200,
                headers=[Header("Content-Type", "application/x-ndjson")],
                end_body=(mode == "fresh_chat"))))
        post = await vm.next_frame()
        assert post.value.path == "/chat/stream"
        payload = json.loads(post.value.body)
        assert payload == {"message": PROMPT, "output_modality": "text",
                           "device_id": "gadget-abcdef", "session_id": SESSION}
        ack = {"message_id": "u1", "session_id": SESSION, "is_thread": True}
        if mode != "unacknowledged":
            await vm.send_frame(ServiceFrame.response(
                post.stream_id, ApplicationResponse(status=200,
                body=json.dumps(ack).encode(), end_body=True)))
        if mode == "fresh_chat":
            subscribe = await vm.next_frame()
            assert subscribe.value.path == "/chat/subscribe"
            await vm.send_frame(ServiceFrame.response(subscribe.stream_id,
                ApplicationResponse(status=200,
                    headers=[Header("Content-Type", "application/x-ndjson")], end_body=False)))
        if mode in ("success", "fresh_chat"):
            events = [
                # Foreign chat events are not our reply.
                {"type": "event", "event": "message.assistant",
                 "payload": {"session_id": "foreign", "message_id": "bad",
                             "display_text": "Wrong"}} ,
                event("message.user", "u1", role="user", text=PROMPT),
                event("agent.status", activity_code="thinking"),
                event("delta.message_start", "r1"),
                event("delta.text_append", "r1", parent_message_id="r1", text="Four."),
                event("delta.message_done", "r1", display_text="Four."),
                event("task.status", status="completed"),
                event("agent.status", activity_code="idle"),
            ]
            await vm.send_frame(ServiceFrame.body_chunk(subscribe.stream_id,
                BodyChunk(data=b"".join(json.dumps(e).encode()+b"\n" for e in events))))
        assert await task is Outcome.STOPPED
        result = service.result
        if mode == "unacknowledged":
            assert not result["ok"] and result["sent"] == "unknown", result
        else:
            assert result["ok"] and result["response"] == ack
            if mode in ("success", "fresh_chat"):
                assert result["reply"] == "Four.", result
                assert service.timing["registered_s"] <= service.timing["send_started_s"] <= service.timing["ack_s"]
                assert service.timing["first_text_event_s"] <= service.timing["first_done_event_s"] <= service.timing["reply_finished_s"]
                assert service.timing["task_terminal_event_s"] <= service.timing["reply_finished_s"]
            else:
                assert result["reply"] is None and "detail" in result
        assert service.attempted
        # No repeat submission after timeout or success.
        assert service._stop.is_set()
    finally:
        stop.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def check_warm_connection():
    """Two distinct tasks: one actual Noise handshake, no repeat sends."""
    class ConnectedService(Service):
        def __init__(self):
            super().__init__(Identity("02:00:00:ab:cd:ef"), DenyExecutor(), guide=None)
            self.starts = 0
            self.session = None
        async def run(self):
            self.starts += 1
            await self.session.run(self._stop)
        def _routable(self):
            return self.session if self.session.registered_at is not None else None

    service = ConnectedService()
    queues = asyncio.Queue(), asyncio.Queue()
    client, server = Pipe(*queues), Pipe(*reversed(queues))
    vm = FakeVm(server)
    async def connect(url, headers):
        assert headers == {"Authorization": "Bearer mock-only"}
        return client
    service.session = LinkSession(noise_host="mock.invalid", vm_id="test",
                          vm_auth_token="mock-only", device=service.describe(),
                          run_command=service.run_command, connect=connect)
    second = "00000000-0000-4000-8000-000000000002"
    requests = iter([(SESSION, "first question", 5), (second, "second question", 5), None])
    results = []
    task = asyncio.create_task(worker_loop(service, 3, read=lambda idle: next(requests),
                                           emit=results.append))
    try:
        await vm.handshake()
        await vm.accept_control_stream()
        reg = await vm.next_message()
        assert reg["method"] == "link.register"
        assert reg["params"]["commands_v2"] == {}
        await vm.send_message({"type":"res","id":reg["id"],"ok":True})
        for sid, question, answer in ((SESSION,"first question","First answer"),
                                       (second,"second question","Second answer")):
            # Cancel/close frames from the previous subscription are allowed.
            while True:
                subscribe = await vm.next_frame()
                if subscribe.kind == "request":
                    break
            assert subscribe.value.path == "/chat/subscribe"
            assert json.loads(subscribe.value.body) == {"session_id":sid}
            await vm.send_frame(ServiceFrame.response(subscribe.stream_id, ApplicationResponse(
                status=200, headers=[Header("Content-Type","application/x-ndjson")], end_body=False)))
            post = await vm.next_frame()
            assert post.value.path == "/chat/stream"
            assert json.loads(post.value.body)["message"] == question
            assert json.loads(post.value.body)["session_id"] == sid
            ack = {"message_id":"u-"+sid,"session_id":sid,"is_thread":True}
            await vm.send_frame(ServiceFrame.response(post.stream_id, ApplicationResponse(
                status=200,body=json.dumps(ack).encode(),end_body=True)))
            def ev(name, **data):
                return {"type":"event","event":name,"payload":{"session_id":sid,**data}}
            events = [ev("message.user",message_id=ack["message_id"],text=question),
                      ev("delta.message_start",message_id="r-"+sid),
                      ev("delta.text_append",message_id="r-"+sid,parent_message_id="r-"+sid,text=answer),
                      ev("delta.message_done",message_id="r-"+sid,display_text=answer),
                      ev("task.status",status="completed"),ev("agent.status",activity_code="idle")]
            await vm.send_frame(ServiceFrame.body_chunk(subscribe.stream_id,
                BodyChunk(data=b"".join(json.dumps(e).encode()+b"\n" for e in events))))
        assert await task == 0
        assert service.starts == 1 and service._stop.is_set()
        assert [r["reply"] for r in results] == ["First answer","Second answer"]
        assert [r["session_id"] for r in results] == [SESSION,second]
        assert [r["warm"] for r in results] == [False,True]
    finally:
        service.stop()
        if not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)


def run():
    async def cases():
        for mode in ("success", "fresh_chat", "timeout", "unacknowledged"):
            await asyncio.wait_for(check(mode), timeout=12)
            print("PASS:", mode, "— Noise handshake, empty capabilities, command denied, one text submission")
        await asyncio.wait_for(check_warm_connection(), timeout=15)
        print("PASS: warm — two correlated answers, one encrypted connection, no commands")
    asyncio.run(cases())
    return 0
