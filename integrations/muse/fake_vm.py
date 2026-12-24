# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
import asyncio
import json
from musegadget.link_client import MessageDecoder, encode_message
from musegadget.noise import ApplicationResponse, BodyChunk, NoiseFrameDecoder, NoiseXXResponder, ServiceFrame, encode_noise_frames
from musegadget.noise.envelope import ServiceType, decode_service_frame, decode_service_request
from musegadget.noise.transport import encode_response_envelope

class Pipe:
    """One end of an in-memory WebSocket."""

    def __init__(self, inbox: asyncio.Queue, outbox: asyncio.Queue) -> None:
        self._inbox, self._outbox = inbox, outbox

    async def send(self, data) -> None:
        await self._outbox.put(data)

    async def recv(self):
        data = await self._inbox.get()
        if data is None:
            raise ConnectionError("closed")
        return data

    async def close(self) -> None:
        await self._outbox.put(None)


class FakeVm:
    """Just enough of the Muse VM: Noise responder plus the control stream.

    It answers the session's GET /api/gadget/me with ``muse_name`` on its own,
    as the VM does, so tests that don't look for it never see it.
    """

    def __init__(self, ws: Pipe) -> None:
        self.ws = ws
        self.decoder = NoiseFrameDecoder()
        self.messages = MessageDecoder()
        self.stream_id = 0
        self.muse_name = "Muse"

    async def handshake(self) -> None:
        responder = NoiseXXResponder()
        responder.initialize()
        await self.ws.send(responder.read_message1_and_write_message2(await self.ws.recv()))
        responder.read_message3(await self.ws.recv())
        self.send_cipher, self.recv_cipher = responder.split()

    async def next_request(self) -> tuple[ServiceType, ServiceFrame]:
        """The next frame the device sent, with the service it addressed."""
        while True:
            plain = self.recv_cipher.decrypt_with_ad(b"", await self.ws.recv())
            assembled = self.decoder.decode(plain)
            if assembled is not None:
                request = decode_service_request(assembled)
                return request.service, decode_service_frame(request.payload)

    async def next_frame(self) -> ServiceFrame:
        while True:
            _, frame = await self.next_request()
            if frame.kind == "request" and frame.value.path == "/api/gadget/me":
                await self.answer_me(frame)
                continue
            return frame

    async def answer_me(self, request: ServiceFrame, status: int = 200) -> None:
        body = json.dumps({"ok": True, "result": {
            "api_version": 1, "device_node_id": "gadget-abcdef", "muse_name": self.muse_name,
        }}).encode() if status == 200 else b'{"ok":false}'
        await self.send_frame(ServiceFrame.response(
            request.stream_id, ApplicationResponse(status=status, body=body, end_body=True),
        ))

    async def next_message(self) -> dict:
        while True:
            frame = await self.next_frame()
            assert frame.kind == "body_chunk"
            messages = self.messages.feed(frame.value.data)
            if messages:
                return messages[0]

    async def send_frame(self, frame: ServiceFrame) -> None:
        for chunk in encode_noise_frames(encode_response_envelope(frame)):
            await self.ws.send(self.send_cipher.encrypt_with_ad(b"", chunk))

    async def accept_control_stream(self, status: int = 200) -> ServiceFrame:
        request = await self.next_frame()
        self.stream_id = request.stream_id
        await self.send_frame(ServiceFrame.response(
            self.stream_id, ApplicationResponse(status=status, end_body=status >= 400),
        ))
        return request

    async def send_message(self, message: dict) -> None:
        await self.send_frame(ServiceFrame.body_chunk(
            self.stream_id, BodyChunk(data=encode_message(message)),
        ))
