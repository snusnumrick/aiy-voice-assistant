"""Opt-in GPT-Live listening trial; no ambient transcripts or tools are persisted."""
import asyncio
import audioop
import base64
import hashlib
import json
import logging
import os

import aiohttp

logger = logging.getLogger(__name__)
ENDPOINT = "wss://api.openai.com/v1/live/sessions"
ADDRESS_RULES = (
    "You are Кубик, a friendly family voice assistant. Speak the user's language, "
    "normally Russian. Respond only when directly addressed as Кубик or when the "
    "speaker clearly continues a conversation with you. People may talk to each other, "
    "ask each other questions, mention you in the third person, or play background audio. "
    "Stay completely silent in those cases: no speech, acknowledgments, or backchannels. "
    "If the addressee is unclear, wait. Do not initiate conversation. Give concise replies "
    "to direct questions. Do not claim to use tools, save memory, or perform actions: "
    "this is an isolated conversational trial."
)


def build_session(config, context=""):
    eagerness = config.get("openai_live_speech_eagerness", "low")
    if eagerness not in ("low", "medium", "high"):
        raise ValueError("openai_live_speech_eagerness must be low, medium, or high")
    return {
        "type": "session.start",
        "session": {
            "model": config.get("openai_live_model", "gpt-live-1.2"),
            "instructions": (context + "\n\n" if context else "") + ADDRESS_RULES,
            "audio": {"format": {"type": "audio/pcm", "rate": 24000},
                      "output": {"voice": config.get("openai_live_voice", "marin")}},
            "speech_eagerness": eagerness,
            "store": False,
        },
    }


class OpenAILiveSession:
    """Stream existing 16 kHz capture to Live's 24 kHz PCM; play only audible output."""

    def __init__(self, config, audio, on_ready, context=""):
        self.config = config
        self.audio = audio
        self.on_ready = on_ready
        self.context = context
        self.output_sounding = False
        self.closing = False
        self.silent_samples = 0
        self.closed = asyncio.Event()

    async def _send_audio(self, ws):
        state = None
        while True:
            data = await self.audio.read()
            pcm, state = audioop.ratecv(data, 2, 1, 16000, 24000, state)
            await ws.send_json({"type": "session.input_audio.append",
                                "audio": base64.b64encode(pcm).decode("ascii")})

    async def _play(self, data):
        # GPT-Live sends continuous PCM even when silent. Opening aplay for its
        # zero buffers leaves the mic permanently muted in half-duplex mode.
        if audioop.max(data, 2) == 0:
            if self.output_sounding:
                self.silent_samples += len(data) // 2
                if self.silent_samples >= 12000:
                    await self.audio.end_turn()
                    self.output_sounding = False
                else:
                    await self.audio.play(data)
            return
        self.silent_samples = 0
        self.output_sounding = True
        await self.audio.play(data)

    async def _receive(self, ws):
        async for message in ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            event = json.loads(message.data)
            kind = event.get("type")
            if kind == "session.output_audio.delta" and not self.closing:
                await self._play(base64.b64decode(event["delta"], validate=True))
            elif kind == "session.delegation.created":
                # No backend actions in the speech-only experiment. Avoid
                # misleading claims or invoking the ordinary memory/tool engine.
                await ws.send_json({"type": "session.thinking.append",
                                    "delegation_id": event["delegation"]["id"],
                                    "content": "No backend tools are available in this trial."})
            elif kind == "session.closed":
                self.closed.set()
                return
            elif kind == "error":
                raise RuntimeError("OpenAI Live session error")
            # In particular, never persist input transcript deltas from the room.

    async def run(self, stop):
        key = os.getenv("OPENAI_LIVE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            logger.warning("GPT-Live needs OPENAI_LIVE_API_KEY or OPENAI_API_KEY")
            return
        max_seconds = min(1800, max(15, float(self.config.get("openai_live_max_seconds", 300))))
        headers = {"Authorization": "Bearer " + key,
                   "OpenAI-Safety-Identifier": hashlib.sha256(b"cubie-voice-device").hexdigest()}
        tasks = []
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=12)) as client:
                async with client.ws_connect(ENDPOINT, headers=headers, heartbeat=20) as ws:
                    await ws.send_json(build_session(self.config, self.context))
                    setup = asyncio.create_task(ws.receive_json())
                    cancelled = asyncio.create_task(stop.wait())
                    try:
                        done, _ = await asyncio.wait((setup, cancelled), timeout=15,
                                                     return_when=asyncio.FIRST_COMPLETED)
                        if cancelled in done and setup not in done:
                            return
                        if setup not in done:
                            raise RuntimeError("OpenAI Live setup timed out")
                        reply = setup.result()
                    finally:
                        for task in (setup, cancelled):
                            task.cancel()
                        await asyncio.gather(setup, cancelled, return_exceptions=True)
                    if reply.get("type") != "session.started":
                        raise RuntimeError("OpenAI Live setup rejected")
                    if stop.is_set():
                        await ws.send_json({"type": "session.close"})
                        return
                    await self.audio.start()
                    self.on_ready()
                    sending = asyncio.create_task(self._send_audio(ws))
                    receiving = asyncio.create_task(self._receive(ws))
                    stopped = asyncio.create_task(stop.wait())
                    timer = asyncio.create_task(asyncio.sleep(max_seconds))
                    tasks = [sending, receiving, stopped, timer]
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for task in (sending, receiving):
                        if task in done:
                            task.result()
                    sending.cancel()
                    await asyncio.gather(sending, return_exceptions=True)
                    # Stop audio immediately when the button is pressed or the
                    # time limit expires; close the server session for billing.
                    self.closing = True
                    await self.audio.interrupt()
                    if not receiving.done():
                        await ws.send_json({"type": "session.close"})
                        try:
                            await asyncio.wait_for(self.closed.wait(), 5)
                        except asyncio.TimeoutError:
                            logger.warning("GPT-Live final close event not received")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.audio.close()
