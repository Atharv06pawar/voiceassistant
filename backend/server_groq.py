"""
Real-Time Voice AI Backend
Groq (Whisper STT + Llama LLM) + edge-tts (Microsoft voices) — 100% free
"""

import asyncio
import io
import json
import logging
import os
import struct
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import websockets
from dotenv import load_dotenv
from groq import Groq
import edge_tts

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
log = logging.getLogger("voice-gateway")

# ── Config ────────────────────────────────────
SAMPLE_RATE       = 16000
SILENCE_MS        = 700
SILENCE_THRESHOLD = 200
MAX_UTTERANCE_S   = 30
TTS_CHUNK_BYTES   = 4096
TTS_VOICE         = "en-US-AriaNeural"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
groq_client  = Groq(api_key=GROQ_API_KEY)

log.info("edge-tts ready — voice: %s", TTS_VOICE)


# ── Session ───────────────────────────────────
@dataclass
class Session:
    id: str
    ws: object
    audio_buf:       bytearray = field(default_factory=bytearray)
    rms_window:      deque     = field(default_factory=lambda: deque(maxlen=10))
    last_voice_ts:   float     = field(default_factory=time.monotonic)
    utterance_start: float     = field(default_factory=time.monotonic)
    is_speaking:     bool      = False
    ai_responding:   bool      = False
    interrupted:     bool      = False
    pipeline_task:   Optional[asyncio.Task] = None
    history:         list      = field(default_factory=list)


# ── VAD ───────────────────────────────────────
def compute_rms(pcm_bytes: bytes) -> float:
    if len(pcm_bytes) < 2:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples ** 2)))

def is_voice(rms: float) -> bool:
    return rms > SILENCE_THRESHOLD


# ── WAV wrapper ───────────────────────────────
def wrap_pcm_as_wav(pcm_bytes: bytes) -> io.BytesIO:
    num_ch, sr, bps = 1, SAMPLE_RATE, 16
    buf = io.BytesIO()
    data_size = len(pcm_bytes)
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, num_ch, sr,
                          sr * num_ch * bps // 8, num_ch * bps // 8, bps))
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(pcm_bytes)
    buf.seek(0)
    buf.name = "audio.wav"
    return buf


# ── STT — Groq Whisper ────────────────────────
async def transcribe(audio_bytes: bytes) -> str:
    if not GROQ_API_KEY:
        return "[No GROQ_API_KEY set in .env]"
    wav = wrap_pcm_as_wav(audio_bytes)
    t0 = time.monotonic()
    resp = await asyncio.to_thread(
        groq_client.audio.transcriptions.create,
        file=("audio.wav", wav, "audio/wav"),
        model="whisper-large-v3-turbo",
        language="en",
        response_format="text",
    )
    log.info("STT %.0f ms: %s", (time.monotonic()-t0)*1000, str(resp)[:60])
    return str(resp).strip()


# ── LLM — Groq Llama ──────────────────────────
async def llm_stream(transcript: str, history: list) -> asyncio.Queue:
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    system = (
        "You are a helpful, concise voice assistant. "
        "Respond in short natural sentences suitable for speech. "
        "No bullet points, no markdown, no lists. "
        "Keep answers to 2-3 sentences unless asked for more."
    )
    messages = [{"role": "system", "content": system}]
    messages += history[-10:]
    messages.append({"role": "user", "content": transcript})

    async def _run():
        t0 = time.monotonic()
        first = True
        try:
            stream = await asyncio.to_thread(
                groq_client.chat.completions.create,
                model="llama-3.1-8b-instant",
                messages=messages,
                stream=True,
                temperature=0.7,
                max_tokens=256,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    if first:
                        log.info("LLM first token: %.0f ms", (time.monotonic()-t0)*1000)
                        first = False
                    await queue.put(delta)
        except Exception as e:
            log.error("LLM error: %s", e)
            await queue.put("Sorry, I encountered an error.")
        finally:
            await queue.put(None)

    asyncio.create_task(_run())
    return queue


# ── TTS — edge-tts (free Microsoft voices) ───
async def tts_to_mp3(text: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice=TTS_VOICE)
    audio = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    return audio


# ── Pipeline ──────────────────────────────────
async def run_pipeline(session: Session, audio_bytes: bytes):
    session.ai_responding = True
    session.interrupted   = False
    t_start = time.monotonic()

    try:
        # Stage 1: STT
        transcript = await transcribe(audio_bytes)
        transcript = (transcript or "").strip()
        if session.interrupted:
            return
        if not transcript:
            log.warning("Empty transcript, skipping")
            return
        if len(transcript) < 2 and transcript.lower() not in {"hi", "ok", "go", "no"}:
            log.warning("Too short/noise transcript: %r", transcript)
            return
        log.info("Valid transcript: %s", transcript)
        await send_json(session.ws, {"type": "transcript", "text": transcript})

        # Stage 2: LLM token stream
        token_queue   = await llm_stream(transcript, session.history)
        full_response = []
        sentence_buf  = ""
        endings       = {'.', '!', '?', '…'}

        async def flush(text: str):
            text = text.strip()
            if not text or session.interrupted:
                return
            log.info("TTS flush: %r", text[:60])
            await send_json(session.ws, {"type": "tts_start"})
            try:
                t0 = time.monotonic()
                audio = await tts_to_mp3(text)
                log.info("TTS ready: %.0f ms, %d bytes", (time.monotonic()-t0)*1000, len(audio))
                if audio and not session.interrupted:
                    for i in range(0, len(audio), TTS_CHUNK_BYTES):
                        if session.interrupted:
                            break
                        await session.ws.send(audio[i:i+TTS_CHUNK_BYTES])
            except Exception as e:
                log.error("TTS flush error: %s", e)
            if not session.interrupted:
                await send_json(session.ws, {"type": "tts_end"})

        while True:
            token = await token_queue.get()
            if token is None:
                break
            if session.interrupted:
                continue
            full_response.append(token)
            sentence_buf += token
            if any(sentence_buf.rstrip().endswith(e) for e in endings):
                await flush(sentence_buf)
                sentence_buf = ""

        if sentence_buf and not session.interrupted:
            await flush(sentence_buf)

        if full_response:
            session.history.append({"role": "user",      "content": transcript})
            session.history.append({"role": "assistant",  "content": "".join(full_response)})

        log.info("Pipeline done: %.0f ms", (time.monotonic()-t_start)*1000)

    except asyncio.CancelledError:
        log.info("Pipeline cancelled (interruption)")
    except Exception as e:
        log.error("Pipeline error: %s", e)
        await send_json(session.ws, {"type": "error", "message": str(e)})
    finally:
        session.ai_responding = False
        if not session.interrupted:
            await send_json(session.ws, {"type": "pipeline_done"})


# ── WebSocket handler ─────────────────────────
async def handle(ws):
    sid     = str(uuid.uuid4())[:8]
    session = Session(id=sid, ws=ws)
    log.info("Client connected: %s", sid)

    await send_json(ws, {
        "type": "connected",
        "session_id": sid,
        "config": {
            "sample_rate":       SAMPLE_RATE,
            "silence_ms":        SILENCE_MS,
            "silence_threshold": SILENCE_THRESHOLD,
        }
    })

    try:
        async for msg in ws:
            if isinstance(msg, bytes):
                await handle_audio(session, msg)
            elif isinstance(msg, str):
                await handle_control(session, msg)
    except websockets.exceptions.ConnectionClosed:
        log.info("Client disconnected: %s", sid)
    except Exception as e:
        log.error("Session %s error: %s", sid, e)
    finally:
        if session.pipeline_task and not session.pipeline_task.done():
            session.pipeline_task.cancel()


async def handle_audio(session: Session, data: bytes):
    now    = time.monotonic()
    rms    = compute_rms(data)
    voiced = is_voice(rms)

    if session.ai_responding and voiced:
        log.info("Interruption detected — session %s", session.id)
        session.interrupted = True
        if session.pipeline_task and not session.pipeline_task.done():
            session.pipeline_task.cancel()
        await send_json(session.ws, {"type": "interrupted"})
        session.audio_buf.clear()
        session.ai_responding = False

    if voiced:
        if not session.is_speaking:
            session.is_speaking     = True
            session.utterance_start = now
            await send_json(session.ws, {"type": "vad_start"})
        session.last_voice_ts = now
        session.audio_buf.extend(data)
    elif session.is_speaking:
        session.audio_buf.extend(data)
        silence_ms  = (now - session.last_voice_ts) * 1000
        utterance_s = now - session.utterance_start
        if silence_ms >= SILENCE_MS or utterance_s >= MAX_UTTERANCE_S:
            session.is_speaking = False
            snap = bytes(session.audio_buf)
            session.audio_buf.clear()
            await send_json(session.ws, {"type": "vad_end"})
            if session.pipeline_task and not session.pipeline_task.done():
                session.pipeline_task.cancel()
            session.pipeline_task = asyncio.create_task(
                run_pipeline(session, snap)
            )


async def handle_control(session: Session, raw: str):
    try:
        msg = json.loads(raw)
    except Exception:
        return
    if msg.get("type") == "interrupt" and session.ai_responding:
        session.interrupted = True
        if session.pipeline_task and not session.pipeline_task.done():
            session.pipeline_task.cancel()
        await send_json(session.ws, {"type": "interrupted"})
    elif msg.get("type") == "ping":
        await send_json(session.ws, {"type": "pong"})


async def send_json(ws, obj: dict):
    try:
        await ws.send(json.dumps(obj))
    except Exception:
        pass


# ── Main ──────────────────────────────────────
async def main():
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8765"))
    log.info("Starting on ws://%s:%d", host, port)
    log.info("Groq key set: %s", bool(GROQ_API_KEY))

    async with websockets.serve(handle, host, port,
                                max_size=10*1024*1024,
                                ping_interval=20):
        log.info("Ready — waiting for connections.")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())