# Real-Time Voice AI System

A complete, low-latency voice conversation system built from scratch using WebSockets, browser audio APIs, and a streaming AI pipeline. No managed voice platforms (LiveKit, Pipecat, Retell, etc.) are used.

---

## Architecture

```
Browser (Frontend)                    Backend (Python)
─────────────────                    ────────────────
Microphone
  │
  ▼
MediaDevices.getUserMedia()
  │  AudioContext (16kHz)
  ▼
ScriptProcessor → PCM16 binary
  │  (100ms chunks over WebSocket)
  └──────────────────────────────→  WebSocket Gateway
                                          │
                                    Session Manager
                                          │
                                    ┌─────▼──────┐
                                    │    VAD     │  Energy-based
                                    │ (RMS/Energy│  Voice Activity
                                    │  Detection)│  Detection
                                    └─────┬──────┘
                                          │ utterance complete
                                    ┌─────▼──────┐
                                    │    STT     │  OpenAI Whisper-1
                                    │  (Whisper) │  (whole utterance)
                                    └─────┬──────┘
                                          │ transcript
                          ┌───────────────┼──────────────┐
                          │               │              │
                    ┌─────▼──────┐  ┌─────▼──────┐      │
                    │    RAG     │  │    LLM     │      │
                    │ (optional) │→ │ GPT-4o-mini│      │
                    │ Embeddings │  │ streaming  │      │
                    └────────────┘  └─────┬──────┘      │
                                          │ token stream │
                                    ┌─────▼──────┐      │
                                    │    TTS     │  Sentence-
                                    │  (tts-1)   │  buffered
                                    │  streaming │  streaming
                                    └─────┬──────┘
                                          │ PCM binary chunks
  ┌───────────────────────────────────────┘
  │
  ▼
WebSocket binary frames
  │
AudioContext (24kHz)
  │ Float32 conversion + scheduling
  ▼
speakers / headphones
```

---

## Design Decisions

### 1. Transport: Raw WebSocket (not WebRTC)
WebRTC is designed for peer-to-peer media with complex signaling. For a server-side AI pipeline, a simple WebSocket offers lower implementation complexity, easier debugging, and sufficient throughput for 16kHz mono audio (~32 KB/s). WebRTC would add value only if browser-to-browser communication or DTLS/SRTP were required.

### 2. Audio Format: PCM16 LE (no codec)
The browser sends raw 16-bit little-endian PCM at 16kHz mono. Advantages:
- Zero encoding/decoding latency
- Whisper accepts PCM directly (after WAV header wrap)
- Simple numpy processing for VAD

Trade-off: Higher bandwidth vs. Opus (which would reduce to ~6 KB/s). At 16kHz mono PCM16, bandwidth is ~32 KB/s — trivially fine for local or LAN use. For WAN deployment, adding Opus via an AudioWorklet encoder is the recommended upgrade.

### 3. VAD: Energy (RMS) threshold
We use a simple RMS amplitude threshold rather than a neural VAD model (like Silero or WebRTC VAD). This gives:
- Zero latency
- Zero dependencies
- Works well for clean microphone input with echo cancellation enabled

For noisy environments, Silero VAD (via ONNX in Python or JS) would improve accuracy at the cost of ~5ms per chunk.

### 4. STT: Full-utterance Whisper
We buffer the full utterance (until silence) then send to Whisper-1 in one call. This is simpler than streaming STT (e.g. Deepgram) but adds `SILENCE_MS` of latency before the pipeline starts. The trade-off is accuracy vs. latency — Whisper is significantly more accurate than streaming alternatives.

**Upgrade path**: Replace with a streaming STT (Deepgram, AssemblyAI, or a local `whisper.cpp` server with streaming) to get the first transcript token before silence detection completes.

### 5. LLM: Token streaming with sentence buffering
The LLM streams tokens; we buffer them until a sentence boundary (`.`, `!`, `?`) then fire TTS for that sentence. This creates a pipeline where:
- First sentence TTS starts ~300ms after first LLM token
- Audio for sentence 1 plays while sentence 2 is being generated

This sentence-level streaming is the key to low perceived latency.

### 6. TTS: tts-1 (not tts-1-hd)
`tts-1` is OpenAI's lowest-latency TTS model. `tts-1-hd` has higher quality but adds ~200–400ms. For voice conversation, `tts-1` is the right trade-off.

TTS output is raw PCM16 at 24kHz (`response_format="pcm"`), streamed in 4KB chunks directly to the client as WebSocket binary frames.

### 7. Interruption handling
When the user speaks while the AI is responding:
1. Frontend detects voice energy on the mic
2. Sends the new audio (or sends `{"type":"interrupt"}` control message)
3. Backend sets `session.interrupted = True` and cancels the pipeline asyncio Task
4. Frontend stops the audio playback queue immediately
5. A new pipeline starts for the user's new utterance

This gives sub-100ms interruption response (limited by the 100ms audio chunk size).

### 8. Conversation history
We maintain the last 5 turns (10 messages) in the session and pass them to the LLM each request. This enables multi-turn context without a database. For persistence across sessions, serialize `session.history` to Redis or a DB.

### 9. RAG
The RAG module uses OpenAI's `text-embedding-3-small` to embed document chunks at startup, then cosine-similarity retrieval per query. Top-3 chunks are injected into the LLM system prompt. Keyword fallback is used if embeddings are unavailable.

---

## Latency Breakdown (typical, local dev)

| Stage | Latency |
|-------|---------|
| VAD silence detection | 700ms (configurable) |
| STT (Whisper-1) | 400–800ms |
| RAG retrieval | 50–150ms |
| LLM first token | 200–500ms |
| TTS first byte | 100–300ms |
| **Total to first audio** | **~1.5–2.5s** |

The largest bottleneck is VAD (waiting for silence). Reducing `SILENCE_MS` to 400ms cuts ~300ms at the cost of more false utterance boundaries.

---

## Known Trade-offs

| Decision | Benefit | Cost |
|----------|---------|------|
| Full-utterance VAD | Simplicity | +700ms latency |
| Whisper (vs Deepgram) | Better accuracy | +100–300ms |
| ScriptProcessor (vs AudioWorklet) | Browser compat | Deprecated API |
| PCM16 (vs Opus) | No codec latency | 5× more bandwidth |
| In-memory KB (vs vector DB) | Zero deps | Not scalable |
| Session state in-memory | Simplicity | Lost on restart |

---

## Running Locally

### Prerequisites
- Python 3.11+
- Node.js not required (pure HTML frontend)
- OpenAI API key

### 1. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

python server.py
```

The WebSocket server starts on `ws://localhost:8765`.

### 2. Frontend

Serve the frontend with any static file server:

```bash
cd frontend

# Python (built-in)
python -m http.server 3000

# Node.js (if you have npx)
npx serve .
```

Then open `http://localhost:3000` in your browser.

### 3. Usage

1. Enter WebSocket URL (`ws://localhost:8765`) and click **Connect**
2. Hold **[Space]** or the **Hold to Talk** button to speak
3. Release to end your utterance and trigger the pipeline
4. Click **⚡ Interrupt** or start speaking to interrupt the AI

---

## RAG Knowledge Base

Add documents to `rag/knowledge_base.json`:

```json
[
  {
    "title": "Document Title",
    "text": "Document content goes here.\n\nSeparate paragraphs with blank lines for better chunking."
  }
]
```

The system embeds all chunks at startup. No changes to the server code required.

---

## Production Upgrade Path

1. **Replace ScriptProcessor with AudioWorklet** — AudioWorklet runs off the main thread for more reliable 100ms chunks
2. **Add Opus encoding** — Reduces bandwidth 5× for WAN deployments
3. **Streaming STT** — Deepgram or AssemblyAI for partial transcripts, removing VAD-silence latency
4. **Vector database** — Qdrant/Chroma for RAG at scale
5. **Redis session store** — Persist conversation history across server restarts
6. **TLS/WSS** — Required for microphone access on non-localhost origins
7. **Local Whisper** — `whisper.cpp` server for lower STT latency and no API cost
