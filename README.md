# Archaiq — Қазақ Дауысты AI Роботы 🤖

> **Fully offline, voice-to-voice Kazakh cultural AI for robotics competitions.**
> Runs entirely on MacBook Pro M4 · 16 GB Unified Memory · No internet required.

---

## Architecture

```
🎤 Microphone
     ↓  (sounddevice 16kHz)
audio_capture.py
     ↓  (NumPy float32 array)
transcriber.py  ←  mlx-whisper (Metal ANE)  →  Kazakh transcript
     ↓
knowledge_base.py  ←  ChromaDB + sentence-transformers (MPS)  →  RAG context
     ↓
llm_engine.py  ←  Ollama qwen2.5:7b (Metal GPU)  →  streaming Kazakh sentences
     ↓  (sentence by sentence — pipelined with TTS)
speaker.py  ←  pyttsx3 / NSSpeechSynthesizer  →  🔊 Audio output
```

### Memory Budget (12 GB usable)

| Component | Model | VRAM |
|-----------|-------|------|
| Whisper large-v3-turbo | mlx-whisper (ANE) | ~800 MB |
| Qwen 2.5 7B Q4_K_M | Ollama Metal | ~4.5 GB |
| Sentence Transformer | MPS | ~420 MB |
| ChromaDB index | RAM | ~50 MB |
| **Total** | | **~6 GB** |

---

## Quick Start

### 0. Prerequisites

```bash
# Ollama must be running with qwen2.5:7b
ollama run qwen2.5:7b
```

### 1. Create Python Environment

```bash
cd archaiq
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add Cultural Documents

Drop `.txt` or `.pdf` files into the `./data/` directory.
Two seed files are included:
- `data/qazaqstan_tarihy.txt` — Kazakh history overview
- `data/makal_matel.txt` — Proverbs and traditions

### 3. Run the Robot

```bash
python main.py
```

### First Launch Behaviour
1. Ollama health check.
2. RAG indexing (ChromaDB creates `./chroma_db/` on first run, ~30s).
3. Whisper model loads into ANE/GPU (~3s after first download).
4. Push-to-talk loop starts.

---

## Module Reference

| File | Purpose |
|------|---------|
| `main.py` | Async orchestrator, latency reporter |
| `audio_capture.py` | Push-to-talk mic via sounddevice |
| `transcriber.py` | mlx-whisper Kazakh ASR |
| `knowledge_base.py` | ChromaDB RAG with sentence-transformers |
| `llm_engine.py` | Ollama streaming client + Kazakh system prompt |
| `speaker.py` | Hot-swappable TTS (pyttsx3 MVP, Kokoro stub) |

---

## Testing Individual Modules

```bash
# Test knowledge base
python knowledge_base.py --data ./data --query "Қазақстанның тарихы туралы"

# Test LLM (Ollama must be running)
python llm_engine.py --query "Домбыра туралы айт"

# Test TTS
python speaker.py

# Test ASR with a .wav file
python transcriber.py path/to/audio.wav

# Test microphone capture
python audio_capture.py
```

---

## Upgrading TTS

To swap from pyttsx3 to Kokoro neural TTS:
1. `pip install kokoro-onnx`
2. In `main.py`: change `Pyttsx3Speaker()` → `KokoroSpeaker()`
3. Done — no other changes required.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ollama: command not found` | Add `/usr/local/bin` to PATH |
| Whisper outputs Russian | Confirm `language="kk"` in transcriber.py |
| High memory usage | Reduce `MAX_TOKENS` in llm_engine.py |
| Slow first response | Run `python main.py` once before the demo to warm caches |
| No Kazakh voice in TTS | Install Aizhan voice in macOS System Preferences → Spoken Content |
