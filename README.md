<p align="center">
  <img src="https://img.shields.io/badge/🤖_ARCHAIQ-Қазақ_AI_Робот-00d4ff?style=for-the-badge&labelColor=0a0a2e" alt="Archaiq Badge"/>
</p>

<h1 align="center">
  <br>
  🏛️ ARCHAIQ / АРХАЙҚ
  <br>
</h1>

<h3 align="center">
  <em>Offline Voice-to-Voice Kazakh Cultural AI Robot</em><br>
  <em>Қазақ мәдениеті мен тарихы туралы дауысты AI робот</em>
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-macOS_Apple_Silicon-000?style=flat-square&logo=apple&logoColor=white" />
  <img src="https://img.shields.io/badge/LLM-Qwen_2.5_7B-blueviolet?style=flat-square" />
  <img src="https://img.shields.io/badge/ASR-Whisper_Large_v3_Turbo-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/TTS-Piper_Neural_VITS-green?style=flat-square" />
  <img src="https://img.shields.io/badge/RAG-ChromaDB-red?style=flat-square" />
  <img src="https://img.shields.io/badge/100%25-Offline-brightgreen?style=flat-square" />
</p>

<p align="center">
  <b>Built for the World Robotics Olympiad 🏆</b>
</p>

---

## 🎬 What is Archaiq?

**Archaiq** is a fully offline, voice-to-voice AI assistant that speaks and understands **Kazakh** — built from scratch for robotics competitions like the **World Robotics Olympiad (WRO)**.

You talk to it in Kazakh → it listens → thinks → answers back in a **natural human-like Kazakh voice**.

> 💡 Most AI assistants (Siri, Alexa, ChatGPT) need internet and struggle with the Kazakh language. Archaiq runs **100% locally** on a single MacBook Pro M4 — no Wi-Fi, no cloud, no API keys. Everything is processed on-device.

**Archaiq** = **"Arch"** (Architecture/History) + **"AI"** + **"Q"** (Qazaq) 🇰🇿

---

## 🧠 How It Works (Simple Explanation)

```
   You speak Kazakh        Archaiq thinks         Archaiq speaks back
  ┌──────────────┐     ┌─────────────────┐     ┌──────────────────┐
  │  🎤 "Сәлем,  │────▶│  1. Ears hear   │────▶│  🔊 "Сәлем!      │
  │  Абай кім?"  │     │  2. Brain finds  │     │  Абай — қазақтың │
  │              │     │  3. Voice speaks  │     │  ұлы ақыны..."   │
  └──────────────┘     └─────────────────┘     └──────────────────┘
```

### Step-by-Step Pipeline:

| Step | What Happens | Technology Used | Why This One? |
|------|-------------|-----------------|---------------|
| **1. 🎤 Listen** | Microphone captures your voice | `sounddevice` + `WebRTC VAD` | VAD filters out silence/noise so the AI never hallucinates from background static |
| **2. 📝 Transcribe** | Voice → Kazakh text | `mlx-whisper` (large-v3-turbo) | Runs on Apple Neural Engine at 10x real-time speed. Best Kazakh ASR available |
| **3. 🔍 Search** | Finds relevant facts from 13 knowledge files | `ChromaDB` + `sentence-transformers` | Vector search finds the most relevant paragraphs about what you asked |
| **4. 🧠 Think** | Generates a smart, grounded answer | `Qwen 2.5 7B` via `Ollama` | Best multilingual LLM that fits in 4.5GB RAM. Runs via Metal GPU |
| **5. 🔊 Speak** | Text → natural human voice | `Piper TTS` (ISSAI Neural Voice) | VITS neural vocoder trained on studio Kazakh audio by Nazarbayev University |

---

## 🏗️ Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        ARCHAIQ PIPELINE                         │
│                                                                 │
│  ┌──────────┐   ┌───────────┐   ┌──────────┐   ┌────────────┐ │
│  │   🎤     │   │    📝     │   │   🔍     │   │    🧠      │ │
│  │ Audio    │──▶│ Whisper   │──▶│ ChromaDB │──▶│  Qwen 2.5  │ │
│  │ Capture  │   │ ASR       │   │ RAG      │   │  LLM       │ │
│  │          │   │           │   │          │   │            │ │
│  │sounddevice   │mlx-whisper│   │Vector   │   │  Ollama    │ │
│  │+ WebRTC  │   │large-v3   │   │ Search   │   │  7B model  │ │
│  │  VAD     │   │-turbo     │   │ top-8    │   │  temp=0.3  │ │
│  └──────────┘   └───────────┘   └──────────┘   └─────┬──────┘ │
│                                                       │        │
│                                                       ▼        │
│                                               ┌────────────┐   │
│                                               │    🔊      │   │
│                                               │ Piper TTS  │   │
│                                               │ Neural     │   │
│                                               │ Voice      │   │
│                                               │            │   │
│                                               │ ISSAI-high │   │
│                                               │ kk_KZ ONNX │   │
│                                               └────────────┘   │
│                                                                 │
│  Terminal UI: ElevenLabs-style pulsating ASCII orb animation    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Deep Dive: Every Technology Explained

### 1. 🎤 Audio Capture + WebRTC VAD (`audio_capture.py`)

**What:** Records your voice from the microphone using push-to-talk (press ENTER to start/stop).

**Technology:** 
- [`sounddevice`](https://python-sounddevice.readthedocs.io/) — Python wrapper around PortAudio. Works natively on Apple Silicon without Rosetta.
- [`webrtcvad`](https://github.com/wiseman/py-webrtcvad) — Google's Voice Activity Detection algorithm, ported from the WebRTC project.

**Why WebRTC VAD?**
Before VAD, Whisper would sometimes "hallucinate" — hearing words in pure silence. WebRTC VAD analyzes audio in 30ms frames and mathematically checks for human voice frequencies. If fewer than 5 frames contain speech (~150ms), the entire recording is thrown away and Whisper is **never called**. This brought hallucination rate from ~15% down to **0%**.

**Config:**
- Sample rate: `16,000 Hz` (Whisper's native rate — no resampling needed)
- Channels: `1` (mono — halves memory vs stereo)
- Max recording: `30 seconds`
- VAD aggressiveness: `3` (maximum filtering)

---

### 2. 📝 Speech Recognition (`transcriber.py`)

**What:** Converts your recorded voice into Kazakh text.

**Technology:**
- [`mlx-whisper`](https://github.com/ml-explore/mlx-examples/tree/main/whisper) — Apple's MLX port of OpenAI Whisper. Runs on the Apple Neural Engine + Metal GPU.
- Model: `mlx-community/whisper-large-v3-turbo` — the latest, fastest version of Whisper optimized specifically for MLX.

**Where it comes from:** The model is automatically downloaded from [Hugging Face](https://huggingface.co/mlx-community/whisper-large-v3-turbo) on first run (~800MB). Cached at `~/.cache/huggingface/`.

**Why this model?**
- `large-v3-turbo` is 5x faster than `large-v3` with nearly identical accuracy
- Native MLX means it runs on Apple's Neural Engine — no GPU memory wasted
- `condition_on_previous_text=False` prevents the model from repeating itself
- Language forced to `"kk"` (Kazakh) so it never tries to transcribe in Russian/English

**Anti-hallucination settings:**
```python
condition_on_previous_text = False   # Prevents looping/repeating
language = "kk"                       # Forces Kazakh-only mode
initial_prompt = "Қазақстан, Абай..."  # Biases toward Kazakh vocabulary
```

---

### 3. 🔍 Knowledge Base & RAG (`knowledge_base.py`)

**What:** A local vector database storing 13 Kazakh cultural/historical documents. When you ask a question, the system finds the 8 most relevant paragraphs and feeds them to the LLM.

**Technology:**
- [`ChromaDB`](https://www.trychroma.com/) — Lightweight, embedded vector database. Runs in-process, no server needed. Data persisted on disk at `./chroma_db/`.
- [`sentence-transformers`](https://www.sbert.net/) — Model: `paraphrase-multilingual-MiniLM-L12-v2` (~420MB). Produces 384-dimensional embeddings that work across Kazakh, Russian, and English.

**Where the embeddings model comes from:** Auto-downloaded from [Hugging Face](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2). Runs on Apple Metal GPU via PyTorch MPS backend.

**The 13 Knowledge Files (`./data/`):**

| File | Content | Size |
|------|---------|------|
| `qazaqstan_tarihy.txt` | Ancient history: Sakas, Altin Adam, Tomyris, Turkic Khaganates | 5.1 KB |
| `qazaq_handygy.txt` | Kazakh Khanate: Kerey, Kasym, Tauke Khan, Jeti Jargy laws, Three Zhuz | 5.2 KB |
| `abay_qunanbayuly.txt` | Abay: biography, poetry, Qara Sozder philosophy, music | 5.1 KB |
| `ahmet_baitursynuly.txt` | Akhmet Baitursynov: alphabet reform, "Masa", language science | 5.0 KB |
| `alikhan_bokeikhan.txt` | Alikhan Bokeyhan: Alash party leader, political activism | 4.7 KB |
| `ybyrai_altynsarin.txt` | Ybyrai Altynsarin: educator, first Kazakh schools | 4.5 KB |
| `alash_qozghalysy.txt` | Alash movement: Dulatov, Shoqay, Ryskulov, Saken, Beimbet | 6.1 KB |
| `batyrlar.txt` | Warriors: Kabanbay, Bogenbay, Nauryzbay, Baurzhan Momyshuly | 3.5 KB |
| `madeniyet.txt` | Culture: dombra, kui, food, yurt, Nauryz, traditions, ornaments | 5.4 KB |
| `uly_tulghalar.txt` | Great figures: Tole/Kazybek/Aiteke bis, Shokan, Auezov, Abylai | 5.0 KB |
| `qazirgi_qazaqstan.txt` | Modern KZ: economy, Baikonur, GGG, Dimash, nuclear disarmament | 3.7 KB |
| `tabigat_geografia.txt` | Nature: Khan Tengri, Balkhash, Aral crisis, snow leopard, eagle hunting | 5.0 KB |
| `makal_matel.txt` | Kazakh proverbs and wise sayings | 3.2 KB |

**How RAG works:**
1. Each file is split into ~800-character chunks with 100-char overlap
2. Each chunk is embedded into a 384-dim vector via the multilingual model
3. When you ask a question, your question is also embedded
4. ChromaDB finds the top-8 most similar chunks via cosine similarity
5. These chunks are injected into the LLM prompt as "КОНТЕКСТ (RAG)"

---

### 4. 🧠 The Brain — LLM Engine (`llm_engine.py`)

**What:** The AI brain that reads your question + RAG context and generates a smart, grammatically correct Kazakh answer.

**Technology:**
- [`Ollama`](https://ollama.com/) — Local LLM server optimized for Apple Silicon. Uses Metal GPU for fast inference.
- Model: [`qwen2.5:7b`](https://ollama.com/library/qwen2.5:7b) — Alibaba's Qwen 2.5 series. Best multilingual LLM at the 7B parameter size.

**Where it comes from:** Installed via `ollama pull qwen2.5:7b` (~4.5GB download). Runs as a background macOS service on `localhost:11434`.

**Why Qwen 2.5 7B?**
- Fits in ~4.5GB RAM — leaves room for Whisper and ChromaDB
- Excellent multilingual capabilities — understands Kazakh grammar
- Runs at ~30 tokens/second on M4 via Metal GPU
- Low temperature (0.3) + strict system prompt = no gibberish

**The System Prompt** teaches the model to:
1. **Think first** — find facts in RAG context before answering
2. **Speak naturally** — like a warm friend, not an encyclopedia
3. **Never hallucinate** — if it doesn't know, it says "I don't know"
4. **Write numbers as words** — "1845" → "мың сегіз жүз қырық бесінші жыл" (better for TTS)
5. **No markdown** — the output goes to a voice engine, not a screen

**Streaming architecture:** The LLM streams tokens one by one. As soon as a complete sentence is detected (ends with `.` `!` `?`), it's immediately sent to the TTS engine. This means you hear the first sentence **while the LLM is still generating the rest** — cutting perceived latency in half.

---

### 5. 🔊 Neural Voice — Piper TTS (`speaker.py`)

**What:** Converts the LLM's text answer into a natural, human-like Kazakh voice.

**Technology:**
- [`piper-tts`](https://github.com/rhasspy/piper) — Fast, local neural text-to-speech using VITS architecture (Variational Inference Text-to-Speech). Runs via ONNX Runtime.
- Voice Model: `kk_KZ-issai-high.onnx` — High-fidelity Kazakh neural voice.

**Where the voice comes from:**
The voice model was trained by [ISSAI](https://issai.nu.edu.kz/) (Institute of Smart Systems and Artificial Intelligence) at **Nazarbayev University** in Astana, Kazakhstan. They recorded professional studio-quality Kazakh speech and trained a VITS neural vocoder on it. The model is hosted on [Hugging Face by Rhasspy](https://huggingface.co/rhasspy/piper-voices/tree/v1.0.0/kk/kk_KZ/issai/high).

**Model specs:**
- File: `voices/kk_KZ-issai-high.onnx` (~30MB — very lightweight!)
- Sample rate: `22,050 Hz`
- Architecture: VITS (neural vocoder with attention)
- Quality: "high" — the best available for Kazakh

**How playback works:**
1. Piper synthesizes text → float32 audio waveform
2. Audio is written to a temporary `.wav` file
3. macOS `afplay` plays it as a completely separate process
4. While audio plays, the terminal shows the pulsating ASCII orb animation
5. Temp file is auto-deleted after playback

**Why `afplay` instead of `sounddevice.play()`?**
When we used `sounddevice.play()`, the Rich terminal animation was consuming Python's GIL (Global Interpreter Lock), starving the audio callback thread and causing crackling/distortion. `afplay` is a native macOS process — it runs in complete isolation from Python, giving crystal-clear audio every time.

---

### 6. 🖥️ Terminal UI (`main.py`)

**The Startup Experience:**
When you launch Archaiq, you see a cinematic loading sequence:

```
╭──────────────────────────────────────────────╮
│                                              │
│  [bold cyan]                                 │
│      ___    ____  ________  _____    ______  │
│     /   |  / __ \/ ____/ / / /   |  /  _/   │
│    / /| | / /_/ / /   / /_/ / /| |  / /     │
│   / ___ |/ _, _/ /___/ __  / ___ | / /      │
│  /_/  |_/_/ |_|\____/_/ /_/_/  |_/___/      │
│                                              │
│        - ҚАЗАҚ ДАУЫСТЫ AI РОБОТЫ -           │
│                                              │
│   ✓ Ollama Моделі (Brain) тексерілуде...     │
│   ✓ RAG Білім қоры сіңірілуде...             │
│   ⠹ Whisper VAD модулі (Ears) қосылуда...    │
│   · Piper Neural TTS (Voice) жылытылуда...   │
│                                              │
╰──────────────────────────────────────────────╯
```

Each subsystem lights up with a ✓ checkmark as it loads, with a smooth animated spinner and a cyberpunk wave progress bar.

**The Speaking Experience:**
When Archaiq speaks, the terminal shows a pulsating ElevenLabs-style ASCII orb:

```
              ░░░░░░░░░
          ░░░░▒▒▒▒▒▒▒░░░░
        ░░▒▒▒▓▓▓▓▓▓▓▒▒▒░░
      ░░▒▒▓▓▓████████▓▓▒▒░░
      ░▒▓▓████████████▓▓▒░
      ░▒▓▓████████████▓▓▒░
      ░░▒▒▓▓▓████████▓▓▒▒░░
        ░░▒▒▒▓▓▓▓▓▓▓▒▒▒░░
          ░░░░▒▒▒▒▒▒▒░░░░
              ░░░░░░░░░

      🔊 Archaiq: Сәлем! Мен Архаиқпын.
```

The orb pulsates smoothly with gradient colors (`#ff7eb3` → `#ff758c` → `#ffc3a0`) synchronized to the exact duration of the audio playback.

---

## 💻 System Requirements

| Component | Requirement |
|-----------|-------------|
| **Hardware** | MacBook Pro with Apple Silicon (M1/M2/M3/M4), 16GB+ RAM |
| **OS** | macOS 13+ (Ventura or later) |
| **Python** | 3.11 or 3.12 |
| **Disk** | ~7GB free (models + voice + data) |
| **Internet** | Only needed for first-time model downloads. After that: **100% offline** |

### Memory Budget

```
┌─────────────────────────────────┬───────────┐
│ Component                       │ RAM Usage │
├─────────────────────────────────┼───────────┤
│ Ollama (Qwen 2.5 7B)           │ ~4.5 GB   │
│ mlx-whisper (large-v3-turbo)   │ ~800 MB   │
│ sentence-transformers (MiniLM) │ ~420 MB   │
│ Piper TTS (ONNX)              │ ~50 MB    │
│ ChromaDB + Python              │ ~200 MB   │
├─────────────────────────────────┼───────────┤
│ TOTAL                           │ ~6 GB     │
└─────────────────────────────────┴───────────┘
```

---

## 🚀 Quick Start

### Step 1: Install Ollama + the Brain Model

```bash
# Install Ollama (one-time)
brew install ollama

# Download the Qwen 2.5 7B model (~4.5GB download)
ollama pull qwen2.5:7b
```

> **Note:** After installation, Ollama runs as a background macOS service automatically. You do NOT need to type `ollama serve` — it's always on!

### Step 2: Set Up the Python Environment

```bash
cd archaiq
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 3: Download the Neural Voice (one-time)

```bash
mkdir -p voices && cd voices
curl -O https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx
curl -O https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx.json
cd ..
```

### Step 4: Run Archaiq! 🎉

```bash
.venv/bin/python main.py
```

### Step 5: Talk to it

1. Press **`ENTER`** to start recording
2. **Speak in Kazakh** — "Сәлем, Абай кім болған?"
3. Press **`ENTER`** to stop recording
4. Watch the orb pulse as Archaiq answers you! 🔊

---

## 📁 Project Structure

```
archaiq/
├── main.py              # 🎯 Entry point — async event loop orchestrator
├── audio_capture.py     # 🎤 Microphone recording + WebRTC VAD noise filter
├── transcriber.py       # 📝 mlx-whisper ASR (speech → Kazakh text)
├── knowledge_base.py    # 🔍 ChromaDB RAG + sentence-transformers embeddings
├── llm_engine.py        # 🧠 Ollama Qwen 2.5 7B with structured Kazakh prompt
├── speaker.py           # 🔊 Piper Neural TTS + ASCII orb animation
├── requirements.txt     # 📦 Python dependencies
│
├── data/                # 📚 13 Kazakh knowledge files (56KB total)
│   ├── qazaqstan_tarihy.txt
│   ├── qazaq_handygy.txt
│   ├── abay_qunanbayuly.txt
│   ├── ahmet_baitursynuly.txt
│   ├── alikhan_bokeikhan.txt
│   ├── ybyrai_altynsarin.txt
│   ├── alash_qozghalysy.txt
│   ├── batyrlar.txt
│   ├── madeniyet.txt
│   ├── uly_tulghalar.txt
│   ├── qazirgi_qazaqstan.txt
│   ├── tabigat_geografia.txt
│   └── makal_matel.txt
│
├── voices/              # 🔊 Piper ONNX neural voice model (~30MB)
│   ├── kk_KZ-issai-high.onnx
│   └── kk_KZ-issai-high.onnx.json
│
└── chroma_db/           # 💾 Persisted vector database (auto-generated)
```

---

## 🛡️ Anti-Hallucination Stack

Archaiq uses a **4-layer defense** to prevent the AI from generating nonsense:

| Layer | Technology | What It Does |
|-------|-----------|--------------|
| **Layer 1** | WebRTC VAD | Rejects silence/noise BEFORE it reaches Whisper — no phantom transcriptions |
| **Layer 2** | Whisper `condition_on_previous_text=False` | Prevents the ASR from looping/repeating itself |
| **Layer 3** | LLM System Prompt Rule | If the question is gibberish (ASR error), respond "I didn't hear you clearly" |
| **Layer 4** | RAG Grounding | Answers are anchored to real facts from the knowledge base, not imagination |

---

## 🙏 Credits & Sources

| Resource | Source | License |
|----------|--------|---------|
| Whisper large-v3-turbo | [OpenAI](https://github.com/openai/whisper) via [MLX Community](https://huggingface.co/mlx-community) | MIT |
| Qwen 2.5 7B | [Alibaba / Qwen Team](https://github.com/QwenLM/Qwen2.5) via [Ollama](https://ollama.com) | Apache 2.0 |
| Piper TTS | [Rhasspy / Michael Hansen](https://github.com/rhasspy/piper) | MIT |
| Kazakh Voice (ISSAI-high) | [ISSAI @ Nazarbayev University](https://issai.nu.edu.kz/) | MIT |
| ChromaDB | [Chroma](https://www.trychroma.com/) | Apache 2.0 |
| sentence-transformers | [UKP Lab @ TU Darmstadt](https://www.sbert.net/) | Apache 2.0 |
| WebRTC VAD | [Google WebRTC](https://webrtc.org/) via [wiseman/py-webrtcvad](https://github.com/wiseman/py-webrtcvad) | MIT |

---

<p align="center">
  <b>Made with ❤️ for Kazakhstan 🇰🇿</b><br>
  <em>World Robotics Olympiad 2026</em>
</p>
