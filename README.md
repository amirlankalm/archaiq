# Archaiq / Архайқ — AI Robot for World Robotics Olympiad 🤖🇰🇿

*(Scroll down for Russian version / Русская версия ниже)*

**Archaiq** is a fully offline, voice-to-voice Kazakh cultural AI assistant designed specifically for robotics competitions like the **World Robotics Olympiad (WRO)**. It runs entirely on a MacBook Pro M4 (Apple Silicon) without requiring any internet connection. 

---

## 🇬🇧 English Description

### 🌟 Core Idea
The main concept behind Archaiq is to create a fast, local, and culturally aware voice assistant. Most modern AI assistants require cloud connectivity and struggle with the Kazakh language. Archaiq operates 100% locally, processing voice input, retrieving culturally relevant knowledge (like history and proverbs), and speaking back in natural Kazakh. This makes it a perfect interactive module for a robotics exhibition.

### ⚙️ Technology Stack
We use a pipeline of optimized, state-of-the-art AI models:
- **ASR (Speech-to-Text)**: `mlx-whisper` (Whisper large-v3-turbo) running directly on the Apple Neural Engine for fast Kazakh voice recognition.
- **RAG (Knowledge Base)**: `ChromaDB` paired with `sentence-transformers` for vector search over local cultural documents (e.g., Abay's words, history).
- **LLM (Brain)**: `qwen2.5:7b` served locally via `Ollama` for fast, intelligent, and context-aware responses.
- **TTS (Text-to-Speech)**: Native macOS voice synthesis (`MacSpeaker`) or `pyttsx3` pipelined to speak sentence-by-sentence as the LLM generates them, minimizing latency.

### 🏗️ Architecture
The system is an asynchronous event loop that works in the following sequence:
1. **Audio Capture**: Push-to-talk microphone recording via `sounddevice`.
2. **Transcription**: Audio is instantly converted to Kazakh text by `mlx-whisper`.
3. **Retrieval**: The text is used to query the local vector database (`ChromaDB`) to fetch relevant context files.
4. **Generation**: The prompt + context is sent to the LLM (`Ollama` + `Qwen`).
5. **Speech**: As the LLM streams the output text, it is immediately spoken aloud by the TTS Engine.

### 💻 System Requirements & Memory Budget
- **Hardware:** MacBook Pro M4 (or other Apple Silicon) with at least 16GB Unified Memory.
- **Memory Footprint:** ~6GB total (Ollama ~4.5GB, Whisper ~800MB, ST ~420MB, ChromaDB ~50MB).

### 🚀 Quick Start
1. Start Ollama: `ollama run qwen2.5:7b`
2. Prepare environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Add custom data: Drop `.txt` or `.pdf` files into the `./data/` folder.
4. Run the robot: `python main.py`
5. Use `[ENTER]` to start and stop recording your voice.

---

## 🇷🇺 Описание на Русском

### 🌟 Основная идея
**Archaiq** — это голосовой ИИ-робот на казахском языке, работающий полностью автономно (без интернета). Проект разработан специально для соревнований по робототехнике, таких как **World Robotics Olympiad (WRO)**. Большинство голосовых помощников требуют подключения к сети и плохо поддерживают казахский язык. Archaiq решает эту проблему: он "слушает" пользователя, находит информацию в локальной базе знаний (история Казахстана, слова назидания Абая) и отвечает голосом в реальном времени.

### ⚙️ Технологический стек
Проект использует оптимизированные локальные нейросети:
- **Распознавание речи (ASR)**: `mlx-whisper` (Whisper large-v3-turbo), работающий на процессорах Apple (Metal/ANE) для мгновенного перевода голоса в текст на казахском.
- **База знаний (RAG)**: векторная база данных `ChromaDB` и `sentence-transformers` для поиска по локальным документам.
- **Мозговой центр (LLM)**: языковая модель `qwen2.5:7b`, запущенная локально через `Ollama`.
- **Синтез речи (TTS)**: встроенный синтезатор macOS (`MacSpeaker` или `pyttsx3`), который начинает озвучивать текст по предложениям, не дожидаясь полного ответа от LLM (pipelining), что сводит задержку к минимуму.

### 🏗️ Архитектура (Как это работает)
Система работает как непрерывный асинхронный цикл:
1. **Запись**: Пользователь нажимает кнопку и говорит в микрофон.
2. **Распознавание**: Звук быстро переводится в текст через нейросеть `mlx-whisper`.
3. **Поиск контекста**: Текст передается в `ChromaDB`, чтобы найти актуальные факты из загруженных `.txt` и `.pdf` документов.
4. **Генерация ответа**: Текст пользователя и найденные факты отправляются в LLM (`Ollama`).
5. **Озвучка**: По мере того как LLM генерирует слова, они сразу же озвучиваются вслух через систему синтеза речи.

### 💻 Системные требования и память
- **Оборудование:** MacBook Pro с чипом Apple Silicon (M1/M2/M3/M4) и 16 ГБ объединенной памяти.
- **Расход памяти:** около ~6 ГБ суммарно (Ollama ~4.5 ГБ, Whisper ~800 МБ, RAG ~420 МБ, ChromaDB ~50 МБ).

### 🚀 Быстрый старт
1. Запустите Ollama с нужной моделью: `ollama run qwen2.5:7b`
2. Настройте Python-среду:
   ```bash
   cd archaiq
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Загрузите `.txt` или `.pdf` файлы в папку `./data/` для добавления знаний.
4. Запустите скрипт: `python main.py`
5. Нажмите `[ENTER]` для начала и остановки записи голоса!
