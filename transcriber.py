"""
transcriber.py — MLX-Whisper ASR Wrapper
==========================================
Transcribes audio (NumPy float32 arrays) to Kazakh text using mlx-whisper,
Apple Silicon's Metal-accelerated port of OpenAI Whisper.

Design decisions:
  • Model is loaded ONCE at startup and kept in RAM between calls to avoid
    the ~2-second model-load penalty on every utterance.
  • Target language is hard-coded to "kk" (Kazakh) — this forces the decoder
    to output Kazakh regardless of what language is spoken, which is correct
    behaviour for this robot.
  • `initial_prompt` provides Kazakh seed tokens to bias the decoder away
    from Russian/English transliterations.
  • `no_speech_threshold` is tuned to 0.6 (default 0.6) — raise this if you
    get false positives in a noisy competition hall.
  • The model runs inside `asyncio.to_thread` so transcription never blocks
    the event loop while a long audio clip is being processed.

Model selection:
    "mlx-community/whisper-large-v3-turbo" is the recommended default — it is
    distilled to ~800 MB on-disk, runs at ~10-15 RTF on M4, and supports Kazakh.
    Use "mlx-community/whisper-small" (~200 MB) if you need faster cold start.
"""

import asyncio
import time
from typing import Optional

import numpy as np
from loguru import logger

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Swap model to trade speed vs accuracy:
#   whisper-medium  (~450 MB) great balance
#   whisper-large-v3-turbo (~800 MB) highest accuracy  ← DEFAULT (best for Kazakh)
WHISPER_MODEL   = "mlx-community/whisper-large-v3-turbo"
WHISPER_LANG    = "kk"       # Kazakh BCP-47 language code
SAMPLE_RATE     = 16_000     # Must match audio_capture.py

# A strong Kazakh seed helps the decoder stay firmly in Kazakh
INITIAL_PROMPT  = "Сәлем. Бұл қазақ тіліндегі мәтін. Мен қазақша сөйлеп тұрмын."

# Silence filter — segments below this probability are treated as non-speech
NO_SPEECH_THRESHOLD = 0.60


# ---------------------------------------------------------------------------
# Transcriber Class
# ---------------------------------------------------------------------------

class Transcriber:
    """
    Wraps mlx-whisper for Kazakh ASR.

    The model is loaded during `__init__`.  Subsequent calls to `transcribe()`
    reuse the loaded model and return in typically 0.5–2 seconds on M4.

    Usage:
        t = Transcriber()
        text = await t.transcribe(audio_array)
    """

    def __init__(self, model: str = WHISPER_MODEL):
        self.model_name = model
        self._model_loaded = False
        # Intentionally lazy — actual load happens on first transcription call
        # to avoid blocking the startup sequence while Ollama is warming up.
        logger.info(f"Transcriber created — model will load on first call: {model}")

    def _ensure_model_loaded(self) -> None:
        """
        Load the mlx-whisper model into (ANE/GPU) memory if not already done.

        mlx_whisper.load_model() is a one-time operation. Subsequent calls to
        mlx_whisper.transcribe() reuse the cached model.
        """
        if self._model_loaded:
            return

        logger.info(f"Loading Whisper model '{self.model_name}'…")
        t0 = time.time()

        # mlx-whisper uses a global model cache internally; no explicit load
        # function needed — the model is loaded on first transcribe call.
        # We trigger a dummy transcription on silence to warm it up.
        import mlx_whisper
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)  # 1s of silence

        mlx_whisper.transcribe(
            silence,
            path_or_hf_repo=self.model_name,
            language=WHISPER_LANG,
            verbose=False,
        )

        self._model_loaded = True
        logger.success(
            f"Whisper model loaded in {time.time() - t0:.1f}s — "
            f"subsequent calls will be fast."
        )

    async def transcribe(self, audio: np.ndarray) -> Optional[str]:
        """
        Transcribe *audio* (float32 NumPy array at 16kHz) to Kazakh text.

        Runs on a thread pool with `asyncio.to_thread` so the event loop is
        never blocked during the (potentially multi-second) inference.

        Returns:
            Transcribed string, or None if no speech was detected.
        """
        return await asyncio.to_thread(self._blocking_transcribe, audio)

    def _blocking_transcribe(self, audio: np.ndarray) -> Optional[str]:
        """
        Synchronous transcription — called from a worker thread.

        Returns the Kazakh text, or None if the model detected silence/noise.
        """
        import mlx_whisper

        self._ensure_model_loaded()

        if audio is None or len(audio) == 0:
            logger.warning("[ASR] Empty audio — skipping transcription.")
            return None

        logger.info(f"[ASR] Transcribing {len(audio)/SAMPLE_RATE:.2f}s of audio…")
        t0 = time.perf_counter()

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model_name,
            language=WHISPER_LANG,
            initial_prompt=INITIAL_PROMPT,
            no_speech_threshold=NO_SPEECH_THRESHOLD,
            condition_on_previous_text=False,  # CRITICAL: Prevents hallucinating nonsense from noise
            # fp16=True is the default on MLX; included for clarity:
            fp16=True,
            verbose=False,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        text = result.get("text", "").strip()

        if not text:
            logger.warning("[ASR] No speech detected.")
            return None

        real_time_factor = elapsed_ms / (len(audio) / SAMPLE_RATE * 1000)
        logger.info(
            f"[ASR] Transcribed in {elapsed_ms:.0f}ms "
            f"(RTF={real_time_factor:.2f}): {text!r}"
        )
        return text

    async def warm_up(self) -> None:
        """
        Pre-load the model to avoid first-call latency during the demo.
        Call this during startup after the event loop is running.
        """
        await asyncio.to_thread(self._ensure_model_loaded)
        logger.success("[ASR] Model warmed up and ready.")


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

_transcriber: Optional[Transcriber] = None


async def transcribe_audio(audio: np.ndarray) -> Optional[str]:
    """Lazy singleton convenience wrapper."""
    global _transcriber
    if _transcriber is None:
        _transcriber = Transcriber()
    return await _transcriber.transcribe(audio)


# ---------------------------------------------------------------------------
# CLI Test Harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from rich.console import Console

    console = Console()

    async def _test():
        if len(sys.argv) > 1:
            import soundfile as sf
            audio, sr = sf.read(sys.argv[1], dtype="float32")
            if sr != SAMPLE_RATE:
                console.print(f"[yellow]Warning: file is {sr}Hz, expected {SAMPLE_RATE}Hz[/yellow]")
        else:
            console.print("[yellow]No .wav file provided — transcribing 1s of silence as warm-up test.[/yellow]")
            audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

        t = Transcriber()
        result = await t.transcribe(audio)
        console.print(f"[bold]Transcription:[/bold] {result}")

    asyncio.run(_test())
