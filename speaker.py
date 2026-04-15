"""
speaker.py — Text-to-Speech (TTS) Output
==========================================
Converts text to synthesised speech and plays it through the default audio output.

Architecture — designed for *hot-swappability*:
  The Speaker base class defines the interface.  TTS backends are concrete
  subclasses.  To swap the TTS engine:
    1. Implement a new subclass of Speaker.
    2. Change one import line in main.py.
  No other code changes required.

Provided backends:
  • Pyttsx3Speaker  — MVP, uses macOS NSSpeechSynthesizer via pyttsx3.
                      Offline, zero model download, ~100ms latency.
                      Voice is set to 'Aizhan' (Kazakh) if available,
                      otherwise falls back to the system default.

  • KokoroSpeaker   — STUB for future upgrade to Kokoro-ONNX TTS.
                      Uncomment and install kokoro-onnx when ready.

Usage:
    speaker = Pyttsx3Speaker()
    await speaker.speak("Сәлем, мен Архаиқпын!")
"""

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Optional

from loguru import logger
from rich.console import Console

console = Console()


# ---------------------------------------------------------------------------
# Abstract Base — defines the interface every TTS backend must implement
# ---------------------------------------------------------------------------

class Speaker(ABC):
    """
    Abstract TTS interface.

    Subclasses must implement:
        async speak(text: str) -> None
        async warm_up() -> None  (optional — override if model load is needed)
    """

    @abstractmethod
    async def speak(self, text: str) -> None:
        """Synthesise and play *text*.  Awaitable; should not block the loop."""
        ...

    async def warm_up(self) -> None:
        """
        Pre-load models or initialise audio subsystems.
        Default is a no-op; override when your backend has startup cost.
        """
        pass


# ---------------------------------------------------------------------------
# Backend 1: pyttsx3 — MVP, NSSpeechSynthesizer on macOS
# ---------------------------------------------------------------------------

class Pyttsx3Speaker(Speaker):
    """
    Wraps pyttsx3/NSSpeechSynthesizer for macOS text-to-speech.

    pyttsx3.Engine is NOT thread-safe and CANNOT be shared between coroutines.
    We run every call on a dedicated worker thread via asyncio.to_thread.

    Voice selection:
        On macOS Ventura+, 'Aizhan' is a Kazakh-language voice available in
        System Preferences → Accessibility → Spoken Content → Voices → Kazakh.
        If not installed, we fall back to the macOS default (usually Siri US).
        To add the Kazakh voice: System Preferences → Spoken Content → Manage.
    """

    # Target Kazakh voice names in priority order
    KAZAKH_VOICE_NAMES = ["Аизхан", "Aizhan", "Medet", "Madina"]

    def __init__(self, rate: int = 175, volume: float = 0.95):
        """
        Args:
            rate:   Speech rate in words-per-minute (pyttsx3 default: 200).
                    175 is slightly slower — easier to understand for Kazakh.
            volume: 0.0 (silent) – 1.0 (full).
        """
        self._rate   = rate
        self._volume = volume
        self._engine = None   # Lazy init on first speak call
        logger.info("Pyttsx3Speaker created (engine will initialise on first call)")

    def _get_engine(self):
        """
        Lazily initialise pyttsx3.  Must be called from the worker thread
        that will actually use the engine.
        """
        if self._engine is None:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)

            # Try to find and set a Kazakh voice
            voices    = engine.getProperty("voices")
            kk_voice  = self._find_kazakh_voice(voices)
            if kk_voice:
                engine.setProperty("voice", kk_voice.id)
                logger.info(f"[TTS] Using Kazakh voice: {kk_voice.name}")
            else:
                logger.warning(
                    "[TTS] Kazakh voice not found — using system default. "
                    "Install 'Aizhan' in macOS System Preferences for native Kazakh."
                )
            self._engine = engine
        return self._engine

    def _find_kazakh_voice(self, voices) -> Optional[object]:
        """Return the first voice whose name matches our Kazakh candidates."""
        for candidate in self.KAZAKH_VOICE_NAMES:
            for v in voices:
                if candidate.lower() in v.name.lower():
                    return v
        # Fallback: look for any voice tagged with Kazakh locale
        for v in voices:
            if hasattr(v, "languages"):
                for lang in v.languages:
                    if "kk" in lang.lower() or "kaz" in lang.lower():
                        return v
        return None

    def _blocking_speak(self, text: str) -> None:
        """Synchronous TTS — runs on a worker thread."""
        engine = self._get_engine()
        t0 = time.perf_counter()
        engine.say(text)
        engine.runAndWait()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(f"[TTS] Spoken in {elapsed_ms:.0f}ms: {text!r}")

    async def speak(self, text: str) -> None:
        """Async entry point — delegates to worker thread."""
        if not text or not text.strip():
            return
        console.print(f"[bold cyan]🔊 Archaiq:[/bold cyan] {text}")
        await asyncio.to_thread(self._blocking_speak, text)

    async def warm_up(self) -> None:
        """Initialise the engine and say a silent space to pre-load audio."""
        await asyncio.to_thread(self._get_engine)
        logger.success("[TTS] Pyttsx3 engine warmed up.")


# ---------------------------------------------------------------------------
# Backend 2: Kokoro ONNX — HIGH QUALITY (Stub/Future)
# ---------------------------------------------------------------------------
# Uncomment when you install: pip install kokoro-onnx sounddevice
#
# class KokoroSpeaker(Speaker):
#     """
#     High-quality TTS using Kokoro-ONNX model (~100 MB).
#     Provides neural-quality voices; runs on MPS via ONNXRuntime CoreML EP.
#
#     Voices: 'af_heart' (warm female), 'am_adam' (male), etc.
#     Language support: English primary; Kazakh partial (use for proper names).
#
#     Upgrade path from Pyttsx3Speaker:
#       1. pip install kokoro-onnx
#       2. Change speaker = Pyttsx3Speaker() → KokoroSpeaker() in main.py
#       3. Done — interface is identical.
#     """
#     def __init__(self, voice: str = "af_heart"):
#         from kokoro_onnx import Kokoro
#         self._kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
#         self._voice  = voice
#
#     async def speak(self, text: str) -> None:
#         import sounddevice as sd
#         samples, sr = await asyncio.to_thread(
#             self._kokoro.create, text, voice=self._voice, speed=1.0, lang="kk"
#         )
#         await asyncio.to_thread(sd.play, samples, sr)
#         await asyncio.to_thread(sd.wait)


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

_speaker: Optional[Speaker] = None


async def speak(text: str) -> None:
    """Lazy singleton convenience wrapper using the default Pyttsx3Speaker."""
    global _speaker
    if _speaker is None:
        _speaker = Pyttsx3Speaker()
    await _speaker.speak(text)


# ---------------------------------------------------------------------------
# CLI Test Harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_phrases = [
        "Сәлем! Мен Архаиқпын.",
        "Қазақстанның астанасы — Астана.",
        "Домбыра — қазақ халқының жаны.",
    ]

    async def _test():
        speaker = Pyttsx3Speaker()
        await speaker.warm_up()
        for phrase in test_phrases:
            console.print(f"Speaking: [italic]{phrase}[/italic]")
            await speaker.speak(phrase)
            await asyncio.sleep(0.5)

    console = Console()
    asyncio.run(_test())
