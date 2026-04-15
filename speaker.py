"""
speaker.py — Text-to-Speech (TTS) Output
==========================================
Converts text to speech using macOS's built-in `say` command.

WHY `say` INSTEAD OF pyttsx3:
  pyttsx3 wraps NSSpeechSynthesizer but runs it on arbitrary asyncio thread-pool
  workers — when sentences arrive fast from the LLM stream, multiple engine
  instances fight each other, causing cutoffs, restarts, and silence.

  macOS `say` is the same NSSpeechSynthesizer exposed as a subprocess.
  Each call is a fresh, isolated process — no shared state, no threading bugs,
  perfectly sequential. It blocks until the audio is fully played, then exits.

Voice priority:
  1. "Aizhan"  — native Kazakh voice (install in System Settings → Spoken Content)
  2. "Samantha" — English fallback (always present on macOS)
  The voice is detected once at startup and reused every call.

Hot-swappable: change `main.py` to use `KokoroSpeaker` for neural TTS later.
"""

import asyncio
import shutil
import subprocess
from abc import ABC, abstractmethod
from typing import Optional

from loguru import logger
from rich.console import Console

console = Console()

# Minimum characters before we bother synthesising a fragment.
# This prevents the TTS from firing on "Иә." or "Жоқ." isolated utterances
# that would sound choppy — they get buffered into the next sentence instead.
MIN_SPEAK_LENGTH = 15


# ---------------------------------------------------------------------------
# Abstract base — defines the interface every backend must satisfy
# ---------------------------------------------------------------------------

class Speaker(ABC):
    @abstractmethod
    async def speak(self, text: str) -> None: ...
    async def warm_up(self) -> None: pass


# ---------------------------------------------------------------------------
# Backend: macOS `say` — stable, offline, no dependencies
# ---------------------------------------------------------------------------

class MacSpeaker(Speaker):
    """
    Calls /usr/bin/say as a subprocess for each sentence.

    Why subprocess per sentence and not one long process?
      • Each `say` call is isolated — a crash or cutoff doesn't affect the next.
      • We get natural inter-sentence pauses for free.
      • asyncio.create_subprocess_exec lets the event loop stay live while audio plays.

    Rate: 160 words/min is slightly slower than default (200) — clearer for Kazakh.
    """

    KAZAKH_VOICES  = ["Aizhan", "Medet", "Madina"]   # In priority order
    FALLBACK_VOICE = "Samantha"

    def __init__(self, rate: int = 160):
        self._rate  = rate
        self._voice = self._find_best_voice()
        logger.info(f"[TTS] MacSpeaker ready — voice='{self._voice}', rate={rate}")

    # -----------------------------------------------------------------------

    def _find_best_voice(self) -> str:
        """Scan `say -v ?` output and return the best available voice."""
        try:
            out = subprocess.check_output(["say", "-v", "?"], text=True, timeout=5)
            lines = out.lower()
            for candidate in self.KAZAKH_VOICES:
                if candidate.lower() in lines:
                    logger.info(f"[TTS] Found Kazakh voice: {candidate}")
                    return candidate
        except Exception as exc:
            logger.warning(f"[TTS] Could not query voices: {exc}")

        logger.warning(
            f"[TTS] Kazakh voice not found — using '{self.FALLBACK_VOICE}'. "
            "Install 'Aizhan' in System Settings → Accessibility → Spoken Content → Manage Voices."
        )
        return self.FALLBACK_VOICE

    async def speak(self, text: str) -> None:
        """Speak *text* using `say`.  Awaits until audio finishes playing."""
        text = text.strip()
        if not text or len(text) < MIN_SPEAK_LENGTH:
            return

        console.print(f"[bold cyan]🔊 Archaiq:[/bold cyan] {text}")
        logger.debug(f"[TTS] Speaking ({len(text)} chars): {text!r}")

        try:
            # asyncio subprocess — non-blocking while audio plays
            proc = await asyncio.create_subprocess_exec(
                "say",
                "-v", self._voice,
                "-r", str(self._rate),
                text,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.wait()   # Blocks this coroutine but NOT the event loop
        except Exception as exc:
            logger.error(f"[TTS] say command failed: {exc}")

    async def warm_up(self) -> None:
        """Speak a silent char to pre-load the voice engine."""
        proc = await asyncio.create_subprocess_exec(
            "say", "-v", self._voice, "-r", str(self._rate), " ",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        logger.success("[TTS] Warm-up complete.")


# ---------------------------------------------------------------------------
# Backend stub: Kokoro neural TTS (swap in for higher quality)
# ---------------------------------------------------------------------------
# Uncomment when ready:
#
# class KokoroSpeaker(Speaker):
#     def __init__(self, voice="af_heart"):
#         from kokoro_onnx import Kokoro
#         self._k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
#         self._voice = voice
#
#     async def speak(self, text):
#         import sounddevice as sd
#         samples, sr = await asyncio.to_thread(
#             self._k.create, text, voice=self._voice, speed=1.0, lang="kk"
#         )
#         await asyncio.to_thread(sd.play, samples, sr)
#         await asyncio.to_thread(sd.wait)


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

_speaker: Optional[Speaker] = None

async def speak(text: str) -> None:
    global _speaker
    if _speaker is None:
        _speaker = MacSpeaker()
    await _speaker.speak(text)


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    async def _test():
        s = MacSpeaker()
        await s.warm_up()
        for phrase in [
            "Сәлем! Мен Архаиқпын.",
            "Қазақстанның астанасы — Астана қаласы.",
            "Абайдың өлеңдері — қазақ әдебиетінің ең биік шыңы.",
        ]:
            console.print(f"[dim]Speaking:[/dim] {phrase}")
            await s.speak(phrase)
            await asyncio.sleep(0.3)

    asyncio.run(_test())
