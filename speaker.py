"""
speaker.py — Text-to-Speech (TTS) Output
==========================================
Uses macOS `say` command as an async subprocess — one process per sentence,
isolated, sequential, zero threading bugs.

Voice selection order:
  1. Aru (kk_KZ)    — native Kazakh Siri voice, ALREADY installed on this Mac
  2. Milena (ru_RU) — Russian Cyrillic voice (good Kazakh pronunciation)
  3. Samantha       — English fallback

WHY NOT pyttsx3:
  pyttsx3 calls NSSpeechSynthesizer from asyncio thread-pool workers — when
  sentences arrive fast from the LLM stream, multiple engine instances race,
  causing cutoffs, restarts, and 2ms "spoken" timings (engine queued but
  didn't wait). Subprocess `say` is isolated per sentence — can't conflict.
"""

import asyncio
import subprocess
from abc import ABC, abstractmethod
from typing import Optional

from loguru import logger
from rich.console import Console

console = Console()

MIN_SPEAK_LENGTH = 15   # Chars — skip fragments shorter than this


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class Speaker(ABC):
    @abstractmethod
    async def speak(self, text: str) -> None: ...
    async def warm_up(self) -> None: pass


# ---------------------------------------------------------------------------
# MacSpeaker — macOS `say` subprocess
# ---------------------------------------------------------------------------

class MacSpeaker(Speaker):
    """
    Speaks text via `say` subprocess — isolated per sentence, async-safe.

    With `Aru (kk_KZ)` Siri voice installed, Kazakh Cyrillic is pronounced
    correctly at a natural, intelligible pace.
    """

    # Priority order — first match wins
    VOICE_PRIORITY = [
        "Aru",           # kk_KZ — Kazakh Siri voice (installed on this machine)
        "Milena",        # ru_RU — Russian Cyrillic fallback
        "Yuri",          # ru_RU — Russian male fallback
        "Katya",         # ru_RU
        "Samantha",      # en_US — last resort
    ]

    def __init__(self, rate: int = 145):
        """
        rate: words-per-minute. 145 = natural conversational pace.
              Slower than default (200) — sounds more human, easier to follow.
        """
        self._rate  = rate
        self._voice = self._find_best_voice()
        logger.info(f"[TTS] MacSpeaker ready — voice='{self._voice}', rate={rate} wpm")

    def _find_best_voice(self) -> str:
        """Scan `say -v ?` and return the highest-priority available voice."""
        try:
            out = subprocess.check_output(["say", "-v", "?"], text=True, timeout=5)
            installed = [line.split()[0] for line in out.splitlines() if line.strip()]
            for candidate in self.VOICE_PRIORITY:
                for name in installed:
                    if name.lower().startswith(candidate.lower()):
                        logger.info(f"[TTS] Selected voice: '{name}'")
                        return name
        except Exception as exc:
            logger.warning(f"[TTS] Could not query voices: {exc}")

        logger.warning("[TTS] Falling back to 'Samantha' (English)")
        return "Samantha"

    async def speak(self, text: str) -> None:
        """Speak *text*. Awaits until audio fully finishes — clean, sequential."""
        text = text.strip()
        if not text or len(text) < MIN_SPEAK_LENGTH:
            return

        import time
        import math
        from rich.live import Live
        from rich.align import Align
        
        # Soft vibrant ElevenLabs-style gradient colors
        colors = ["#ff7eb3", "#ff758c", "#ff7eb3", "#ff9ca7", "#ffc3a0", "#ffafbd"]

        try:
            proc = await asyncio.create_subprocess_exec(
                "say",
                "-v", self._voice,
                "-r", str(self._rate),
                text,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            
            start_t = time.time()
            # transient=True erases the animation from terminal scrollback once completed
            with Live(auto_refresh=False, transient=True) as live:
                while proc.returncode is None:
                    t = time.time() - start_t
                    # Pulsating radius based on sine wave
                    r = 8.0 + 2.5 * math.sin(t * 12)
                    
                    lines = []
                    for y in range(-8, 9):
                        row = ""
                        for x in range(-16, 17):
                            d = math.sqrt(x*x + y*y*4)  # account for character height/width ratio
                            if d <= r:
                                # create gradient shading from core to edges
                                if d < r * 0.4:
                                    row += "█"
                                elif d < r * 0.7:
                                    row += "▓"
                                elif d < r * 0.9:
                                    row += "▒"
                                else:
                                    row += "░"
                            else:
                                row += " "
                        lines.append(row)
                    
                    # Cycle through colors over time
                    c_idx = int(t * 4) % len(colors)
                    color = colors[c_idx]
                    
                    # Group as a single centered string
                    output = "\n".join(lines)
                    display_str = f"[{color}]{output}[/{color}]\n\n[bold cyan]🔊 Archaiq:[/bold cyan] {text}"
                    live.update(Align.center(display_str), refresh=True)
                    
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=0.05)
                    except asyncio.TimeoutError:
                        pass

        except Exception as exc:
            logger.error(f"[TTS] say command failed: {exc}")
        finally:
            # Leave just the subtitle on history without the big sphere
            console.print(f"[bold cyan]🔊 Archaiq:[/bold cyan] {text}")

    async def warm_up(self) -> None:
        """Pre-load the voice engine with a silent phrase."""
        proc = await asyncio.create_subprocess_exec(
            "say", "-v", self._voice, "-r", str(self._rate), "Сәлем",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        logger.success(f"[TTS] Voice '{self._voice}' warmed up.")


# ---------------------------------------------------------------------------
# Stub for future neural TTS (Kokoro, Coqui, etc.)
# ---------------------------------------------------------------------------
# class KokoroSpeaker(Speaker):
#     """Swap in for high-quality neural TTS. Same interface, no other changes."""
#     def __init__(self, voice="af_heart"):
#         from kokoro_onnx import Kokoro
#         self._k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
#         self._voice = voice
#     async def speak(self, text):
#         import sounddevice as sd
#         samples, sr = await asyncio.to_thread(
#             self._k.create, text, voice=self._voice, speed=1.0, lang="kk"
#         )
#         await asyncio.to_thread(sd.play, samples, sr)
#         await asyncio.to_thread(sd.wait)


# ---------------------------------------------------------------------------
# Convenience singleton
# ---------------------------------------------------------------------------

_speaker: Optional[Speaker] = None

async def speak(text: str) -> None:
    global _speaker
    if _speaker is None:
        _speaker = MacSpeaker()
    await _speaker.speak(text)


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    async def _test():
        s = MacSpeaker()
        await s.warm_up()
        for phrase in [
            "Сәлем! Мен Архаиқпын.",
            "Абай Құнанбайұлы — қазақтың ұлы ақыны.",
            "Домбыра — қазақ халқының жаны мен рухы.",
        ]:
            console.print(f"[dim]▶[/dim] {phrase}")
            await s.speak(phrase)

    asyncio.run(_test())
