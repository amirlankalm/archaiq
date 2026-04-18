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


class PiperSpeaker(Speaker):
    """
    Speaks text via Piper TTS (ONNX, VITS-based neural TTS).
    Using the Kazakh ISSAI high-fidelity model.
    """
    def __init__(self, model_path="voices/kk_KZ-issai-high.onnx"):
        self.model_path = model_path
        self._voice = None
        self._sample_rate = 22050  # Piper standard

    async def warm_up(self) -> None:
        """Load the ONNX model into memory natively."""
        import os
        from piper import PiperVoice
        
        if not os.path.exists(self.model_path):
            logger.error(f"[TTS] Voice model not found at {self.model_path}.")
            logger.error("Run: mkdir -p voices && cd voices && curl -O https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx && curl -O https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx.json")
            return
            
        self._voice = await asyncio.to_thread(PiperVoice.load, self.model_path)
        logger.success(f"[TTS] Piper Neural Voice loaded from {self.model_path}")

    async def speak(self, text: str) -> None:
        """Synthesize text and play audio locally via sounddevice."""
        import re
        text = text.strip()
        # Clean text for the Neural TTS (Markdown chars break phonemes)
        text = re.sub(r'[*_#]', '', text).strip()
        
        if not text or len(text) < MIN_SPEAK_LENGTH or not self._voice:
            return

        import time
        import math
        from rich.live import Live
        from rich.align import Align
        import sounddevice as sd
        
        # Soft vibrant ElevenLabs-style gradient colors
        colors = ["#ff7eb3", "#ff758c", "#ff7eb3", "#ff9ca7", "#ffc3a0", "#ffafbd"]

        try:
            # Generate the audio raw float32 buffer directly
            audio_stream = await asyncio.to_thread(self._voice.synthesize, text)
            # synthesize returns an iterator, we just grab all audio for this sentence
            # to keep it simple, or synthesize synchronously
        except Exception as exc:
            logger.error(f"[TTS] Piper failed to synthesize: {exc}")
            return
            
        try:
            # Piper synthesis logic returns a generator mapping chunks
            audio_data = b""
            for chunk in audio_stream:
                audio_data += chunk.audio_int16_bytes
            
            import numpy as np
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            
            start_t = time.time()
            duration = len(audio_array) / self._sample_rate
            sd.play(audio_array, self._sample_rate)
            
            # Draw the animation while the audio is actively playing
            with Live(auto_refresh=False, transient=True) as live:
                # Loop for the exact duration of the audio
                while time.time() - start_t < duration:
                    t = time.time() - start_t
                    r = 8.0 + 2.5 * math.sin(t * 12)
                    
                    lines = []
                    for y in range(-8, 9):
                        row = ""
                        for x in range(-16, 17):
                            d = math.sqrt(x*x + y*y*4)
                            if d <= r:
                                if d < r * 0.4: row += "█"
                                elif d < r * 0.7: row += "▓"
                                elif d < r * 0.9: row += "▒"
                                else: row += "░"
                            else:
                                row += " "
                        lines.append(row)
                    
                    c_idx = int(t * 4) % len(colors)
                    color = colors[c_idx]
                    
                    output = "\n".join(lines)
                    display_str = f"[{color}]{output}[/{color}]\n\n[bold cyan]🔊 Archaiq:[/bold cyan] {text}"
                    live.update(Align.center(display_str), refresh=True)
                    
                    await asyncio.sleep(0.05)
                    
        except Exception as exc:
            logger.error(f"[TTS] Playback error: {exc}")
        finally:
            console.print(f"[bold cyan]🔊 Archaiq:[/bold cyan] {text}")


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
        _speaker = PiperSpeaker()
    await _speaker.speak(text)


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    async def _test():
        s = PiperSpeaker()
        await s.warm_up()
        for phrase in [
            "Сәлем! Мен Архаиқпын.",
            "Абай Құнанбайұлы — қазақтың ұлы ақыны.",
            "Домбыра — қазақ халқының жаны мен рухы.",
        ]:
            console.print(f"[dim]▶[/dim] {phrase}")
            await s.speak(phrase)

    asyncio.run(_test())
