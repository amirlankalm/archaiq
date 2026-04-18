"""
audio_capture.py — Push-to-Talk Microphone Input
=================================================
Records audio from the default microphone while the user holds ENTER,
then returns a NumPy float32 array at the sample rate expected by mlx-whisper.

Design decisions:
  • sounddevice is used because it exposes a low-level PortAudio stream that
    works natively on Apple Silicon without Rosetta translation.
  • Sample rate is fixed at 16 kHz — Whisper's native rate; no resampling needed.
  • Mono (1 channel) recording reduces memory usage by 2x vs stereo.
  • The recording runs in a background thread while the main asyncio loop
    remains unblocked (via asyncio.to_thread).
  • A max recording length guard (MAX_DURATION_S) prevents runaway memory
    accumulation if someone leaves the mic open.

Usage:
    audio = await capture_audio()   # blocks until user releases ENTER
    # audio is np.ndarray of shape (N,), dtype=float32, sample_rate=16000
"""

import asyncio
import threading
from typing import Optional

import numpy as np
import sounddevice as sd
from loguru import logger
from rich.console import Console

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAMPLE_RATE     = 16_000        # Hz — matches mlx-whisper's expected input
CHANNELS        = 1             # Mono; Whisper only uses a single channel
DTYPE           = "float32"     # PCM float32 matches Whisper's input format
MAX_DURATION_S  = 30            # Hard cap: discard recordings over 30 seconds
MIN_DURATION_S  = 0.3           # Ignore sub-300ms blips (button bounce)

console = Console()


# ---------------------------------------------------------------------------
# Recording Logic
# ---------------------------------------------------------------------------

class AudioCapture:
    """
    Push-to-talk audio recorder.

    Call `await capture()` to record.  The method blocks until the user
    presses ENTER to stop (or MAX_DURATION_S is reached).

    Returns:
        np.ndarray of shape (N,) with dtype=float32, or None if the
        recording was too short.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        channels: int    = CHANNELS,
    ):
        self.sample_rate = sample_rate
        self.channels    = channels
        self._frames: list[np.ndarray] = []  # Accumulates audio chunks
        self._recording  = False
        logger.info(
            f"AudioCapture ready (rate={sample_rate}Hz, ch={channels}, "
            f"max={MAX_DURATION_S}s)"
        )

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    async def capture(self) -> Optional[np.ndarray]:
        """
        Async entry point — runs the blocking recording on a thread pool
        so the asyncio event loop stays responsive.
        """
        return await asyncio.to_thread(self._blocking_record)

    # -----------------------------------------------------------------------
    # Internal — runs on a worker thread
    # -----------------------------------------------------------------------

    def _blocking_record(self) -> Optional[np.ndarray]:
        """
        Opens a sounddevice InputStream, prints a prompt, and captures audio
        until ENTER is pressed or MAX_DURATION_S is reached.
        """
        self._frames = []
        self._recording = True

        # sounddevice callback — called from an internal audio thread
        def _callback(indata: np.ndarray, frames: int, time_info, status):
            if status:
                logger.warning(f"[Audio] Stream status: {status}")
            if self._recording:
                # Flatten stereo→mono if sounddevice opens stereo unexpectedly
                self._frames.append(indata[:, 0].copy())

        console.print("\n[bold green]🎤  Holding… Speak now! Press [ENTER] to stop.[/bold green]")

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=DTYPE,
            callback=_callback,
            blocksize=1024,          # ~64ms chunks; small = low latency
        ):
            # Run a background thread that watches for ENTER key
            stop_event = threading.Event()
            input_thread = threading.Thread(
                target=self._wait_for_enter,
                args=(stop_event,),
                daemon=True,
            )
            input_thread.start()

            # Timeout guard
            stop_event.wait(timeout=MAX_DURATION_S)

        self._recording = False

        if not self._frames:
            logger.warning("[Audio] No audio captured.")
            return None

        # Concatenate all chunks into one flat array
        audio = np.concatenate(self._frames, axis=0).astype(np.float32)
        duration_s = len(audio) / self.sample_rate

        if duration_s < MIN_DURATION_S:
            logger.warning(f"[Audio] Recording too short ({duration_s:.2f}s) — discarding.")
            return None

        # -----------------------------
        # WebRTC VAD Noise Filter
        # -----------------------------
        try:
            import webrtcvad
            vad = webrtcvad.Vad(3)  # Aggressive noise filtering
            audio_pcm16 = (audio * 32767).astype(np.int16)
            frame_len = int(self.sample_rate * 30 / 1000) # 30ms frames
            speech_frames = 0
            
            for i in range(0, len(audio_pcm16) - frame_len, frame_len):
                if vad.is_speech(audio_pcm16[i:i+frame_len].tobytes(), self.sample_rate):
                    speech_frames += 1
                    
            # We need at least ~150ms of pure speech to wake the LLM
            if speech_frames < 5:
                logger.warning(f"[Audio] Discarding {duration_s:.2f}s of background noise / static (VAD rejected).")
                return None
        except ImportError:
            logger.warning("[Audio] webrtcvad not installed, skipping silence rejection.")

        logger.info(
            f"[Audio] Captured {duration_s:.2f}s of true speech "
            f"({len(audio)} samples)"
        )

        return audio

    @staticmethod
    def _wait_for_enter(stop_event: threading.Event) -> None:
        """Blocks the input thread until ENTER is pressed, then signals stop."""
        input()          # Waits for newline from stdin
        stop_event.set()


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

# Shared singleton — avoids recreating sounddevice handles on every call
_capturer: Optional[AudioCapture] = None


async def capture_audio() -> Optional[np.ndarray]:
    """
    Module-level shortcut.  Lazily creates a shared AudioCapture instance
    and delegates to its `capture()` method.
    """
    global _capturer
    if _capturer is None:
        _capturer = AudioCapture()
    return await _capturer.capture()


# ---------------------------------------------------------------------------
# CLI Test Harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import soundfile as sf

    async def _test():
        console.print("[bold]Audio Capture Test[/bold]")
        audio = await capture_audio()
        if audio is not None:
            out_path = "/tmp/archaiq_test_recording.wav"
            sf.write(out_path, audio, SAMPLE_RATE)
            console.print(f"[green]Saved to {out_path}[/green]")
        else:
            console.print("[yellow]Nothing captured.[/yellow]")

    asyncio.run(_test())
