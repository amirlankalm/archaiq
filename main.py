"""
main.py — Archaiq Orchestrator: The Asynchronous Event Loop
=============================================================
This is the single entry point that wires all four subsystems together:

    AudioCapture → Transcriber → KnowledgeBase (RAG) → LLMEngine → Speaker

Data flow per turn:
    1. User presses ENTER → start recording microphone.
    2. User presses ENTER again → stop recording.
    3. Audio → mlx-whisper → Kazakh transcript.
    4. Transcript → ChromaDB vector search → top-k cultural passages.
    5. (RAG context + transcript) → qwen2.5:7b (streaming) → Kazakh sentences.
    6. Each sentence, as it arrives → pyttsx3 → audio output.
    7. Repeat from step 1.

Latency instrumentation:
    Every stage is timed and logged so you can identify bottlenecks during
    the competition demo.  A Rich summary panel is printed after each turn.

Memory management:
    • NumPy audio arrays are explicitly deleted after transcription.
    • The event loop runs with a bounded number of concurrent tasks.
    • GC is forced between turns to reclaim any FragmentedRAM.
"""

import asyncio
import gc
import sys
import time
import os
import math
from typing import Optional

# Suppress HuggingFace and Transformers noise before anything else imports them
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
warnings.filterwarnings("ignore")

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.live import Live
from rich.align import Align
from rich.table import Table

# --- Project modules ---
from audio_capture import AudioCapture
from knowledge_base import KnowledgeBase
from llm_engine import LLMEngine
from speaker import PiperSpeaker as Speaker
from transcriber import Transcriber

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
# Use a clean, coloured format for terminal output.
# Remove default loguru sink and add a Rich-compatible one.
logger.remove()
logger.add(
    sys.stderr,
    format=(
        "<green>{time:HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
        "<level>{message}</level>"
    ),
    level="ERROR", # Hid DEBUG and INFO logs to clean up the terminal view
    colorize=True,
)

console = Console()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = "./data"              # Local cultural documents for RAG ingestion
RESET_KB = False                 # Set True to force re-embed all documents


# ---------------------------------------------------------------------------
# Pipeline Orchestrator
# ---------------------------------------------------------------------------

class ArchaiqPipeline:
    """
    Manages the lifecycle of all subsystems and runs the main event loop.

    Startup sequence:
        1. Instantiate all modules.
        2. Health-check Ollama.
        3. Index RAG knowledge base.
        4. Warm up ASR and TTS to avoid first-call latency spikes.
        5. Enter the push-to-talk loop.
    """

    def __init__(self):
        self.audio_capture = AudioCapture()
        self.transcriber   = Transcriber()
        self.knowledge_base: Optional[KnowledgeBase] = None
        self.llm_engine    = LLMEngine()
        self.speaker       = Speaker()

    # -----------------------------------------------------------------------
    # Startup
    # -----------------------------------------------------------------------

    async def startup(self) -> bool:
        """
        Initialise all subsystems with a deeply rich, animated Cyberpunk loading TUI.
        Returns False if any critical check fails.
        """
        ARCHAIQ_LOGO = r"""[bold cyan]
    ___    ____  ________  _____    ________ 
   /   |  / __ \/ ____/ / / /   |  /  _/ __ \
  / /| | / /_/ / /   / /_/ / /| |  / // / / /
 / ___ |/ _, _/ /___/ __  / ___ | / // /_/ / 
/_/  |_/_/ |_|\____/_/ /_/_/  |_/___/\___\_\ 
        [/bold cyan][dim]- ҚАЗАҚ ДАУЫСТЫ AI РОБОТЫ -[/dim]
"""
        start_t = time.time()
        
        status_steps = [
            ("Ollama Моделі (Brain) тексерілуде...", False),
            ("RAG Білім қоры сіңірілуде...", False),
            ("Whisper VAD модулі (Ears) қосылуда...", False),
            ("Piper Neural TTS (Voice) жылытылуда...", False)
        ]
        
        startup_failed = False
        error_msg = ""
        current_step_idx = 0
        
        with Live(auto_refresh=False, transient=True) as live:
            async def animate_loader():
                # Runs a 30 FPS render loop for the UI
                spinners = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
                while not startup_done:
                    t = time.time() - start_t
                    frame = int(t * 15)
                    
                    # Generative animated cyberpunk wave
                    wave_len = 25
                    wave_pos = int((t * 20) % wave_len)
                    bar = ["-"] * wave_len
                    for i in range(5):
                        idx = (wave_pos - i) % wave_len
                        bar[idx] = "█" if i == 0 else ("▓" if i == 1 else ("▒" if i == 2 else ("░" if i == 3 else "-")))
                    progress = f"[magenta] [{' '.join(bar)}] [/magenta]"

                    lines = [ARCHAIQ_LOGO, ""]
                    
                    for i, (text, done) in enumerate(status_steps):
                        if i < current_step_idx:
                            lines.append(f"  [bold green]✓[/bold green] [dim]{text}[/dim]")
                        elif i == current_step_idx:
                            spin = spinners[frame % len(spinners)]
                            lines.append(f"  [bold cyan]{spin}[/bold cyan] [bold white]{text}[/bold white] {progress}")
                        else:
                            lines.append(f"  [dim]· {text}[/dim]")

                    display_str = "\n".join(lines)
                    live.update(Panel(display_str, border_style="cyan", padding=(1, 4)), refresh=True)
                    await asyncio.sleep(0.033) # 30 FPS

            startup_done = False
            anim_task = asyncio.create_task(animate_loader())
            
            try:
                # Step 0
                ok = await self.llm_engine.health_check()
                if not ok:
                    startup_failed = True
                    error_msg = "❌ Ollama is not running or model is missing. Run: ollama run qwen2.5:7b"
                    return False
                status_steps[0] = (status_steps[0][0], True)
                current_step_idx += 1
                await asyncio.sleep(0.3) # Artificial pause for UI aesthetics
                    
                # Step 1
                self.knowledge_base = KnowledgeBase()
                if RESET_KB:
                    await asyncio.to_thread(self.knowledge_base.reset)
                await asyncio.to_thread(self.knowledge_base.ingest_directory, DATA_DIR)
                status_steps[1] = (status_steps[1][0], True)
                current_step_idx += 1
                await asyncio.sleep(0.3)
                
                # Step 2
                await self.transcriber.warm_up()
                status_steps[2] = (status_steps[2][0], True)
                current_step_idx += 1
                await asyncio.sleep(0.3)
                
                # Step 3
                await self.speaker.warm_up()
                status_steps[3] = (status_steps[3][0], True)
                current_step_idx += 1
                await asyncio.sleep(0.3)
                
            finally:
                startup_done = True
                await anim_task

        if startup_failed:
            console.print(f"[red]{error_msg}[/red]")
            return False

        console.print(
            Panel(
                "[bold green]✨ Archaiq — Қазақ дауысты AI роботы дайын[/bold green]\n\n"
                "[dim]Сөйлеу үшін [ENTER] басыңыз. Аяқтаған соң қайтадан [ENTER] басыңыз.[/dim]\n"
                "[dim]Шығу үшін Ctrl+C басыңыз.[/dim]",
                border_style="green",
            )
        )
        return True

    # -----------------------------------------------------------------------
    # Main Event Loop
    # -----------------------------------------------------------------------

    async def run(self) -> None:
        """
        The main push-to-talk loop.  Each iteration:
            capture → transcribe → RAG query → LLM stream → TTS
        """
        turn_number = 0

        while True:
            turn_number += 1
            t_turn_start = time.perf_counter()
            timings: dict[str, float] = {}

            console.rule(f"[bold]Turn {turn_number}[/bold]")

            # --- Stage 1: Audio Capture -----------------------------------
            console.print("\n[bold]Press [ENTER] to start recording…[/bold]")
            try:
                input()  # Wait for first ENTER (non-blocking wrapper below)
            except EOFError:
                break

            t0 = time.perf_counter()
            audio = await self.audio_capture.capture()
            timings["capture_s"] = time.perf_counter() - t0

            if audio is None:
                console.print("[yellow]⚠️  No audio detected. Try again.[/yellow]")
                continue

            # --- Stage 2: Transcription -----------------------------------
            t0 = time.perf_counter()
            transcript = await self.transcriber.transcribe(audio)
            timings["asr_s"] = time.perf_counter() - t0

            # Free audio buffer ASAP to save memory
            del audio
            gc.collect()

            if not transcript:
                console.print("[yellow]⚠️  Could not transcribe speech. Try again.[/yellow]")
                continue

            console.print(
                Panel(f"[bold]🎤 Heard:[/bold] {transcript}", border_style="blue")
            )

            # --- Stage 3: RAG Query ---------------------------------------
            t0 = time.perf_counter()
            rag_context = None
            if self.knowledge_base and self.knowledge_base.count() > 0:
                rag_context = self.knowledge_base.query(transcript, n_results=4)
            timings["rag_s"] = time.perf_counter() - t0

            if rag_context:
                logger.debug(f"[Main] RAG context retrieved ({len(rag_context)} chars)")
            else:
                logger.warning("[Main] No RAG context — proceeding with base LLM knowledge")

            # --- Stage 4+5: LLM Streaming + TTS (pipelined) ---------------
            # The key optimisation: TTS starts speaking SENTENCE 1 while
            # the LLM is still generating SENTENCE 2+.
            # This is what makes the robot feel "alive" vs. waiting silently.
            t0 = time.perf_counter()
            sentence_count = 0
            full_response_parts = []

            async for sentence in self.llm_engine.generate_stream(
                transcript, rag_context
            ):
                if not sentence.strip():
                    continue
                full_response_parts.append(sentence)
                sentence_count += 1

                # Speak each sentence as it arrives — don't wait for full response
                await self.speaker.speak(sentence)

            timings["llm_tts_s"] = time.perf_counter() - t0
            timings["turn_total_s"] = time.perf_counter() - t_turn_start

            # --- Latency Report -------------------------------------------
            # self._print_latency_report(timings, sentence_count)

            # Force GC between turns to prevent memory accumulation
            gc.collect()

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _print_latency_report(
        self,
        timings: dict[str, float],
        sentence_count: int,
    ) -> None:
        """Print a per-turn latency breakdown table using Rich."""
        table = Table(title="⏱  Latency Breakdown", show_header=True, header_style="bold cyan")
        table.add_column("Stage", style="cyan", no_wrap=True)
        table.add_column("Time (s)", justify="right")
        table.add_column("Notes", style="dim")

        rows = [
            ("Audio Capture",    timings.get("capture_s", 0),   "sounddevice recording"),
            ("ASR (Whisper)",    timings.get("asr_s", 0),        f"mlx-whisper lang=kk"),
            ("RAG Query",        timings.get("rag_s", 0),        "ChromaDB vector search"),
            ("LLM + TTS",        timings.get("llm_tts_s", 0),   f"{sentence_count} sentences, streamed"),
            ("Total Turn",       timings.get("turn_total_s", 0), "end-to-end"),
        ]
        for stage, t, note in rows:
            color = "green" if t < 2 else "yellow" if t < 5 else "red"
            table.add_row(stage, f"[{color}]{t:.3f}[/{color}]", note)

        console.print(table)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

async def main() -> None:
    pipeline = ArchaiqPipeline()

    ready = await pipeline.startup()
    if not ready:
        logger.critical("Startup failed — exiting.")
        sys.exit(1)

    try:
        await pipeline.run()
    except KeyboardInterrupt:
        console.print("\n\n[bold magenta]👋 Archaiq — Сау болыңыз![/bold magenta]")
        logger.info("Graceful shutdown requested by user.")


if __name__ == "__main__":
    asyncio.run(main())
