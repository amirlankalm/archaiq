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

# --- Project modules ---
from audio_capture import AudioCapture
from knowledge_base import KnowledgeBase
from llm_engine import LLMEngine
from speaker import MacSpeaker, Speaker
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
        self.speaker: Speaker = MacSpeaker()

    # -----------------------------------------------------------------------
    # Startup
    # -----------------------------------------------------------------------

    async def startup(self) -> bool:
        """
        Initialise all subsystems with a clean, animated loading orb.
        Returns False if any critical check fails.
        """
        colors = ["#ff7eb3", "#ff758c", "#ff7eb3", "#ff9ca7", "#ffc3a0", "#ffafbd"]
        start_t = time.time()
        
        status_text = "Жүйе іске қосылуда..."
        startup_failed = False
        error_msg = ""
        
        with Live(auto_refresh=False, transient=True) as live:
            # We spin up a background task to drive the animation so we can await the actual loading tasks.
            async def animate_loader():
                nonlocal status_text
                while not startup_done:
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
                    display_str = f"[{color}]{output}[/{color}]\n\n[bold white]{status_text}[/bold white]"
                    live.update(Align.center(display_str), refresh=True)
                    await asyncio.sleep(0.05)

            startup_done = False
            anim_task = asyncio.create_task(animate_loader())
            
            try:
                # 1. Ollama health check
                status_text = "Ollama моделі тексерілуде (qwen2.5:7b)..."
                ok = await self.llm_engine.health_check()
                if not ok:
                    startup_failed = True
                    error_msg = "❌ Ollama is not running or model is missing. Run: ollama run qwen2.5:7b"
                    return False
                    
                # 2. RAG Knowledge base
                status_text = "Білiм қоры жүктелуде (RAG)..."
                # To avoid blocking the event loop and freezing the animation, run KB setup in a thread:
                self.knowledge_base = KnowledgeBase()
                if RESET_KB:
                    await asyncio.to_thread(self.knowledge_base.reset)
                await asyncio.to_thread(self.knowledge_base.ingest_directory, DATA_DIR)
                
                # 3. Whisper ASR
                status_text = "Дауыс тану жүйесі қосылуда (Whisper)..."
                await self.transcriber.warm_up()
                
                # 4. TTS Speaker
                status_text = "Сөйлеу жүйесі бапталуда (TTS)..."
                await self.speaker.warm_up()
                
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
