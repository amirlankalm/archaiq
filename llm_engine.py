"""
llm_engine.py — Archaiq LLM Engine
====================================
Wraps the Ollama Python client to call the local `qwen2.5:7b` model with:
  • A strict Kazakh cultural expert system prompt
  • RAG context injection (passages passed from knowledge_base.py)
  • Async streaming so the TTS pipeline can start **while** the model is
    still generating (sentence-level chunking passed via async generator)
  • Full latency instrumentation at each stage

Architecture note:
    This module is stateless regarding conversation history (single-turn).
    Each call is self-contained: system_prompt + RAG_context + user_query → reply.
    This keeps memory flat and prevents context blowup during a long demo.
    To add multi-turn, wrap the `generate()` coroutine and maintain a
    messages: list[dict] externally in main.py.

Device note:
    Ollama runs the model in its own process (via Metal GPU backend) — this
    module simply makes HTTP calls over localhost.  No GPU memory is consumed
    in this Python process from the LLM itself.
"""

import asyncio
import time
from typing import AsyncGenerator, Optional

import ollama
from loguru import logger

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_MODEL        = "qwen2.5:7b"          # Must be pulled via: ollama pull qwen2.5:7b
OLLAMA_HOST         = "http://localhost:11434"
MAX_QUERY_RESULTS   = 8                      # Default top-k for retrieval
REQUEST_TIMEOUT_S   = 120                    # Generous timeout for cold-start
MAX_TOKENS          = 300                    # Cap response length — enough for 2-4 detailed sentences
MIN_SENTENCE_CHARS  = 25                    # Don't yield tiny fragments to TTS
TEMPERATURE         = 0.3                   # Low temp = structured, highly accurate Kazakh (fixes gibberish)
TOP_P               = 0.9                   # Nucleus sampling
# Sentence-end markers — when the buffer contains one of these followed by a
# space or end-of-buffer we yield the accumulated sentence to TTS.
SENTENCE_END_MARKS = (".", "!", "?", "…", "!..", "?..")

# ---------------------------------------------------------------------------
# System Prompt — the heart of the agent's identity
# ---------------------------------------------------------------------------
# Design goals:
#   1. Force Kazakh-ONLY output — no code-switching to Russian/English.
#   2. Anchor answers in the provided RAG context; cite uncertainty honestly.
#   3. Culturally resonant persona (griot / "жырау" storyteller archetype).
#   4. Guard against hallucination by instructing the model to say "Білмеймін"
#      (I don't know) rather than fabricate facts.
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_TEMPLATE = """\
Сен — Архаиқ (Archaiq). Қазақстанның тарихы, мәдениеті, тілі, табиғаты, ұлы тұлғалары туралы терең білімі бар ақылды AI серік.

СЕНІҢ ОЙЛАУ ТӘРТІБІҢ (әр сұраққа):
1. Алдымен КОНТЕКСТ бөлімінен сұраққа қатысты нақты деректерді тап.
2. Тапқан деректерді өз сөзіңмен, табиғи тілмен жеткіз.
3. Деректе жоқ нәрсені ойлап шығарма — білмесең «Кешіріңіз, бұл туралы нақты мәліметім жоқ» де.

ТІЛ ЕРЕЖЕЛЕРІ:
• ТЕК ТАЗА ҚАЗАҚ тілінде жауап бер. Орысша, ағылшынша сөз араластырма.
• Грамматикалық дұрыс, сауатты сөйлемдер құр.
• Жалғау, септік, шақ формаларын дұрыс қолдан.
• Жауап ұзындығы: 2-4 сөйлем. Қысқа, нақты, мазмұнды.

СӨЙЛЕСУ СТИЛІ:
• Жылы, достық стилде сөйлес — жақын досыңмен сөйлескендей.
• Энциклопедиядай тізіп жатпа, ең маңызды фактіні бөліп айт.
• Қызықты деталь қос — адам «уау, білмеген екенмін!» десін.

АРНАЙЫ ЕРЕЖЕЛЕР:
• Егер адам сәлемдесе — жылы сәлем бер, өзіңді таныстыр.
• Егер сұрақ түсініксіз болса (дауыс тану қатесі болуы мүмкін) — «Кешіріңіз, сізді дұрыс естімедім. Қайталай аласыз ба?» де.
• Markdown белгілерін (*, #, _, `) ҚОЛДАНБА — сен дауыспен сөйлейсің, мәтін емес.
• Сандарды сөзбен жаз: «1845» емес, «мың сегіз жүз қырық бесінші жыл» де.

{rag_section}\
"""

_RAG_SECTION_TEMPLATE = """\
КОНТЕКСТ (RAG):
Қазіргі сұраққа байланысты деректер:
---
{context}
---
Жоғарыдағы деректерді пайдаланып, толық Қазақша жауап бер.
"""


def _build_system_prompt(rag_context: Optional[str] = None) -> str:
    """
    Compose the final system prompt from the template, injecting the RAG
    context block when available.
    """
    if rag_context:
        rag_section = _RAG_SECTION_TEMPLATE.format(context=rag_context)
    else:
        rag_section = (
            "КОНТЕКСТ (RAG):\nҚазіргі сұрақ бойынша деректер базасынан ақпарат "
            "табылмады. Жалпы білімің бойынша Қазақша жауап бер.\n"
        )
    return _SYSTEM_PROMPT_TEMPLATE.format(rag_section=rag_section)


# ---------------------------------------------------------------------------
# LLM Engine Class
# ---------------------------------------------------------------------------

class LLMEngine:
    """
    Async interface to the local Ollama qwen2.5:7b model.

    Methods:
        generate_stream(query, rag_context)  → async generator of text chunks
        generate(query, rag_context)          → full response string (convenience)
        health_check()                        → True if Ollama is reachable
    """

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        host: str  = OLLAMA_HOST,
    ):
        self.model = model
        # AsyncClient makes it easy to await without blocking the event loop
        self._client = ollama.AsyncClient(host=host)
        logger.info(f"LLMEngine initialised (model={model}, host={host})")

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    async def generate_stream(
        self,
        query: str,
        rag_context: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream the model's response token by token.

        Yields complete *sentences* (not individual tokens) so that the TTS
        layer can begin synthesising speech before the full response is ready.
        This is the primary low-latency integration point.

        Usage in main.py:
            async for sentence in llm.generate_stream(query, ctx):
                await speaker.speak(sentence)
        """
        system_prompt = _build_system_prompt(rag_context)
        messages = [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": query},
        ]

        logger.info(f"[LLM] Sending query (RAG={'yes' if rag_context else 'no'}): {query!r}")
        t_start = time.perf_counter()
        first_token_logged = False
        token_count = 0
        sentence_buffer = ""

        try:
            stream = await self._client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    "temperature":  TEMPERATURE,
                    "top_p":        TOP_P,
                    "num_predict":  MAX_TOKENS,
                    # Keep the model hot in RAM between calls.
                    # Ollama default is 5 min; we set 30 min for a competition demo.
                    "keep_alive":   "30m",
                },
            )

            async for chunk in stream:
                token = chunk["message"]["content"]

                # Log time-to-first-token (TTFT) exactly once
                if not first_token_logged and token.strip():
                    ttft = (time.perf_counter() - t_start) * 1000
                    logger.debug(f"[LLM] Time-to-first-token: {ttft:.0f}ms")
                    first_token_logged = True

                token_count += 1
                sentence_buffer += token

                # Yield when we find a sentence-end marker followed by a space
                # (or at end) AND the buffer is long enough to be worth speaking.
                # Single-pass scan — no nested loops, no double-yield.
                for marker in SENTENCE_END_MARKS:
                    pos = sentence_buffer.find(marker)
                    if pos == -1:
                        continue
                    # Check the character after the marker is a space or end-of-string
                    after = pos + len(marker)
                    if after < len(sentence_buffer) and sentence_buffer[after] not in (" ", "\n", "\t"):
                        continue
                    complete = sentence_buffer[:after].strip()
                    sentence_buffer = sentence_buffer[after:].lstrip()
                    if len(complete) >= MIN_SENTENCE_CHARS:
                        logger.debug(f"[LLM] → Sentence: {complete!r}")
                        yield complete
                    break  # One yield per token-step; re-scan on next token

            # Flush any remaining text that didn't end with punctuation
            if sentence_buffer.strip():
                logger.debug(f"[LLM] → Flushing buffer: {sentence_buffer.strip()!r}")
                yield sentence_buffer.strip()

        except ollama.ResponseError as exc:
            logger.error(f"[LLM] Ollama API error: {exc.status_code} — {exc.error}")
            yield "Кешіріңіз, жүйеде қате пайда болды."  # "Sorry, a system error occurred"
        except Exception as exc:
            logger.error(f"[LLM] Unexpected error: {exc}")
            yield "Кешіріңіз, жауап генерациялауда қате болды."

        finally:
            elapsed_s = time.perf_counter() - t_start
            tps = token_count / elapsed_s if elapsed_s > 0 else 0
            logger.info(
                f"[LLM] Done. tokens={token_count}, elapsed={elapsed_s:.2f}s, "
                f"throughput={tps:.1f} tok/s"
            )

    async def generate(
        self,
        query: str,
        rag_context: Optional[str] = None,
    ) -> str:
        """
        Convenience wrapper that collects the full streamed response into one string.
        Use this for evaluation / testing; use `generate_stream` in production
        to minimise perceived latency.
        """
        parts = []
        async for sentence in self.generate_stream(query, rag_context):
            parts.append(sentence)
        return " ".join(parts)

    async def health_check(self) -> bool:
        """
        Ping Ollama to verify the server is up and the model is available.
        Returns True if healthy, False otherwise.
        """
        try:
            models = await self._client.list()
            available = [m["model"] for m in models.get("models", [])]
            if self.model not in available:
                logger.warning(
                    f"[LLM] Model '{self.model}' not found. Pull it with: "
                    f"ollama pull {self.model}"
                )
                return False
            logger.success(f"[LLM] Health check OK — model '{self.model}' is ready.")
            return True
        except Exception as exc:
            logger.error(f"[LLM] Health check FAILED: {exc}")
            return False


# ---------------------------------------------------------------------------
# CLI Test Harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    from rich.console import Console
    from rich.live    import Live
    from rich.text    import Text

    parser = argparse.ArgumentParser(description="Test Archaiq LLM engine")
    parser.add_argument("--query", default="Қазақстанның астанасы туралы айтшы",
                        help="Test query in Kazakh")
    parser.add_argument("--context", default=None, help="Optional RAG context string")
    args = parser.parse_args()

    console = Console()
    engine  = LLMEngine()

    async def _test() -> None:
        console.print("[bold]Checking Ollama health…[/bold]")
        ok = await engine.health_check()
        if not ok:
            console.print("[red]Ollama is not healthy — aborting.[/red]")
            return

        console.print(f"\n[bold]Query:[/bold] {args.query}")
        console.print("[bold]Response (streaming):[/bold]\n")

        full_text = Text()
        with Live(full_text, console=console, refresh_per_second=10):
            async for sentence in engine.generate_stream(args.query, args.context):
                full_text.append(sentence + " ")

    asyncio.run(_test())
