"""
knowledge_base.py — Archaiq RAG Knowledge Base
================================================
Handles ingestion and retrieval of local Kazakh cultural / historical documents.

Design decisions:
  • ChromaDB is used in *embedded* (in-process) mode — zero network overhead,
    collection persisted on disk under ./chroma_db/.
  • sentence-transformers model 'paraphrase-multilingual-MiniLM-L12-v2'
    (~420 MB, runs on MPS via PyTorch) produces 384-dim embeddings that
    generalise well across Kazakh, Russian, and English mixed text.
  • Chunking is done at the sentence level (≈200 tokens) so that short
    conversational queries can still hit relevant passages.
  • Memory guard: the embedding model is loaded once at module import and
    kept resident; ChromaDB collection objects are lightweight handles.

Usage:
    kb = KnowledgeBase()
    kb.ingest_directory("./data/kazakh_culture/")
    results = kb.query("Қазақстанның тарихы туралы айт", n_results=3)
"""

import os
import re
import time
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from loguru import logger
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CHROMA_DB_PATH      = "./chroma_db"          # Persistent ChromaDB on-disk dir
COLLECTION_NAME     = "kazakh_knowledge"     # Unique collection identifier
EMBEDDING_MODEL     = "paraphrase-multilingual-MiniLM-L12-v2"  # ~420 MB
CHUNK_SIZE_CHARS    = 800                    # Target chars per chunk
CHUNK_OVERLAP_CHARS = 100                    # Char overlap between consecutive chunks
MAX_QUERY_RESULTS   = 5                      # Default top-k for retrieval

console = Console()


# ---------------------------------------------------------------------------
# Chunking Utilities
# ---------------------------------------------------------------------------

def _split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split *text* into overlapping windows of ~chunk_size characters.

    Strategy:
      1. Hard-split on paragraph boundaries (double newline) first.
      2. If a paragraph is still longer than chunk_size, slide a window
         across it with the specified overlap.

    This produces chunks that respect natural topic boundaries while keeping
    each chunk small enough to embed cheaply.
    """
    paragraphs = re.split(r"\n{2,}", text.strip())
    chunks: list[str] = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            # Sliding window over long paragraphs
            start = 0
            while start < len(para):
                end = min(start + chunk_size, len(para))
                chunks.append(para[start:end])
                start += chunk_size - overlap

    return [c for c in chunks if len(c) > 20]  # Filter trivially short chunks


# ---------------------------------------------------------------------------
# KnowledgeBase Class
# ---------------------------------------------------------------------------

class KnowledgeBase:
    """
    Manages loading, embedding, persisting, and querying of cultural context.

    Lifecycle:
        kb = KnowledgeBase()          # Loads model + connects ChromaDB
        kb.ingest_directory(path)     # Parse & embed all .txt / .pdf files
        ctx = kb.query(user_text)     # Return formatted context string for LLM
    """

    def __init__(self, db_path: str = CHROMA_DB_PATH):
        logger.info("Initializing KnowledgeBase…")
        self._load_embedding_model()
        self._init_chroma(db_path)
        logger.success("KnowledgeBase ready.")

    # -----------------------------------------------------------------------
    # Initialization Helpers
    # -----------------------------------------------------------------------

    def _load_embedding_model(self) -> None:
        """
        Load the multilingual sentence-transformer onto MPS (Apple GPU core)
        if available, otherwise fall back to CPU.
        """
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Loading embedding model '{EMBEDDING_MODEL}' on device='{device}'…")

        t0 = time.time()
        self._embedder = SentenceTransformer(EMBEDDING_MODEL, device=device)
        logger.info(f"Embedding model loaded in {time.time() - t0:.1f}s")

    def _init_chroma(self, db_path: str) -> None:
        """
        Connect to a persistent ChromaDB instance.  If the collection already
        exists (e.g. from a previous run), we reuse it — no re-embedding needed.
        """
        self._chroma_client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False),  # No phone-home
        )

        # get_or_create: idempotent — safe to call on every startup
        self._collection = self._chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # Cosine similarity for text
        )
        count = self._collection.count()
        logger.info(f"ChromaDB collection '{COLLECTION_NAME}' has {count} existing chunks.")

    # -----------------------------------------------------------------------
    # Ingestion
    # -----------------------------------------------------------------------

    def ingest_directory(self, data_dir: str) -> int:
        """
        Read all .txt and .pdf files under *data_dir*, chunk, embed, and
        upsert into ChromaDB.  Already-present chunks (same doc ID) are
        skipped to avoid duplicates.

        Returns the number of *new* chunks added.
        """
        data_path = Path(data_dir)
        if not data_path.is_dir():
            logger.warning(f"Data directory not found: {data_dir} — skipping ingestion.")
            return 0

        files = list(data_path.rglob("*.txt")) + list(data_path.rglob("*.pdf"))
        if not files:
            logger.warning(f"No .txt or .pdf files found in {data_dir}")
            return 0

        logger.info(f"Found {len(files)} files. Ingesting…")
        total_added = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
            console=console,
        ) as progress:
            task = progress.add_task("Embedding documents…", total=len(files))

            for file_path in files:
                added = self._ingest_file(file_path)
                total_added += added
                progress.advance(task)
                logger.debug(f"  {file_path.name}: +{added} chunks")

        logger.success(f"Ingestion complete. Added {total_added} new chunks.")
        return total_added

    def _ingest_file(self, file_path: Path) -> int:
        """Parse one file and upsert its chunks.  Returns count of new chunks."""
        try:
            text = self._read_file(file_path)
        except Exception as exc:
            logger.error(f"Failed to read {file_path}: {exc}")
            return 0

        if not text.strip():
            return 0

        chunks = _split_into_chunks(text, CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS)

        # Build stable IDs: "<filename>_chunk_<index>"
        ids       = [f"{file_path.stem}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": file_path.name, "chunk_index": i} for i in range(len(chunks))]

        # Check which IDs are already in the collection to avoid re-embedding
        existing = set(self._collection.get(ids=ids)["ids"])
        new_ids      = [id_ for id_ in ids if id_ not in existing]
        new_chunks   = [chunks[ids.index(id_)] for id_ in new_ids]
        new_metadata = [metadatas[ids.index(id_)] for id_ in new_ids]

        if not new_ids:
            return 0  # Nothing new to embed

        # Batch embed — sentence-transformers handles variable batch sizes
        embeddings = self._embedder.encode(
            new_chunks,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,  # L2-norm for cosine similarity
        ).tolist()

        self._collection.upsert(
            ids=new_ids,
            documents=new_chunks,
            embeddings=embeddings,
            metadatas=new_metadata,
        )
        return len(new_ids)

    @staticmethod
    def _read_file(file_path: Path) -> str:
        """Dispatch to plain-text or PDF reader based on extension."""
        suffix = file_path.suffix.lower()
        if suffix == ".txt":
            return file_path.read_text(encoding="utf-8", errors="replace")
        elif suffix == ".pdf":
            return KnowledgeBase._read_pdf(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

    @staticmethod
    def _read_pdf(file_path: Path) -> str:
        """Extract text from a PDF using pypdf (no native deps)."""
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        pages  = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n\n".join(pages)

    # -----------------------------------------------------------------------
    # Querying
    # -----------------------------------------------------------------------

    def query(
        self,
        query_text: str,
        n_results: int = MAX_QUERY_RESULTS,
    ) -> Optional[str]:
        """
        Embed *query_text* and return the top-k most relevant passages as a
        single formatted string ready to be injected into the LLM prompt.

        Returns None if the collection is empty.
        """
        if self._collection.count() == 0:
            logger.warning("Knowledge base is empty — no RAG context available.")
            return None

        t0 = time.perf_counter()

        # Embed the query with the same model used at ingestion time
        query_embedding = self._embedder.encode(
            query_text,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(f"[RAG] Vector search completed in {elapsed_ms:.1f}ms")

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        if not documents:
            return None

        # Format context block — numbered for LLM readability
        context_parts = []
        for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), start=1):
            source   = meta.get("source", "unknown")
            relevance = 1.0 - dist  # Convert cosine distance → similarity
            context_parts.append(
                f"[{i}] (source: {source}, relevance: {relevance:.2f})\n{doc}"
            )

        context_str = "\n\n---\n\n".join(context_parts)
        logger.debug(
            f"[RAG] Retrieved {len(documents)} passages (best relevance: "
            f"{1.0 - distances[0]:.2f})"
        )
        return context_str

    # -----------------------------------------------------------------------
    # Maintenance
    # -----------------------------------------------------------------------

    def count(self) -> int:
        """Return total number of chunks stored in the collection."""
        return self._collection.count()

    def reset(self) -> None:
        """
        Nuke and recreate the collection — call ONLY during development/testing.
        This wipes all previously embedded documents!
        """
        logger.warning("Resetting knowledge base — all chunks will be deleted!")
        self._chroma_client.delete_collection(COLLECTION_NAME)
        self._collection = self._chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Knowledge base reset complete.")


# ---------------------------------------------------------------------------
# CLI Test Harness (run this file directly to verify the KB works)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test the Archaiq knowledge base")
    parser.add_argument("--data",  default="./data", help="Path to data directory")
    parser.add_argument("--query", default="Қазақстанның тарихы туралы айт",
                        help="Test query (Kazakh text)")
    parser.add_argument("--reset", action="store_true", help="Wipe collection before ingesting")
    args = parser.parse_args()

    kb = KnowledgeBase()

    if args.reset:
        kb.reset()

    kb.ingest_directory(args.data)
    console.print(f"\n[bold]Total chunks:[/bold] {kb.count()}")

    console.print(f"\n[bold]Query:[/bold] {args.query}")
    ctx = kb.query(args.query)
    if ctx:
        console.print("\n[green]Retrieved context:[/green]")
        console.print(ctx)
    else:
        console.print("[yellow]No context retrieved (empty collection?).[/yellow]")
