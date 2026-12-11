"""Step 3: Chunk — Semantic Chunking using sentence embeddings.

Splits each cleaned page into sentences, embeds each sentence with
all-MiniLM-L6-v2, computes cosine similarity between adjacent sentences,
and creates chunk boundaries at semantic similarity drops while preserving
page_number and source_file metadata.

Also provides a naive fixed-size chunker for Step 8 (Naive RAG baseline).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from src.config import (
    SEMANTIC_MAX_CHARS,
    SEMANTIC_MIN_SENTENCES,
    SEMANTIC_SIM_MAX_THRESHOLD,
    SEMANTIC_SIM_MIN_THRESHOLD,
    SEMANTIC_SIM_PERCENTILE,
)
from src.step1_ocr import PageDocument
from src.step2_clean import CleanedPage
from src.step4_embed import EmbeddingModel


@dataclass
class TextChunk:
    """Represents a single chunk with page-level provenance."""

    chunk_id: str
    source_file: str
    page_number: int
    chunk_index: int
    text: str
    sentence_count: int = 1


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting headings and abbreviations."""
    sentences: list[str] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        # Protect common abbreviations (Inc., Dr., e.g., i.e., v4.2) from splitting
        protected = re.sub(r"\b(Inc|Ltd|Dr|Mr|Ms|Mrs|Jr|Sr|vs|e\.g|i\.e)\.", r"\1<DOT>", block)
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
        parts = re.split(r"(?<=[.!?])\s+", protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            if restored:
                sentences.append(restored)
    return sentences


def semantic_chunk_pages(
    cleaned_pages: list[CleanedPage],
    embedder: EmbeddingModel,
    min_sentences: int = SEMANTIC_MIN_SENTENCES,
    max_chars: int = SEMANTIC_MAX_CHARS,
) -> tuple[list[TextChunk], dict[str, float]]:
    """Run Step 3 semantic chunking across all cleaned pages."""
    chunks: list[TextChunk] = []
    all_similarities: list[float] = []
    chunk_counter = 0

    for page in cleaned_pages:
        sentences = split_into_sentences(page.clean_text)
        if not sentences:
            continue

        if len(sentences) <= min_sentences:
            chunk_counter += 1
            chunks.append(
                TextChunk(
                    chunk_id=f"p{page.page_number}_c{chunk_counter}",
                    source_file=page.source_file,
                    page_number=page.page_number,
                    chunk_index=chunk_counter,
                    text=" ".join(sentences),
                    sentence_count=len(sentences),
                )
            )
            continue

        # Embed every sentence with all-MiniLM-L6-v2 (L2-normalized)
        sent_embeddings = embedder.embed_texts(sentences)
        # Adjacent cosine similarities
        sims = [
            float(np.dot(sent_embeddings[i], sent_embeddings[i + 1]))
            for i in range(len(sentences) - 1)
        ]
        all_similarities.extend(sims)

        # Adaptive semantic breakpoint threshold
        raw_thresh = float(np.percentile(sims, SEMANTIC_SIM_PERCENTILE))
        threshold = max(
            SEMANTIC_SIM_MIN_THRESHOLD,
            min(SEMANTIC_SIM_MAX_THRESHOLD, raw_thresh),
        )

        current_group: list[str] = [sentences[0]]
        for idx in range(1, len(sentences)):
            sim_with_prev = sims[idx - 1]
            candidate_text = " ".join(current_group + [sentences[idx]])

            semantic_break = (
                sim_with_prev < threshold and len(current_group) >= min_sentences
            )
            length_break = len(candidate_text) > max_chars and len(current_group) >= 1

            if semantic_break or length_break:
                chunk_counter += 1
                chunks.append(
                    TextChunk(
                        chunk_id=f"p{page.page_number}_c{chunk_counter}",
                        source_file=page.source_file,
                        page_number=page.page_number,
                        chunk_index=chunk_counter,
                        text=" ".join(current_group),
                        sentence_count=len(current_group),
                    )
                )
                current_group = [sentences[idx]]
            else:
                current_group.append(sentences[idx])

        if current_group:
            chunk_counter += 1
            chunks.append(
                TextChunk(
                    chunk_id=f"p{page.page_number}_c{chunk_counter}",
                    source_file=page.source_file,
                    page_number=page.page_number,
                    chunk_index=chunk_counter,
                    text=" ".join(current_group),
                    sentence_count=len(current_group),
                )
            )

    stats = {
        "total_chunks": len(chunks),
        "avg_chunk_chars": round(sum(len(c.text) for c in chunks) / max(len(chunks), 1), 1),
        "avg_adjacent_similarity": round(
            float(np.mean(all_similarities)) if all_similarities else 1.0, 4
        ),
    }
    return chunks, stats


def naive_fixed_chunk_pages(
    raw_pages: list[PageDocument],
    chunk_size: int = 450,
    overlap: int = 50,
) -> list[TextChunk]:
    """Fixed-size character chunking over raw OCR text for Naive RAG baseline."""
    chunks: list[TextChunk] = []
    counter = 0
    step = max(1, chunk_size - overlap)

    for page in raw_pages:
        text = page.raw_text.strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                counter += 1
                chunks.append(
                    TextChunk(
                        chunk_id=f"naive_p{page.page_number}_c{counter}",
                        source_file=page.source_file,
                        page_number=page.page_number,
                        chunk_index=counter,
                        text=piece,
                        sentence_count=1,
                    )
                )
            if start + chunk_size >= len(text):
                break
            start += step

    return chunks
