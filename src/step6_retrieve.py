"""Step 6: Retrieve — Hybrid Search (BM25 + Dense Vector) with Reciprocal Rank Fusion (RRF).

Returns Top K = 3 chunks combining:
  - Okapi BM25 lexical/keyword ranking
  - ChromaDB dense semantic ranking (all-MiniLM-L6-v2)
  - Reciprocal Rank Fusion: RRF(d) = sum(1 / (k + rank_r(d))), k = 60
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.config import HYBRID_CANDIDATE_POOL, RRF_K, TOP_K
from src.step3_chunk import TextChunk
from src.step4_embed import EmbeddingModel
from src.step5_vectorstore import ChromaVectorStore

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "per", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who", "with",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving codes like WG-PROD-88 and SEC-402."""
    raw_tokens = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) < 2:
            continue
        tokens.append(tok)
        # Also index sub-parts of hyphenated identifiers for flexible matching
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) >= 2 and part not in STOPWORDS:
                    tokens.append(part)
    return tokens


class OkapiBM25:
    """Standard Okapi BM25 implementation (k1=1.5, b=0.75).

    Uses rank_bm25.BM25Okapi if installed; otherwise executes the exact same
    Okapi BM25 formula directly.
    """

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_count = len(corpus)
        self._external = None

        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            self._external = BM25Okapi(corpus, k1=k1, b=b)
            return
        except ImportError:
            pass

        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_lens) / max(self.doc_count, 1)
        self.term_freqs = [Counter(doc) for doc in corpus]

        df: Counter[str] = Counter()
        for tf in self.term_freqs:
            for term in tf:
                df[term] += 1

        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            # Standard Robertson/Sparck Jones IDF with smoothing
            self.idf[term] = math.log(
                (self.doc_count - freq + 0.5) / (freq + 0.5) + 1.0
            )

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        if self._external is not None:
            return [float(x) for x in self._external.get_scores(query_tokens)]

        scores = [0.0] * self.doc_count
        if not query_tokens or self.doc_count == 0:
            return scores

        for idx, tf in enumerate(self.term_freqs):
            dl = self.doc_lens[idx]
            score = 0.0
            for q in query_tokens:
                if q not in tf:
                    continue
                freq = tf[q]
                idf = self.idf.get(q, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
                score += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-9)
            scores[idx] = score
        return scores


@dataclass
class RetrievedChunk:
    """Single retrieved chunk with hybrid/dense ranking diagnostics."""

    chunk_id: str
    text: str
    page_number: int
    source_file: str
    rrf_score: float
    dense_score: float
    bm25_score: float
    dense_rank: int | None
    bm25_rank: int | None


class HybridRetriever:
    """Combines BM25 keyword search + ChromaDB dense search via RRF."""

    def __init__(
        self,
        chunks: list[TextChunk],
        embedder: EmbeddingModel,
        vector_store: ChromaVectorStore,
        rrf_k: int = RRF_K,
    ) -> None:
        self.chunks = chunks
        self.chunk_map = {c.chunk_id: c for c in chunks}
        self.embedder = embedder
        self.vector_store = vector_store
        self.rrf_k = rrf_k

        tokenized_corpus = [tokenize_for_bm25(c.text) for c in chunks]
        self.bm25 = OkapiBM25(tokenized_corpus)

    def _bm25_search(self, query: str, top_k: int) -> list[dict]:
        query_tokens = tokenize_for_bm25(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results: list[dict] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            score = float(scores[idx])
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "page_number": chunk.page_number,
                    "source_file": chunk.source_file,
                    "bm25_score": round(score, 4),
                    "bm25_rank": rank,
                }
            )
        return results

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
        """Run BM25 + Dense retrieval and fuse with Reciprocal Rank Fusion (RRF)."""
        pool = max(HYBRID_CANDIDATE_POOL, top_k * 3, len(self.chunks))
        pool = min(pool, len(self.chunks))

        query_vec = self.embedder.embed_query(query)
        dense_hits = self.vector_store.dense_search(query_vec, top_k=pool)
        bm25_hits = self._bm25_search(query, top_k=pool)

        dense_by_id = {h["chunk_id"]: h for h in dense_hits}
        bm25_by_id = {h["chunk_id"]: h for h in bm25_hits}
        all_ids = list(dict.fromkeys(list(dense_by_id.keys()) + list(bm25_by_id.keys())))

        fused: list[RetrievedChunk] = []
        for cid in all_ids:
            d_hit = dense_by_id.get(cid)
            b_hit = bm25_by_id.get(cid)

            rrf = 0.0
            if d_hit is not None:
                rrf += 1.0 / (self.rrf_k + d_hit["dense_rank"])
            if b_hit is not None:
                rrf += 1.0 / (self.rrf_k + b_hit["bm25_rank"])

            chunk = self.chunk_map[cid]
            fused.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=chunk.text,
                    page_number=chunk.page_number,
                    source_file=chunk.source_file,
                    rrf_score=round(rrf, 6),
                    dense_score=d_hit["dense_score"] if d_hit else 0.0,
                    bm25_score=b_hit["bm25_score"] if b_hit else 0.0,
                    dense_rank=d_hit["dense_rank"] if d_hit else None,
                    bm25_rank=b_hit["bm25_rank"] if b_hit else None,
                )
            )

        fused.sort(key=lambda r: (r.rrf_score, r.dense_score, r.bm25_score), reverse=True)
        return fused[:top_k]


class DenseOnlyRetriever:
    """Plain Top-K dense vector retriever used for Naive RAG (System A) in Step 8."""

    def __init__(
        self,
        embedder: EmbeddingModel,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
        query_vec = self.embedder.embed_query(query)
        hits = self.vector_store.dense_search(query_vec, top_k=top_k)
        return [
            RetrievedChunk(
                chunk_id=h["chunk_id"],
                text=h["text"],
                page_number=h["page_number"],
                source_file=h["source_file"],
                rrf_score=h["dense_score"],
                dense_score=h["dense_score"],
                bm25_score=0.0,
                dense_rank=h["dense_rank"],
                bm25_rank=None,
            )
            for h in hits
        ]
