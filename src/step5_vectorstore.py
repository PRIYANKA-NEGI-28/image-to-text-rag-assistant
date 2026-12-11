"""Step 5: Vector Store — Persistent ChromaDB storage with cosine similarity."""

from __future__ import annotations

from pathlib import Path

import chromadb
import numpy as np

from src.config import CHROMA_DIR, PIPELINE_COLLECTION_NAME
from src.step3_chunk import TextChunk


class ChromaVectorStore:
    """Manages a ChromaDB collection storing chunk embeddings and metadata."""

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str = PIPELINE_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset_collection(self) -> None:
        """Drop and recreate the collection for a clean fresh indexing run."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[TextChunk], embeddings: np.ndarray) -> int:
        """Store chunks, their embeddings, and page metadata in ChromaDB."""
        self.reset_collection()
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "source_file": c.source_file,
                "page_number": int(c.page_number),
                "chunk_index": int(c.chunk_index),
                "sentence_count": int(c.sentence_count),
                "char_count": len(c.text),
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )
        return self.collection.count()

    def dense_search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        """Run dense vector search in ChromaDB and return cosine similarity results."""
        count = self.collection.count()
        if count == 0:
            return []

        n_results = min(top_k, count)
        res = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        results: list[dict] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            # Chroma cosine distance = 1 - cosine_similarity
            cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "page_number": int(meta["page_number"]),
                    "source_file": str(meta["source_file"]),
                    "dense_score": round(cosine_sim, 4),
                    "dense_rank": rank,
                }
            )
        return results
