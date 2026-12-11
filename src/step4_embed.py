"""Step 4: Embed — Sentence Transformers using all-MiniLM-L6-v2."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME


class EmbeddingModel:
    """Wrapper around SentenceTransformers all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        try:
            # Prefer local cache first so offline runs work instantaneously
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)
        self.embedding_dim = int(self.model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into an L2-normalized vector."""
        return self.embed_texts([query])[0]
