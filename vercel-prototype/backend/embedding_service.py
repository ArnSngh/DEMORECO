import os
import re
from threading import Lock
from typing import Any

if os.getenv("VERCEL"):
    os.environ["HF_HOME"] = os.getenv("HF_HOME", "/tmp/huggingface")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd


class EmbeddingError(RuntimeError):
    pass


class EmbeddingModelUnavailable(EmbeddingError):
    pass


class EmbeddingValidationError(EmbeddingError):
    pass


def build_movie_document(movie: dict[str, Any]) -> str:
    parts = []
    for key, label in (
        ("title", "Title"),
        ("genres", "Genres"),
        ("overview", "Overview"),
    ):
        value = movie.get(key)
        if value is None or pd.isna(value):
            continue
        normalized = re.sub(r"\s+", " ", str(value)).strip()
        if normalized:
            parts.append(f"{label}: {normalized}")
    return "\n".join(parts)


def normalize_embedding(embedding, dimension: int) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32)
    if vector.shape != (dimension,):
        raise EmbeddingValidationError(
            f"Embedding must have exactly {dimension} dimensions."
        )
    if not np.isfinite(vector).all():
        raise EmbeddingValidationError("Embedding values must be finite.")

    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0:
        raise EmbeddingValidationError("Embedding cannot be a zero vector.")
    return vector / norm


class SentenceTransformerEmbeddingService:
    def __init__(
        self,
        model_name: str,
        revision: str,
        dimension: int = 384,
        batch_size: int = 32,
        model=None,
    ):
        if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
            raise ValueError(
                "Embedding model revision must be an immutable 40-character commit SHA."
            )
        if dimension != 384:
            raise ValueError("all-MiniLM-L6-v2 embeddings must be 384-dimensional.")
        if batch_size <= 0:
            raise ValueError("Embedding batch size must be positive.")

        self.model_name = model_name
        self.revision = revision
        self.model_id = f"{model_name}@{revision}"
        self.dimension = dimension
        self.batch_size = batch_size
        self._model = model
        self._model_lock = Lock()

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_queries([query])[0]

    def embed_queries(self, queries: list[str]) -> list[np.ndarray]:
        if not queries:
            return []
        normalized_queries = [
            re.sub(r"\s+", " ", query).strip() for query in queries
        ]
        if any(not query for query in normalized_queries):
            raise ValueError("Queries must contain at least one non-whitespace value.")
        return self._encode(normalized_queries)

    def warmup(self) -> None:
        self._load_model()

    def embed_documents(self, documents: list[str]) -> list[np.ndarray]:
        if not documents:
            return []
        normalized_documents = [
            re.sub(r"\s+", " ", document).strip() for document in documents
        ]
        if any(not document for document in normalized_documents):
            raise ValueError("Documents must contain at least one non-whitespace value.")
        return self._encode(normalized_documents)

    def _encode(self, texts: list[str]) -> list[np.ndarray]:
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.shape != (len(texts), self.dimension):
            raise EmbeddingValidationError(
                f"Model returned shape {matrix.shape}; expected "
                f"({len(texts)}, {self.dimension})."
            )
        return [normalize_embedding(vector, self.dimension) for vector in matrix]

    def _load_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as error:
                        raise EmbeddingModelUnavailable(
                            "Sentence Transformers is not installed."
                        ) from error
                    try:
                        self._model = SentenceTransformer(
                            self.model_name,
                            revision=self.revision,
                            device="cpu",
                        )
                    except (OSError, RuntimeError) as error:
                        raise EmbeddingModelUnavailable(
                            "The configured embedding model could not be loaded."
                        ) from error
        return self._model
