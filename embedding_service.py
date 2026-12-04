import re
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd


class EmbeddingError(RuntimeError):
    pass


class EmbeddingModelUnavailable(EmbeddingError):
    pass


class EmbeddingValidationError(EmbeddingError):
    pass


class _OnnxSentenceEncoder:
    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        dimension: int,
        max_sequence_length: int = 256,
    ):
        import onnxruntime
        from tokenizers import Tokenizer

        self.dimension = dimension
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            raise EmbeddingModelUnavailable(
                "The configured embedding tokenizer has no padding token."
            )
        self.tokenizer.enable_truncation(max_length=max_sequence_length)
        self.tokenizer.enable_padding(
            direction="right",
            pad_id=pad_id,
            pad_type_id=0,
            pad_token="[PAD]",
        )

        session_options = onnxruntime.SessionOptions()
        session_options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        self.session = onnxruntime.InferenceSession(
            model_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"}.issubset(self.input_names):
            raise EmbeddingModelUnavailable(
                "The configured ONNX model has unsupported inputs."
            )

    def encode(self, texts, batch_size=32, **_kwargs):
        batches = [
            texts[start : start + batch_size]
            for start in range(0, len(texts), batch_size)
        ]
        return np.concatenate(
            [self._encode_batch(batch) for batch in batches],
            axis=0,
        )

    def _encode_batch(self, texts):
        encodings = self.tokenizer.encode_batch(texts, add_special_tokens=True)
        input_ids = np.asarray([item.ids for item in encodings], dtype=np.int64)
        attention_mask = np.asarray(
            [item.attention_mask for item in encodings], dtype=np.int64
        )
        token_type_ids = np.asarray(
            [item.type_ids for item in encodings], dtype=np.int64
        )
        available_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        missing_inputs = self.input_names.difference(available_inputs)
        if missing_inputs:
            raise EmbeddingModelUnavailable(
                "The configured ONNX model requires unsupported tokenizer inputs."
            )

        outputs = self.session.run(
            None,
            {name: available_inputs[name] for name in self.input_names},
        )
        token_embeddings = np.asarray(outputs[0], dtype=np.float32)
        expected_shape = (len(texts), input_ids.shape[1], self.dimension)
        if token_embeddings.shape != expected_shape:
            raise EmbeddingValidationError(
                f"ONNX model returned shape {token_embeddings.shape}; expected "
                f"{expected_shape}."
            )

        mask = attention_mask.astype(np.float32)[..., np.newaxis]
        summed = np.sum(token_embeddings * mask, axis=1)
        counts = np.maximum(np.sum(mask, axis=1), 1.0)
        return summed / counts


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
                    self._model = self._create_model()
        return self._model

    def _create_model(self):
        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import (
                EntryNotFoundError,
                HfHubHTTPError,
                RevisionResolutionError,
                XetDownloadError,
            )
        except ImportError as error:
            raise EmbeddingModelUnavailable(
                "Hugging Face Hub is not installed."
            ) from error

        try:
            model_path = hf_hub_download(
                repo_id=self.model_name,
                filename="onnx/model.onnx",
                revision=self.revision,
            )
            tokenizer_path = hf_hub_download(
                repo_id=self.model_name,
                filename="tokenizer.json",
                revision=self.revision,
            )
            return _OnnxSentenceEncoder(
                model_path=model_path,
                tokenizer_path=tokenizer_path,
                dimension=self.dimension,
            )
        except ImportError as error:
            raise EmbeddingModelUnavailable(
                "The ONNX embedding runtime is not installed."
            ) from error
        except (
            EntryNotFoundError,
            HfHubHTTPError,
            OSError,
            RevisionResolutionError,
            RuntimeError,
            XetDownloadError,
        ) as error:
            raise EmbeddingModelUnavailable(
                "The configured embedding model could not be loaded."
            ) from error
