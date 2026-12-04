from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from embedding_service import (
    EmbeddingValidationError,
    SentenceTransformerEmbeddingService,
    _OnnxSentenceEncoder,
    build_movie_document,
    normalize_embedding,
)
from evaluation.metrics import evaluate_retrievers, retrieval_metrics
from hybrid_recommendation_service import HybridRecommendationService
from movie_repository import PostgresMovieEmbeddingRepository, RepositoryError
from recommendation_service import RecommendationService
from scripts.ingest_movie_embeddings import ingest_batch, normalize_movie_records
from semantic_search_service import SemanticSearchService


MODEL_ID = "test-model@revision"


class FakeModel:
    def __init__(self, vectors=None):
        self.vectors = vectors
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        if self.vectors is not None:
            return self.vectors
        return np.tile(np.array([[3.0, 4.0] + [0.0] * 382]), (len(texts), 1))


class FakeEncoder:
    model_id = MODEL_ID

    def __init__(self):
        self.calls = []

    def embed_query(self, query):
        self.calls.append(query)
        return np.array([1.0] + [0.0] * 383, dtype=np.float32)

    def embed_documents(self, documents):
        self.calls.append(list(documents))
        return [
            np.array([1.0] + [0.0] * 383, dtype=np.float32)
            for _ in documents
        ]


def test_movie_document_uses_available_metadata_and_ignores_missing_fields():
    document = build_movie_document(
        {"title": "  Dune  ", "genres": None, "overview": "A desert\nplanet."}
    )

    assert document == "Title: Dune\nOverview: A desert planet."
    assert build_movie_document({"title": None, "genres": np.nan}) == ""


def test_embedding_service_normalizes_documents_and_queries_with_same_model():
    model = FakeModel()
    service = SentenceTransformerEmbeddingService(
        "test-model",
        "a" * 40,
        model=model,
    )

    document_vector = service.embed_documents(["movie facts"])[0]
    query_vector = service.embed_query("movie query")

    assert np.linalg.norm(document_vector) == pytest.approx(1.0)
    assert np.linalg.norm(query_vector) == pytest.approx(1.0)
    assert [call[0] for call in model.calls] == [["movie facts"], ["movie query"]]
    assert all(call[1]["normalize_embeddings"] is False for call in model.calls)
    assert service.model_id == f"test-model@{'a' * 40}"


@pytest.mark.parametrize(
    "vector",
    [
        np.zeros(384),
        np.full(384, np.nan),
        np.ones(383),
    ],
)
def test_embedding_validation_rejects_zero_nonfinite_and_wrong_dimensions(vector):
    with pytest.raises(EmbeddingValidationError):
        normalize_embedding(vector, 384)


def test_embedding_service_rejects_model_output_with_wrong_shape():
    model = FakeModel(vectors=np.ones((1, 3)))
    service = SentenceTransformerEmbeddingService(
        "test-model",
        "a" * 40,
        model=model,
    )

    with pytest.raises(EmbeddingValidationError, match="expected"):
        service.embed_query("query")


def test_onnx_encoder_mean_pools_only_non_padding_tokens():
    class Encoding:
        def __init__(self, ids, mask):
            self.ids = ids
            self.attention_mask = mask
            self.type_ids = [0] * len(ids)

    class Tokenizer:
        def encode_batch(self, texts, add_special_tokens):
            assert add_special_tokens is True
            return [
                Encoding([101, 102, 0], [1, 1, 0]),
                Encoding([101, 102, 103], [1, 1, 1]),
            ]

    class Session:
        def run(self, _outputs, inputs):
            assert inputs["input_ids"].shape == (2, 3)
            hidden = np.zeros((2, 3, 384), dtype=np.float32)
            hidden[:, 0, :] = 2
            hidden[:, 1, :] = 4
            hidden[:, 2, :] = 99
            return [hidden]

    encoder = _OnnxSentenceEncoder.__new__(_OnnxSentenceEncoder)
    encoder.dimension = 384
    encoder.tokenizer = Tokenizer()
    encoder.session = Session()
    encoder.input_names = {
        "input_ids",
        "attention_mask",
        "token_type_ids",
    }

    vectors = encoder.encode(["first", "second"])

    assert vectors[:, 0].tolist() == pytest.approx([3.0, 35.0])


def test_embedding_model_is_loaded_once_for_concurrent_first_use(monkeypatch):
    load_count = []
    service = SentenceTransformerEmbeddingService(
        "test-model",
        "a" * 40,
    )

    def create_model():
        load_count.append(1)
        return object()

    monkeypatch.setattr(service, "_create_model", create_model)

    with ThreadPoolExecutor(max_workers=8) as executor:
        models = list(executor.map(lambda _index: service._load_model(), range(8)))

    assert len(load_count) == 1
    assert all(model is models[0] for model in models)


def test_semantic_search_returns_database_movie_rows_and_skips_empty_queries():
    class Repository:
        def __init__(self):
            self.calls = []

        def search(self, embedding, model_id, limit):
            self.calls.append((embedding, model_id, limit))
            return [{"tmdb_id": 42, "title": "Dune", "score": 0.93}]

    encoder = FakeEncoder()
    repository = Repository()
    service = SemanticSearchService(encoder, repository)

    assert service.search(" ") == []
    assert repository.calls == []
    assert service.search("desert planet", limit=3) == [
        {"tmdb_id": 42, "title": "Dune", "score": 0.93}
    ]
    assert repository.calls[0][1:] == (MODEL_ID, 3)
    assert service.search_with_embedding(repository.calls[0][0], limit=3) == [
        {"tmdb_id": 42, "title": "Dune", "score": 0.93}
    ]
    assert encoder.calls == ["desert planet"]


class FakeCursor:
    def __init__(self, rows=(), description=()):
        self.rows = list(rows)
        self.description = description
        self.query = None
        self.parameters = None
        self.executemany_query = None
        self.executemany_parameters = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, query, parameters):
        self.query = query
        self.parameters = parameters

    def executemany(self, query, parameters):
        self.executemany_query = query
        self.executemany_parameters = list(parameters)

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, cursor):
        self.fake_cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        return self.fake_cursor


def test_postgres_search_uses_parameterized_cosine_query_and_returns_records():
    cursor = FakeCursor(
        rows=[(11, "Arrival", "Drama Science Fiction", "First contact.", 0.91)],
        description=(
            ("tmdb_id",),
            ("title",),
            ("genres",),
            ("overview",),
            ("similarity",),
        ),
    )
    repository = PostgresMovieEmbeddingRepository(
        "postgresql://localhost/test",
        connection_factory=lambda: FakeConnection(cursor),
    )

    results = repository.search([1.0] + [0.0] * 383, MODEL_ID, limit=4)

    assert results == [
        {
            "tmdb_id": 11,
            "title": "Arrival",
            "genres": "Drama Science Fiction",
            "overview": "First contact.",
            "similarity": 0.91,
            "score": 0.91,
        }
    ]
    assert "%s" in cursor.query
    assert cursor.parameters[1] == MODEL_ID
    assert cursor.parameters[3] == 4
    assert "vector_cosine_ops" not in cursor.query
    assert "<=>" in cursor.query


def test_postgres_embedding_upsert_passes_values_as_parameters():
    cursor = FakeCursor()
    repository = PostgresMovieEmbeddingRepository(
        "postgresql://localhost/test",
        connection_factory=lambda: FakeConnection(cursor),
    )

    repository.upsert_embeddings(
        [
            {
                "tmdb_id": 11,
                "embedding": [1.0] + [0.0] * 383,
                "content_hash": "abc123",
            }
        ],
        MODEL_ID,
    )

    assert "%s::vector" in cursor.executemany_query
    assert cursor.executemany_parameters[0][0:2] == (11, MODEL_ID)
    assert cursor.executemany_parameters[0][3] == "abc123"
    assert "abc123" not in cursor.executemany_query


def test_postgres_connection_requires_ssl_and_sets_a_timeout():
    from psycopg_pool import ConnectionPool

    pool_calls = []

    class FakePool:
        def __init__(self, **kwargs):
            pool_calls.append(kwargs)

        def open(self, wait=False):
            assert wait is False

        def connection(self):
            return FakeConnection(FakeCursor())

    repository = PostgresMovieEmbeddingRepository(
        "postgresql://user:password@localhost/test",
        pool_factory=FakePool,
    )

    assert repository.search([1.0] + [0.0] * 383, MODEL_ID) == []
    assert pool_calls[0]["kwargs"] == {
        "sslmode": "require",
        "connect_timeout": 10,
    }
    assert pool_calls[0]["check"] == ConnectionPool.check_connection


def test_postgres_repository_reuses_pool_and_preserves_search_order():
    cursor = FakeCursor(
        rows=[
            (11, "Arrival", "Drama", "First contact.", 0.91),
            (12, "Dune", "Science Fiction", "Desert planet.", 0.84),
        ],
        description=(
            ("tmdb_id",),
            ("title",),
            ("genres",),
            ("overview",),
            ("similarity",),
        ),
    )
    pool_calls = []

    class FakePool:
        def __init__(self, **kwargs):
            pool_calls.append({"kwargs": kwargs, "open_calls": []})
            self.call = pool_calls[-1]

        def open(self, wait=False):
            self.call["open_calls"].append(wait)

        def connection(self):
            return FakeConnection(cursor)

    repository = PostgresMovieEmbeddingRepository(
        "postgresql://localhost/test",
        pool_factory=FakePool,
    )
    embedding = [1.0] + [0.0] * 383

    first = repository.search(embedding, MODEL_ID, limit=2)
    second = repository.search(embedding, MODEL_ID, limit=2)
    direct_repository = PostgresMovieEmbeddingRepository(
        "postgresql://localhost/test",
        connection_factory=lambda: FakeConnection(cursor),
    )
    direct = direct_repository.search(embedding, MODEL_ID, limit=2)

    assert first == second
    assert first == direct
    assert [movie["tmdb_id"] for movie in first] == [11, 12]
    assert len(pool_calls) == 1
    assert pool_calls[0]["open_calls"] == [False]
    assert pool_calls[0]["kwargs"]["min_size"] == 1
    assert pool_calls[0]["kwargs"]["max_size"] == 2
    assert pool_calls[0]["kwargs"]["kwargs"] == {
        "sslmode": "require",
        "connect_timeout": 10,
    }


def test_postgres_catalog_hydration_uses_parameters_and_preserves_rank_order():
    cursor = FakeCursor(
        rows=[
            (
                1,
                "Arrival",
                "Drama",
                "Contact",
                "",
                "",
                "",
                [],
                None,
                None,
                None,
                None,
                0,
                None,
                None,
            ),
            (
                2,
                "Dune",
                "Science Fiction",
                "Desert",
                "",
                "",
                "",
                [],
                None,
                None,
                None,
                None,
                0,
                None,
                None,
            ),
        ],
        description=tuple(
            (column,)
            for column in (
                "tmdb_id",
                "title",
                "genres",
                "overview",
                "tmdb_title",
                "tmdb_overview",
                "tmdb_genres",
                "genre_ids",
                "poster_path",
                "backdrop_path",
                "release_date",
                "vote_average",
                "vote_count",
                "popularity",
                "tmdb_metadata_updated_at",
            )
        ),
    )
    repository = PostgresMovieEmbeddingRepository(
        "postgresql://localhost/test",
        connection_factory=lambda: FakeConnection(cursor),
    )

    movies = repository.get_movies_with_metadata_by_ids([2, 1, 2, True, -5])

    assert [movie["tmdb_id"] for movie in movies] == [2, 1]
    assert cursor.parameters == ([2, 1],)
    assert "tmdb_id = ANY(%s)" in cursor.query


def test_postgres_catalog_filters_and_metadata_updates_are_parameterized():
    cursor = FakeCursor()
    repository = PostgresMovieEmbeddingRepository(
        "postgresql://localhost/test",
        connection_factory=lambda: FakeConnection(cursor),
    )

    assert repository.list_movies(limit=12, genre_id=18, year=2021) == []
    assert cursor.parameters == (18, 18, 2021, 2021, 12)
    assert "%s" in cursor.query
    cursor.rows = [(12,)]
    assert repository.list_tmdb_refresh_candidates(limit=12, stale_days=30) == [
        12
    ]

    cursor.rows = [(12,)]
    metadata = {
        "tmdb_id": 12,
        "tmdb_title": "A Movie",
        "tmdb_overview": "A story.",
        "tmdb_genres": "Drama",
        "genre_ids": [18],
        "poster_path": "/poster.jpg",
        "backdrop_path": "/backdrop.jpg",
        "release_date": "2021-01-01",
        "vote_average": 7.5,
        "vote_count": 40,
        "popularity": 12.2,
    }

    assert repository.update_tmdb_metadata(metadata) is True
    assert cursor.parameters[-1] == 12
    assert "RETURNING tmdb_id" in cursor.query
    assert "A Movie" not in cursor.query


def test_postgres_connection_error_is_actionable_without_leaking_details(caplog):
    import psycopg

    class FailingPool:
        def __init__(self, **_kwargs):
            pass

        def open(self, wait=False):
            assert wait is False

        def connection(self):
            raise psycopg.OperationalError(
                "could not translate host name 'private-host.example' to address"
            )

    repository = PostgresMovieEmbeddingRepository(
        "postgresql://dbuser:secret-password@private-host.example/test",
        pool_factory=FailingPool,
    )

    with pytest.raises(RepositoryError) as error:
        repository.search([1.0] + [0.0] * 383, MODEL_ID)

    assert "OperationalError (SQLSTATE unavailable)" in str(error.value)
    assert "could not translate host name '[REDACTED]'" in str(error.value)
    assert "hostname_format_valid=False" in str(error.value)
    assert "sslmode=require (forced)" in str(error.value)
    assert "private-host.example" not in str(error.value)
    assert "dbuser" not in str(error.value)
    assert "secret-password" not in str(error.value)
    assert "private-host.example" not in caplog.text
    assert "dbuser" not in caplog.text
    assert "secret-password" not in caplog.text


def test_pooler_diagnostics_report_validity_without_exposing_connection_values():
    database_url = (
        "postgresql://postgres.abcdefghijklmnopqrst:secret-password@"
        "aws-0-us-east-1.pooler.supabase.com:5432/postgres"
    )

    checks = PostgresMovieEmbeddingRepository._safe_connection_config_checks(
        database_url
    )

    assert "hostname_format_valid=True" in checks
    assert "port_format_valid=True" in checks
    assert "username_format_valid=True" in checks
    assert "database_path_is_postgres=True" in checks
    assert "sslmode=require (forced)" in checks
    assert "aws-0-us-east-1" not in checks
    assert "abcdefghijklmnopqrst" not in checks
    assert "secret-password" not in checks


@pytest.mark.parametrize(
    "database_url",
    [
        "https://dbuser:secret-password@localhost/test",
        "postgresql://dbuser:secret-password@/test",
        "postgresql://dbuser:secret-password@localhost:invalid/test",
    ],
)
def test_postgres_repository_rejects_malformed_urls_without_leaking_details(
    database_url,
):
    repository = PostgresMovieEmbeddingRepository(database_url)

    with pytest.raises(RepositoryError) as error:
        repository.search([1.0] + [0.0] * 383, MODEL_ID)

    assert "secret-password" not in str(error.value)


class FakeRepository:
    def __init__(self, existing_hashes=None):
        self.hashes = existing_hashes or {}
        self.movies_upserted = []
        self.embeddings_upserted = []
        self.embeddings_deleted = []

    def upsert_movies(self, movies):
        self.movies_upserted.extend(movies)

    def existing_embedding_hashes(self, tmdb_ids, model_id):
        return {
            tmdb_id: self.hashes[tmdb_id]
            for tmdb_id in tmdb_ids
            if tmdb_id in self.hashes
        }

    def upsert_embeddings(self, embeddings, model_id):
        self.embeddings_upserted.extend(embeddings)

    def delete_embeddings(self, tmdb_ids, model_id):
        self.embeddings_deleted.extend(tmdb_ids)


def test_ingestion_skips_unchanged_embeddings_and_resumes_by_content_hash():
    rows = [
        {"id": 101, "title": "Dune", "genres": "Sci-Fi", "overview": "Desert."},
        {"id": 102, "title": "Arrival", "genres": "Sci-Fi", "overview": "Contact."},
    ]
    first_record = normalize_movie_records(rows[:1])[0]
    repository = FakeRepository({101: first_record["content_hash"]})
    encoder = FakeEncoder()

    movie_count, embedded_count = ingest_batch(rows, repository, encoder)

    assert (movie_count, embedded_count) == (2, 1)
    assert len(repository.movies_upserted) == 2
    assert [item["tmdb_id"] for item in repository.embeddings_upserted] == [102]
    assert len(encoder.calls) == 1
    assert len(encoder.calls[0]) == 1


def test_ingestion_handles_missing_metadata_without_embedding():
    repository = FakeRepository()
    encoder = FakeEncoder()

    movie_count, embedded_count = ingest_batch(
        [{"id": 103, "title": None, "genres": np.nan, "overview": None}],
        repository,
        encoder,
    )

    assert (movie_count, embedded_count) == (1, 0)
    assert repository.movies_upserted[0]["tmdb_id"] == 103
    assert repository.embeddings_upserted == []
    assert repository.embeddings_deleted == [103]
    assert encoder.calls == []


def test_ingestion_skips_invalid_movie_identifiers():
    assert normalize_movie_records(
        [{"id": np.nan, "title": "No id", "genres": "", "overview": ""}]
    ) == []


class FakeTfidfService:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search_by_query(self, query, limit):
        self.calls.append((query, limit))
        return self.results[:limit]


class FakeSemanticService:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, limit):
        self.calls.append((query, limit))
        return self.results[:limit]


def test_hybrid_rrf_fuses_and_deduplicates_by_tmdb_id():
    tfidf = FakeTfidfService(
        [
            {"tmdb_id": 1, "title": "One", "score": 0.9},
            {"tmdb_id": 2, "title": "Two", "score": 0.4},
        ]
    )
    semantic = FakeSemanticService(
        [
            {"tmdb_id": 2, "title": "Two", "score": 0.95},
            {"tmdb_id": 3, "title": "Three", "score": 0.8},
        ]
    )
    service = HybridRecommendationService(
        tfidf,
        semantic,
        tfidf_weight=0.5,
        semantic_weight=0.5,
        rrf_k=1,
        candidate_limit=3,
    )

    results = service.recommend("space", limit=3)

    assert [movie["tmdb_id"] for movie in results] == [2, 1, 3]
    assert len({movie["tmdb_id"] for movie in results}) == 3
    assert results[0]["tfidf_score"] == 0.4
    assert results[0]["semantic_score"] == 0.95
    assert results[0]["score"] == pytest.approx(0.5 / 3 + 0.5 / 2)


def test_hybrid_allows_tfidf_only_weight_without_semantic_call():
    tfidf = FakeTfidfService([{"tmdb_id": 1, "title": "One", "score": 0.7}])
    semantic = FakeSemanticService([])
    service = HybridRecommendationService(
        tfidf,
        semantic,
        tfidf_weight=1,
        semantic_weight=0,
    )

    assert service.recommend("one")[0]["tmdb_id"] == 1
    assert semantic.calls == []


def test_hybrid_rejects_invalid_weights():
    with pytest.raises(ValueError, match="positive"):
        HybridRecommendationService(
            FakeTfidfService([]),
            FakeSemanticService([]),
            tfidf_weight=0,
            semantic_weight=0,
        )


def test_retrieval_metrics_compute_precision_recall_mrr_and_ndcg_at_five():
    results = [
        {"tmdb_id": 1},
        {"tmdb_id": 2},
        {"tmdb_id": 3},
        {"tmdb_id": 4},
        {"tmdb_id": 5},
    ]
    metrics = retrieval_metrics(results, [2, 5], k=5)

    assert metrics["precision_at_5"] == pytest.approx(0.4)
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["ndcg_at_5"] == pytest.approx(
        (1 / np.log2(3) + 1 / np.log2(6))
        / (1 + 1 / np.log2(3))
    )


def test_mrr_uses_the_full_retrieval_list_while_at_five_metrics_are_cut_off():
    results = [{"tmdb_id": value} for value in range(1, 7)]

    metrics = retrieval_metrics(results, [6], k=5)

    assert metrics["precision_at_5"] == 0
    assert metrics["recall_at_5"] == 0
    assert metrics["mrr"] == pytest.approx(1 / 6)


def test_evaluation_compares_methods_and_records_latency():
    benchmark = [{"query": "query", "relevant_tmdb_ids": [1]}]
    result = evaluate_retrievers(
        benchmark,
        {"fixture": lambda _query, _limit: [{"tmdb_id": 1}]},
        k=5,
        model_id=MODEL_ID,
    )

    assert result["model_id"] == MODEL_ID
    assert result["methods"]["fixture"]["metrics"]["recall_at_5"] == 1.0
    assert result["methods"]["fixture"]["latency_ms"]["mean"] >= 0
    assert result["methods"]["fixture"]["queries"][0]["query"] == "query"
