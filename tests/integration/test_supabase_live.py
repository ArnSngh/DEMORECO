import os

import pytest

from config import Config
from embedding_service import SentenceTransformerEmbeddingService
from movie_repository import PostgresMovieEmbeddingRepository
from semantic_search_service import SemanticSearchService


pytestmark = pytest.mark.integration


@pytest.mark.skipif(
    os.getenv("RUN_SUPABASE_INTEGRATION_TESTS") != "1" or not Config.DATABASE_URL,
    reason="Set RUN_SUPABASE_INTEGRATION_TESTS=1 and DATABASE_URL to run live tests.",
)
def test_live_supabase_cosine_search_uses_migrated_schema():
    encoder = SentenceTransformerEmbeddingService(
        Config.EMBEDDING_MODEL_NAME,
        Config.EMBEDDING_MODEL_REVISION,
        dimension=Config.EMBEDDING_DIMENSION,
        batch_size=1,
    )
    semantic_service = SemanticSearchService(
        encoder,
        PostgresMovieEmbeddingRepository(
            Config.DATABASE_URL,
            dimension=Config.EMBEDDING_DIMENSION,
        ),
    )

    results = semantic_service.search("a movie about space and adventure", limit=5)

    assert isinstance(results, list)
    assert len(results) <= 5
    for movie in results:
        assert {"tmdb_id", "title", "genres", "overview", "score"} <= movie.keys()
