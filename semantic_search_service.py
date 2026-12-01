from embedding_service import SentenceTransformerEmbeddingService
from movie_repository import PostgresMovieEmbeddingRepository


class SemanticSearchService:
    def __init__(
        self,
        embedding_service: SentenceTransformerEmbeddingService,
        repository: PostgresMovieEmbeddingRepository,
    ):
        self.embedding_service = embedding_service
        self.repository = repository

    def search(self, query: str, limit: int = 10) -> list[dict]:
        if not isinstance(query, str) or not query.strip() or limit <= 0:
            return []
        embedding = self.embedding_service.embed_query(query)
        return self.search_with_embedding(embedding, limit)

    def search_with_embedding(self, embedding, limit: int = 10) -> list[dict]:
        if limit <= 0:
            return []
        return self.repository.search(
            embedding,
            model_id=self.embedding_service.model_id,
            limit=limit,
        )
