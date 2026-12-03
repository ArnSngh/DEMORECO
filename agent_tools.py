import math
from numbers import Integral

from embedding_service import EmbeddingError
from movie_repository import RepositoryError
from user_repository import UserRepositoryError


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_movies",
            "description": (
                "Search the movie database using TF-IDF, semantic, or hybrid "
                "retrieval. Use this for movie discovery."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "method": {
                        "type": "string",
                        "enum": ["tfidf", "semantic", "hybrid"],
                    },
                    "limit": {"type": "integer"},
                },
                "required": ["query", "method", "limit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_movie_details",
            "description": (
                "Get the canonical database record for a TMDB movie ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {"movie_id": {"type": "integer"}},
                "required": ["movie_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_similar_movies",
            "description": (
                "Find database movies similar to a movie identified by TMDB ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "movie_id": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["movie_id", "limit"],
                "additionalProperties": False,
            },
        },
    },
]


class ToolArgumentError(ValueError):
    pass


class ToolExecutionError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 503):
        super().__init__(message)
        self.code = code
        self.status = status


class MovieAgentTools:
    def __init__(
        self,
        recommender_service,
        semantic_search_service,
        hybrid_recommendation_service,
        movie_repository,
        max_limit: int = 10,
        max_query_length: int = 200,
        personalized_recommendation_service=None,
    ):
        self.recommender_service = recommender_service
        self.semantic_search_service = semantic_search_service
        self.hybrid_recommendation_service = hybrid_recommendation_service
        self.movie_repository = movie_repository
        self.max_limit = max_limit
        self.max_query_length = max_query_length
        self.personalized_recommendation_service = (
            personalized_recommendation_service
        )

    def execute(self, name: str, arguments: dict, user=None) -> dict:
        if not isinstance(arguments, dict):
            raise ToolArgumentError("Tool arguments must be a JSON object.")
        if name == "search_movies":
            return self._search_movies(arguments, user)
        if name == "get_movie_details":
            return self._get_movie_details(arguments)
        if name == "recommend_similar_movies":
            result = self._recommend_similar_movies(arguments)
            if (
                user is not None
                and result["movies"]
                and self.personalized_recommendation_service
            ):
                limit = self._validate_limit(arguments.get("limit"))
                try:
                    result["movies"] = (
                        self.personalized_recommendation_service.rerank_candidates(
                            user, result["movies"], limit
                        )
                    )
                except UserRepositoryError:
                    raise ToolExecutionError(
                        "user_data_unavailable",
                        "Personal preferences are temporarily unavailable.",
                    ) from None
            return result
        raise ToolArgumentError("The requested movie tool is not supported.")

    def _search_movies(self, arguments: dict, user=None) -> dict:
        self._validate_fields(arguments, {"query", "method", "limit"})
        query = arguments["query"]
        method = arguments["method"]
        limit = self._validate_limit(arguments["limit"])
        if not isinstance(query, str) or not query.strip():
            raise ToolArgumentError("Query must be a non-empty string.")
        query = query.strip()
        if len(query) > self.max_query_length:
            raise ToolArgumentError("Query exceeds the maximum allowed length.")
        if not isinstance(method, str) or method not in {
            "tfidf",
            "semantic",
            "hybrid",
        }:
            raise ToolArgumentError("Method must be tfidf, semantic, or hybrid.")

        try:
            if (
                user is not None
                and self.personalized_recommendation_service is not None
            ):
                movies = self.personalized_recommendation_service.recommend(
                    user, query, method, limit
                )
                return {"movies": movies, "retrieval_method": method}
            if method == "tfidf":
                candidates = self.recommender_service.search_by_query(query, limit)
            elif method == "semantic":
                if self.semantic_search_service is None:
                    raise ToolExecutionError(
                        "retrieval_unavailable",
                        "Semantic retrieval is not configured.",
                    )
                candidates = self.semantic_search_service.search(query, limit)
            else:
                if self.hybrid_recommendation_service is None:
                    raise ToolExecutionError(
                        "retrieval_unavailable",
                        "Hybrid retrieval is not configured.",
                    )
                candidates = self.hybrid_recommendation_service.recommend(
                    query, limit
                )
            movies = self._hydrate_candidates(candidates)
        except RepositoryError:
            raise ToolExecutionError(
                "database_unavailable",
                "The movie database is temporarily unavailable.",
            ) from None
        except EmbeddingError:
            raise ToolExecutionError(
                "embedding_unavailable",
                "Semantic retrieval is temporarily unavailable.",
            ) from None
        except UserRepositoryError:
            raise ToolExecutionError(
                "user_data_unavailable",
                "Personal preferences are temporarily unavailable.",
            ) from None
        return {
            "movies": movies,
            "retrieval_method": method,
        }

    def _get_movie_details(self, arguments: dict) -> dict:
        self._validate_fields(arguments, {"movie_id"})
        movie_id = self._validate_movie_id(arguments["movie_id"])
        try:
            movie = self.movie_repository.get_movie_details(movie_id)
        except RepositoryError:
            raise ToolExecutionError(
                "database_unavailable",
                "The movie database is temporarily unavailable.",
            ) from None
        return {"movie": movie, "retrieval_method": "database"}

    def _recommend_similar_movies(self, arguments: dict) -> dict:
        self._validate_fields(arguments, {"movie_id", "limit"})
        movie_id = self._validate_movie_id(arguments["movie_id"])
        limit = self._validate_limit(arguments["limit"])
        try:
            source_movie = self.movie_repository.get_movie_details(movie_id)
            if source_movie is None:
                return {"movies": [], "retrieval_method": "database"}

            if self.hybrid_recommendation_service is not None:
                retrieval_method = "hybrid"
                search = self.hybrid_recommendation_service.recommend
            elif self.semantic_search_service is not None:
                retrieval_method = "semantic"
                search = self.semantic_search_service.search
            else:
                raise ToolExecutionError(
                    "retrieval_unavailable",
                    "Similar-movie retrieval is not configured.",
                )

            query = " ".join(
                str(source_movie.get(field) or "").strip()
                for field in ("title", "genres", "overview")
                if str(source_movie.get(field) or "").strip()
            )
            candidates = search(query, min(self.max_limit + 1, 50))
            candidates = [
                candidate
                for candidate in candidates
                if self._normalize_movie_id(candidate.get("tmdb_id")) != movie_id
            ]
            movies = self._hydrate_candidates(candidates)[:limit]
        except RepositoryError:
            raise ToolExecutionError(
                "database_unavailable",
                "The movie database is temporarily unavailable.",
            ) from None
        except EmbeddingError:
            raise ToolExecutionError(
                "embedding_unavailable",
                "Semantic retrieval is temporarily unavailable.",
            ) from None
        return {"movies": movies, "retrieval_method": retrieval_method}

    def _hydrate_candidates(self, candidates: list[dict]) -> list[dict]:
        scores = {}
        candidate_ids = []
        for candidate in candidates:
            movie_id = self._normalize_movie_id(candidate.get("tmdb_id"))
            if movie_id is None:
                continue
            candidate_ids.append(movie_id)
            score = candidate.get("score", candidate.get("similarity"))
            if isinstance(score, (int, float)) and math.isfinite(score):
                scores[movie_id] = float(score)

        if not candidate_ids:
            return []
        try:
            database_movies = self.movie_repository.get_movies_by_ids(candidate_ids)
        except RepositoryError:
            raise ToolExecutionError(
                "database_unavailable",
                "The movie database is temporarily unavailable.",
            ) from None

        hydrated = []
        for movie in database_movies:
            record = dict(movie)
            movie_id = self._normalize_movie_id(record.get("tmdb_id"))
            if movie_id is not None:
                record["tmdb_id"] = movie_id
                if movie_id in scores:
                    record["score"] = scores[movie_id]
            hydrated.append(record)
        return hydrated

    def _validate_limit(self, value) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or not 1 <= value <= self.max_limit
        ):
            raise ToolArgumentError(
                f"Limit must be an integer between 1 and {self.max_limit}."
            )
        return int(value)

    @staticmethod
    def _validate_movie_id(value) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value <= 0
        ):
            raise ToolArgumentError("Movie ID must be a positive integer.")
        return int(value)

    @staticmethod
    def _normalize_movie_id(value) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, Integral) and value > 0:
            return int(value)
        if isinstance(value, float) and value.is_integer() and value > 0:
            return int(value)
        return None

    @staticmethod
    def _validate_fields(arguments: dict, expected: set[str]) -> None:
        if set(arguments) != expected:
            raise ToolArgumentError("Tool arguments do not match the tool schema.")
