from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from config import Config
from embedding_service import (
    EmbeddingError,
    SentenceTransformerEmbeddingService,
)
from hybrid_recommendation_service import HybridRecommendationService
from movie_repository import PostgresMovieEmbeddingRepository, RepositoryError
from recommendation_service import RecommendationService
from semantic_search_service import SemanticSearchService


def _api_error(code: str, message: str, status: int):
    return jsonify({"error": {"code": code, "message": message}}), status


def create_app(
    test_config=None,
    recommender_service=None,
    semantic_search_service=None,
    hybrid_recommendation_service=None,
):
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    service = recommender_service
    if service is None:
        service = RecommendationService.from_csv(app.config["MOVIES_CSV"])
    app.extensions["recommendation_service"] = service

    if semantic_search_service is None and app.config.get("DATABASE_URL"):
        embedding_service = SentenceTransformerEmbeddingService(
            app.config["EMBEDDING_MODEL_NAME"],
            app.config["EMBEDDING_MODEL_REVISION"],
            dimension=app.config["EMBEDDING_DIMENSION"],
            batch_size=app.config["EMBEDDING_BATCH_SIZE"],
        )
        repository = PostgresMovieEmbeddingRepository(
            app.config["DATABASE_URL"],
            dimension=app.config["EMBEDDING_DIMENSION"],
        )
        semantic_search_service = SemanticSearchService(
            embedding_service,
            repository,
        )
    app.extensions["semantic_search_service"] = semantic_search_service

    if (
        hybrid_recommendation_service is None
        and semantic_search_service is not None
    ):
        hybrid_recommendation_service = HybridRecommendationService(
            service,
            semantic_search_service,
            tfidf_weight=app.config["HYBRID_TFIDF_WEIGHT"],
            semantic_weight=app.config["HYBRID_SEMANTIC_WEIGHT"],
            rrf_k=app.config["HYBRID_RRF_K"],
            candidate_limit=app.config["SEMANTIC_CANDIDATE_LIMIT"],
        )
    app.extensions["hybrid_recommendation_service"] = (
        hybrid_recommendation_service
    )

    def parse_search_request(include_limit=False):
        if not request.is_json:
            return None, None, _api_error(
                "invalid_content_type",
                "Content-Type must be application/json.",
                400,
            )

        payload = request.get_json(silent=True)
        if payload is None:
            return None, None, _api_error(
                "invalid_json", "Request body must be valid JSON.", 400
            )
        if not isinstance(payload, dict):
            return None, None, _api_error(
                "invalid_request", "JSON body must be an object.", 400
            )

        query = payload.get("query", "")
        if not isinstance(query, str):
            return None, None, _api_error(
                "invalid_query", "Query must be a string.", 400
            )
        query = query.strip()
        if len(query) > app.config["MAX_QUERY_LENGTH"]:
            return None, None, _api_error(
                "query_too_long",
                f"Query must be at most {app.config['MAX_QUERY_LENGTH']} characters.",
                400,
            )

        limit = 10
        if include_limit:
            limit = payload.get("limit", 10)
            if (
                isinstance(limit, bool)
                or not isinstance(limit, int)
                or not 1 <= limit <= app.config["MAX_SEARCH_LIMIT"]
            ):
                return None, None, _api_error(
                    "invalid_limit",
                    f"Limit must be an integer between 1 and "
                    f"{app.config['MAX_SEARCH_LIMIT']}.",
                    400,
                )
        return query, limit, None

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/search")
    def search():
        query, _, error_response = parse_search_request()
        if error_response:
            return error_response
        if not query:
            return jsonify({"movies": []})

        movies = service.recommend_by_query(query)
        return jsonify({"movies": movies})

    @app.post("/search/semantic")
    def semantic_search():
        query, limit, error_response = parse_search_request(include_limit=True)
        if error_response:
            return error_response
        if not query:
            return jsonify({"movies": []})

        semantic_service = app.extensions["semantic_search_service"]
        if semantic_service is None:
            return _api_error(
                "semantic_unavailable",
                "Semantic search is not configured.",
                503,
            )
        try:
            return jsonify({"movies": semantic_service.search(query, limit)})
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Semantic search is temporarily unavailable.",
                503,
            )
        except EmbeddingError:
            return _api_error(
                "embedding_unavailable",
                "The embedding model is temporarily unavailable.",
                503,
            )

    @app.post("/search/hybrid")
    def hybrid_search():
        query, limit, error_response = parse_search_request(include_limit=True)
        if error_response:
            return error_response
        if not query:
            return jsonify({"movies": []})

        hybrid_service = app.extensions["hybrid_recommendation_service"]
        if hybrid_service is None:
            return _api_error(
                "semantic_unavailable",
                "Hybrid search requires a configured semantic search service.",
                503,
            )
        try:
            return jsonify({"movies": hybrid_service.recommend(query, limit)})
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Hybrid search is temporarily unavailable.",
                503,
            )
        except EmbeddingError:
            return _api_error(
                "embedding_unavailable",
                "The embedding model is temporarily unavailable.",
                503,
            )

    @app.errorhandler(RequestEntityTooLarge)
    def handle_request_too_large(_error):
        return _api_error("request_too_large", "Request body is too large.", 413)

    return app


app = create_app()


def recommend_movies(query):
    """Keep the original app-level helper available to existing callers."""
    service = app.extensions["recommendation_service"]
    return service.recommend_by_query(query)


if __name__ == "__main__":
    app.run(
        host=app.config["HOST"],
        port=app.config["PORT"],
        debug=app.config["DEBUG"],
    )
