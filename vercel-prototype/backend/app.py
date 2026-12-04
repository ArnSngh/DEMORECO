import logging
import math
from urllib.parse import urlsplit

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix

from agent_tools import MovieAgentTools, ToolExecutionError
from auth_service import (
    AuthenticationError,
    AuthenticationUnavailable,
    SupabaseAuthVerifier,
)
from config import Config, resolve_supabase_public_key
from embedding_service import (
    EmbeddingError,
    SentenceTransformerEmbeddingService,
)
from groq_agent_service import (
    AgentConfigurationError,
    AgentServiceError,
    GroqAgentService,
)
from hybrid_recommendation_service import HybridRecommendationService
from movie_catalog_service import (
    MovieCatalogService,
    MovieCatalogUnavailable,
)
from movie_repository import PostgresMovieEmbeddingRepository, RepositoryError
from personalized_recommendation_service import (
    PreferenceAwareRecommendationService,
)
from recommendation_service import RecommendationService
from request_rate_limiter import RequestRateLimiter
from semantic_search_service import SemanticSearchService
from tmdb_service import TmdbService
from user_repository import SupabaseUserRepository, UserRepositoryError


LOGGER = logging.getLogger(__name__)
MAX_AGENT_CONTEXT_MESSAGES = 8
TMDB_GENRES = (
    {"id": 28, "name": "Action"},
    {"id": 12, "name": "Adventure"},
    {"id": 16, "name": "Animation"},
    {"id": 35, "name": "Comedy"},
    {"id": 80, "name": "Crime"},
    {"id": 99, "name": "Documentary"},
    {"id": 18, "name": "Drama"},
    {"id": 10751, "name": "Family"},
    {"id": 14, "name": "Fantasy"},
    {"id": 36, "name": "History"},
    {"id": 27, "name": "Horror"},
    {"id": 10402, "name": "Music"},
    {"id": 9648, "name": "Mystery"},
    {"id": 10749, "name": "Romance"},
    {"id": 878, "name": "Science Fiction"},
    {"id": 10770, "name": "TV Movie"},
    {"id": 53, "name": "Thriller"},
    {"id": 10752, "name": "War"},
    {"id": 37, "name": "Western"},
)


def _api_error(code: str, message: str, status: int):
    return jsonify({"error": {"code": code, "message": message}}), status


def _configured_origins(value) -> set[str]:
    if isinstance(value, str):
        configured = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        configured = value
    else:
        return set()
    origins = set()
    for candidate in configured:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        candidate = candidate.strip().rstrip("/")
        try:
            parsed = urlsplit(candidate)
            valid_scheme = parsed.scheme == "https" or (
                parsed.scheme == "http"
                and parsed.hostname in {"localhost", "127.0.0.1"}
            )
            if (
                valid_scheme
                and parsed.hostname
                and not parsed.username
                and not parsed.password
                and parsed.path in {"", "/"}
                and not parsed.query
                and not parsed.fragment
            ):
                origins.add(candidate)
        except ValueError:
            continue
    return origins


def create_app(
    test_config=None,
    recommender_service=None,
    semantic_search_service=None,
    hybrid_recommendation_service=None,
    movie_repository=None,
    agent_service=None,
    auth_service=None,
    user_repository=None,
    personalized_recommendation_service=None,
    movie_catalog_service=None,
):
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)
    if app.config.get("TRUST_PROXY_HEADERS"):
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

    rate_limiter = RequestRateLimiter(
        general_limit=app.config["API_RATE_LIMIT_PER_MINUTE"],
        agent_limit=app.config["AGENT_RATE_LIMIT_PER_MINUTE"],
    )
    allowed_origins = _configured_origins(
        app.config.get("CORS_ALLOWED_ORIGINS", "")
    )
    app.extensions["request_rate_limiter"] = rate_limiter

    @app.before_request
    def apply_api_rate_limit():
        if request.method == "OPTIONS":
            return None
        rate_limited_path = request.path.startswith(("/api/", "/search"))
        if not rate_limited_path:
            return None
        endpoint = "agent" if request.path == "/api/agent/chat" else "api"
        client_id = request.remote_addr or "unknown"
        allowed, retry_after = rate_limiter.check(client_id, endpoint)
        if not allowed:
            response = _api_error(
                "rate_limited",
                "Too many requests. Please try again shortly.",
                429,
            )
            response[0].headers["Retry-After"] = str(retry_after)
            return response
        return None

    @app.after_request
    def apply_response_security_headers(response):
        origin = request.headers.get("Origin")
        if origin in allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = (
                "GET, POST, PUT, DELETE, OPTIONS"
            )
            response.headers["Access-Control-Allow-Headers"] = (
                "Authorization, Content-Type"
            )
            response.headers["Access-Control-Max-Age"] = "600"
            response.vary.add("Origin")

        connect_sources = ["'self'"]
        configured_supabase_url = app.config.get("SUPABASE_URL") or ""
        try:
            parsed_supabase_url = urlsplit(configured_supabase_url)
            if (
                parsed_supabase_url.scheme == "https"
                and parsed_supabase_url.hostname
                and not parsed_supabase_url.username
                and not parsed_supabase_url.password
            ):
                supabase_origin = f"https://{parsed_supabase_url.hostname}"
                if parsed_supabase_url.port:
                    supabase_origin += f":{parsed_supabase_url.port}"
                connect_sources.append(supabase_origin)
        except ValueError:
            pass

        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' https://image.tmdb.org; "
            "media-src 'self'; "
            f"connect-src {' '.join(connect_sources)}; "
            "base-uri 'self'; "
            "object-src 'none'; "
            "frame-ancestors 'none'; "
            "form-action 'self'; "
            "upgrade-insecure-requests",
        )
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=()",
        )
        if request.path.startswith("/api/me/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    service = recommender_service
    if service is None:
        service = RecommendationService.from_csv(app.config["MOVIES_CSV"])
    app.extensions["recommendation_service"] = service

    repository = movie_repository
    if repository is None and app.config.get("DATABASE_URL"):
        repository = PostgresMovieEmbeddingRepository(
            app.config["DATABASE_URL"],
            dimension=app.config["EMBEDDING_DIMENSION"],
        )
    app.extensions["movie_repository"] = repository

    if semantic_search_service is None and repository is not None:
        embedding_service = SentenceTransformerEmbeddingService(
            app.config["EMBEDDING_MODEL_NAME"],
            app.config["EMBEDDING_MODEL_REVISION"],
            dimension=app.config["EMBEDDING_DIMENSION"],
            batch_size=app.config["EMBEDDING_BATCH_SIZE"],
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

    tmdb_api_key = app.config.get("TMDB_API_KEY")
    tmdb_read_access_token = app.config.get("TMDB_API_READ_ACCESS_TOKEN")
    tmdb_service = None
    if tmdb_api_key or tmdb_read_access_token:
        tmdb_service = TmdbService(
            tmdb_api_key,
            read_access_token=tmdb_read_access_token,
            base_url=app.config["TMDB_API_BASE_URL"],
        )
    if movie_catalog_service is None and repository is not None:
        movie_catalog_service = MovieCatalogService(
            repository,
            service,
            semantic_search_service,
            hybrid_recommendation_service,
            tmdb_service,
            candidate_limit=app.config["MAX_SEARCH_LIMIT"],
            max_query_length=app.config["MAX_QUERY_LENGTH"],
        )
    app.extensions["movie_catalog_service"] = movie_catalog_service

    supabase_url = app.config.get("SUPABASE_URL")
    supabase_anon_key = resolve_supabase_public_key(
        app.config.get("SUPABASE_PUBLISHABLE_KEY"),
        app.config.get("SUPABASE_ANON_KEY"),
    )
    supabase_timeout = None
    try:
        supabase_timeout = float(
            app.config["SUPABASE_AUTH_TIMEOUT_SECONDS"]
        )
    except (TypeError, ValueError):
        pass
    try:
        parsed_supabase_url = urlsplit(supabase_url or "")
        valid_supabase_url = bool(
            parsed_supabase_url.hostname
            and (
                parsed_supabase_url.scheme == "https"
                or (
                    parsed_supabase_url.scheme == "http"
                    and parsed_supabase_url.hostname
                    in {"localhost", "127.0.0.1"}
                )
            )
            and parsed_supabase_url.path in {"", "/"}
            and not parsed_supabase_url.username
            and not parsed_supabase_url.password
            and not parsed_supabase_url.query
            and not parsed_supabase_url.fragment
        )
    except ValueError:
        valid_supabase_url = False
    valid_supabase_config = bool(
        supabase_url
        and supabase_anon_key
        and valid_supabase_url
        and supabase_timeout is not None
        and math.isfinite(supabase_timeout)
        and 1 <= supabase_timeout <= 30
    )
    if auth_service is None and valid_supabase_config:
        auth_service = SupabaseAuthVerifier(
            supabase_url,
            supabase_anon_key,
            timeout_seconds=supabase_timeout,
        )
    elif auth_service is None and (supabase_url or supabase_anon_key):
        LOGGER.warning(
            "Supabase authentication is disabled by configuration.",
            extra={
                "configuration_error": (
                    "SUPABASE_URL, SUPABASE_ANON_KEY, and a valid "
                    "SUPABASE_AUTH_TIMEOUT_SECONDS are required."
                )
            },
        )
    app.extensions["auth_service"] = auth_service

    if user_repository is None and (
        repository is not None
        and valid_supabase_config
    ):
        user_repository = SupabaseUserRepository(
            supabase_url,
            supabase_anon_key,
            repository,
            timeout_seconds=supabase_timeout,
        )
    app.extensions["user_repository"] = user_repository

    if personalized_recommendation_service is None and (
        repository is not None and user_repository is not None
    ):
        personalized_recommendation_service = (
            PreferenceAwareRecommendationService(
                service,
                semantic_search_service,
                hybrid_recommendation_service,
                repository,
                user_repository,
                candidate_limit=app.config["MAX_SEARCH_LIMIT"],
                max_query_length=app.config["MAX_QUERY_LENGTH"],
            )
        )
    app.extensions["personalized_recommendation_service"] = (
        personalized_recommendation_service
    )

    if agent_service is None:
        if repository is None:
            LOGGER.info(
                "Groq movie agent is disabled by configuration.",
                extra={"configuration_error": "DATABASE_URL is required."},
            )
        else:
            movie_tools = MovieAgentTools(
                service,
                semantic_search_service,
                hybrid_recommendation_service,
                repository,
                max_limit=app.config["MAX_AGENT_MOVIE_LIMIT"],
                max_query_length=app.config["MAX_QUERY_LENGTH"],
                personalized_recommendation_service=(
                    personalized_recommendation_service
                ),
            )
            try:
                agent_service = GroqAgentService.from_config(
                    app.config.get("GROQ_API_KEY"),
                    app.config.get("GROQ_MODEL"),
                    app.config.get("GROQ_TIMEOUT_SECONDS"),
                    app.config.get("AGENT_MAX_TOOL_ITERATIONS"),
                    movie_tools,
                )
            except AgentConfigurationError as error:
                LOGGER.warning(
                    "Groq movie agent is disabled by configuration.",
                    extra={"configuration_error": str(error)},
                )
    app.extensions["agent_service"] = agent_service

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

    def authenticated_user():
        verifier = app.extensions["auth_service"]
        if verifier is None:
            return None, _api_error(
                "auth_unavailable",
                "Supabase authentication is not configured.",
                503,
            )
        try:
            return verifier.authenticate(request.headers.get("Authorization")), None
        except AuthenticationError:
            return None, _api_error(
                "unauthorized",
                "A valid access token is required.",
                401,
            )
        except AuthenticationUnavailable:
            LOGGER.warning("Supabase authentication verification failed.")
            return None, _api_error(
                "auth_unavailable",
                "Supabase authentication is temporarily unavailable.",
                503,
            )

    def authenticated_user_context():
        user, error_response = authenticated_user()
        if error_response:
            return None, None, error_response
        user_data_repository = app.extensions["user_repository"]
        if user_data_repository is None:
            return None, None, _api_error(
                "user_data_unavailable",
                "User data storage is not configured.",
                503,
            )
        return user, user_data_repository, None

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/ready")
    def readiness():
        database_repository = app.extensions["movie_repository"]
        if database_repository is None:
            return _api_error(
                "database_unavailable",
                "Database storage is not configured.",
                503,
            )
        try:
            database_repository.ping()
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Database storage is temporarily unavailable.",
                503,
            )
        return jsonify({"status": "ready"})

    @app.get("/api/config")
    def public_client_config():
        if not valid_supabase_config:
            return jsonify(
                {
                    "supabase_url": "",
                    "supabase_publishable_key": "",
                    "supabase_anon_key": "",
                }
            )
        return jsonify(
            {
                "supabase_url": app.config.get("SUPABASE_URL") or "",
                "supabase_publishable_key": supabase_anon_key,
                "supabase_anon_key": supabase_anon_key,
            }
        )

    @app.get("/api/movies/genres")
    def movie_genres():
        return jsonify({"genres": list(TMDB_GENRES)})

    @app.post("/api/movies/search")
    def catalog_search():
        query, limit, error_response = parse_search_request(include_limit=True)
        if error_response:
            return error_response
        payload = request.get_json(silent=True)
        method = payload.get("method", "hybrid")
        if not isinstance(method, str) or method not in {
            "tfidf",
            "semantic",
            "hybrid",
        }:
            return _api_error(
                "invalid_method",
                "Method must be tfidf, semantic, or hybrid.",
                400,
            )
        genre_id = payload.get("genre_id")
        if genre_id is not None and (
            isinstance(genre_id, bool)
            or not isinstance(genre_id, int)
            or genre_id not in {genre["id"] for genre in TMDB_GENRES}
        ):
            return _api_error(
                "invalid_genre", "Genre must be a supported TMDB genre ID.", 400
            )
        year = payload.get("year")
        if year is not None and (
            isinstance(year, bool)
            or not isinstance(year, int)
            or not 1888 <= year <= 2100
        ):
            return _api_error(
                "invalid_year", "Year must be between 1888 and 2100.", 400
            )
        catalog = app.extensions["movie_catalog_service"]
        if catalog is None:
            return _api_error(
                "catalog_unavailable",
                "Movie catalog storage is not configured.",
                503,
            )
        try:
            movies = catalog.search(query, method, limit, genre_id, year)
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Movie catalog is temporarily unavailable.",
                503,
            )
        except EmbeddingError:
            return _api_error(
                "embedding_unavailable",
                "Semantic search is temporarily unavailable.",
                503,
            )
        except MovieCatalogUnavailable:
            return _api_error(
                "retrieval_unavailable",
                "The requested retrieval method is not available.",
                503,
            )
        return jsonify({"movies": movies, "retrieval_method": method})

    @app.get("/api/movies/<int:movie_id>")
    def movie_details(movie_id):
        catalog = app.extensions["movie_catalog_service"]
        if catalog is None:
            return _api_error(
                "catalog_unavailable",
                "Movie catalog storage is not configured.",
                503,
            )
        try:
            movie = catalog.get_movie_details(movie_id)
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Movie details are temporarily unavailable.",
                503,
            )
        except MovieCatalogUnavailable:
            return _api_error(
                "metadata_unavailable",
                "Movie metadata is temporarily unavailable.",
                503,
            )
        if movie is None:
            return _api_error("movie_not_found", "Movie was not found.", 404)
        return jsonify({"movie": movie})

    @app.get("/api/movies/<int:movie_id>/similar")
    def similar_movies(movie_id):
        method = request.args.get("method", "hybrid")
        if method not in {"tfidf", "semantic", "hybrid"}:
            return _api_error(
                "invalid_method",
                "Method must be tfidf, semantic, or hybrid.",
                400,
            )
        limit_value = request.args.get("limit", "10")
        try:
            limit = int(limit_value)
        except ValueError:
            return _api_error("invalid_limit", "Limit must be an integer.", 400)
        if not 1 <= limit <= app.config["MAX_SEARCH_LIMIT"]:
            return _api_error(
                "invalid_limit",
                f"Limit must be between 1 and {app.config['MAX_SEARCH_LIMIT']}.",
                400,
            )
        catalog = app.extensions["movie_catalog_service"]
        if catalog is None:
            return _api_error(
                "catalog_unavailable",
                "Movie catalog storage is not configured.",
                503,
            )
        try:
            movies = catalog.recommend_similar(movie_id, method, limit)
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Similar movies are temporarily unavailable.",
                503,
            )
        except EmbeddingError:
            return _api_error(
                "embedding_unavailable",
                "Semantic search is temporarily unavailable.",
                503,
            )
        except MovieCatalogUnavailable:
            return _api_error(
                "retrieval_unavailable",
                "The requested retrieval method is not available.",
                503,
            )
        if request.headers.get("Authorization"):
            user, _, error_response = authenticated_user_context()
            if error_response:
                return error_response
            recommender = app.extensions[
                "personalized_recommendation_service"
            ]
            if recommender is None:
                return _api_error(
                    "recommendations_unavailable",
                    "Preference-aware recommendations are not configured.",
                    503,
                )
            try:
                movies = recommender.rerank_candidates(
                    user, movies, limit
                )
            except UserRepositoryError:
                return _api_error(
                    "user_data_unavailable",
                    "Personal preferences are temporarily unavailable.",
                    503,
                )
            except RepositoryError:
                return _api_error(
                    "database_unavailable",
                    "Movie metadata is temporarily unavailable.",
                    503,
                )
        return jsonify({"movies": movies, "retrieval_method": method})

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

    @app.post("/api/agent/chat")
    def agent_chat():
        if not request.is_json:
            return _api_error(
                "invalid_content_type",
                "Content-Type must be application/json.",
                400,
            )

        payload = request.get_json(silent=True)
        if payload is None:
            return _api_error(
                "invalid_json", "Request body must be valid JSON.", 400
            )
        if not isinstance(payload, dict):
            return _api_error(
                "invalid_request", "JSON body must be an object.", 400
            )
        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            return _api_error(
                "invalid_message",
                "Message must be a non-empty string.",
                400,
            )
        message = message.strip()
        if len(message) > app.config["MAX_AGENT_MESSAGE_LENGTH"]:
            return _api_error(
                "message_too_long",
                "Message exceeds the maximum allowed length.",
                400,
            )
        conversation = payload.get("conversation", [])
        if (
            not isinstance(conversation, list)
            or len(conversation) > MAX_AGENT_CONTEXT_MESSAGES
            or any(
                not isinstance(item, dict)
                or set(item) != {"role", "content"}
                or not isinstance(item.get("role"), str)
                or item.get("role") not in {"user", "assistant"}
                or not isinstance(item.get("content"), str)
                or not item["content"].strip()
                or len(item["content"]) > app.config["MAX_AGENT_MESSAGE_LENGTH"]
                for item in conversation
            )
        ):
            return _api_error(
                "invalid_conversation",
                "Conversation context must contain up to eight valid user/assistant messages.",
                400,
            )

        agent = app.extensions["agent_service"]
        if agent is None:
            return _api_error(
                "agent_unavailable",
                "The movie agent is not configured.",
                503,
            )
        user = None
        if request.headers.get("Authorization"):
            user, error_response = authenticated_user()
            if error_response:
                return error_response
        try:
            return jsonify(
                agent.chat(
                    message,
                    conversation_context=conversation,
                    user=user,
                )
            )
        except AgentServiceError as error:
            LOGGER.warning(
                "Movie agent request failed.",
                extra={"error_code": error.code},
            )
            return _api_error(error.code, str(error), error.status)

    @app.get("/api/me/preferences")
    def get_my_preferences():
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            return jsonify(
                user_data_repository.get_user_preferences(user)
            )
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "User preferences are temporarily unavailable.",
                503,
            )
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Movie metadata is temporarily unavailable.",
                503,
            )

    @app.put("/api/me/preferences/movies/<int:movie_id>")
    def set_movie_preference(movie_id):
        if movie_id <= 0:
            return _api_error("invalid_movie_id", "Movie ID must be positive.", 400)
        payload = request.get_json(silent=True) if request.is_json else None
        if not isinstance(payload, dict):
            return _api_error(
                "invalid_request",
                "Request body must be a JSON object.",
                400,
            )
        preference = payload.get("preference")
        if (
            isinstance(preference, bool)
            or not isinstance(preference, int)
            or preference not in {-2, -1, 1}
        ):
            return _api_error(
                "invalid_preference",
                "Preference must be 1 (like), -1 (dislike), or -2 (not interested).",
                400,
            )
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            result = user_data_repository.set_movie_preference(
                user, movie_id, preference
            )
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "Movie preference could not be saved.",
                503,
            )
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Movie metadata is temporarily unavailable.",
                503,
            )
        if result is None:
            return _api_error("movie_not_found", "Movie was not found.", 404)
        return jsonify({"tmdb_id": movie_id, "preference": preference}), 200

    @app.delete("/api/me/preferences/movies/<int:movie_id>")
    def delete_movie_preference(movie_id):
        if movie_id <= 0:
            return _api_error("invalid_movie_id", "Movie ID must be positive.", 400)
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            removed = user_data_repository.delete_movie_preference(
                user, movie_id
            )
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "Movie preference could not be deleted.",
                503,
            )
        return jsonify({"removed": removed})

    @app.put("/api/me/preferences/genres")
    def set_genre_preference():
        payload = request.get_json(silent=True) if request.is_json else None
        if not isinstance(payload, dict):
            return _api_error(
                "invalid_request",
                "Request body must be a JSON object.",
                400,
            )
        genre = payload.get("genre")
        preference = payload.get("preference")
        if not isinstance(genre, str) or not genre.strip() or len(genre) > 64:
            return _api_error(
                "invalid_genre",
                "Genre must be a non-empty string of at most 64 characters.",
                400,
            )
        if (
            isinstance(preference, bool)
            or not isinstance(preference, int)
            or preference not in {-1, 1}
        ):
            return _api_error(
                "invalid_preference",
                "Preference must be 1 (like) or -1 (dislike).",
                400,
            )
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            result = user_data_repository.set_genre_preference(
                user, genre.strip(), preference
            )
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "Genre preference could not be saved.",
                503,
            )
        return jsonify(result or {"genre": genre.strip(), "preference": preference})

    @app.delete("/api/me/preferences/genres")
    def delete_genre_preference():
        payload = request.get_json(silent=True) if request.is_json else None
        genre = payload.get("genre") if isinstance(payload, dict) else None
        if not isinstance(genre, str) or not genre.strip() or len(genre) > 64:
            return _api_error(
                "invalid_genre",
                "Genre must be a non-empty string of at most 64 characters.",
                400,
            )
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            removed = user_data_repository.delete_genre_preference(
                user, genre.strip()
            )
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "Genre preference could not be deleted.",
                503,
            )
        return jsonify({"genre": genre.strip(), "removed": removed})

    @app.delete("/api/me/preferences")
    def delete_my_preferences():
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            user_data_repository.delete_user_preferences(user)
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "User preferences could not be deleted.",
                503,
            )
        return jsonify({"deleted": True})

    @app.get("/api/me/watchlist")
    def get_my_watchlist():
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            return jsonify(
                {"movies": user_data_repository.get_watchlist(user)}
            )
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "Watchlist is temporarily unavailable.",
                503,
            )
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Movie metadata is temporarily unavailable.",
                503,
            )

    @app.post("/api/me/watchlist")
    def add_my_watchlist_movie():
        payload = request.get_json(silent=True) if request.is_json else None
        movie_id = payload.get("movie_id") if isinstance(payload, dict) else None
        if (
            isinstance(movie_id, bool)
            or not isinstance(movie_id, int)
            or movie_id <= 0
        ):
            return _api_error(
                "invalid_movie_id",
                "movie_id must be a positive integer.",
                400,
            )
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            added = user_data_repository.add_to_watchlist(user, movie_id)
            if not added and app.extensions["movie_repository"].get_movie_details(
                movie_id
            ) is None:
                return _api_error(
                    "movie_not_found",
                    "Movie was not found.",
                    404,
                )
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "Watchlist update could not be completed.",
                503,
            )
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Movie metadata is temporarily unavailable.",
                503,
            )
        return jsonify({"tmdb_id": movie_id, "added": added}), (
            201 if added else 200
        )

    @app.delete("/api/me/watchlist/<int:movie_id>")
    def remove_my_watchlist_movie(movie_id):
        if movie_id <= 0:
            return _api_error("invalid_movie_id", "Movie ID must be positive.", 400)
        user, user_data_repository, error_response = authenticated_user_context()
        if error_response:
            return error_response
        try:
            removed = user_data_repository.remove_from_watchlist(
                user, movie_id
            )
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "Watchlist update could not be completed.",
                503,
            )
        return jsonify({"tmdb_id": movie_id, "removed": removed})

    @app.post("/api/recommendations/personalized")
    def personalized_recommendations():
        if not request.is_json:
            return _api_error(
                "invalid_content_type",
                "Content-Type must be application/json.",
                400,
            )
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _api_error(
                "invalid_request",
                "Request body must be a JSON object.",
                400,
            )
        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            return _api_error(
                "invalid_query", "Query must be a non-empty string.", 400
            )
        query = query.strip()
        if len(query) > app.config["MAX_QUERY_LENGTH"]:
            return _api_error(
                "query_too_long", "Query exceeds the maximum length.", 400
            )
        method = payload.get("method", "hybrid")
        if not isinstance(method, str) or method not in {
            "tfidf",
            "semantic",
            "hybrid",
        }:
            return _api_error(
                "invalid_method",
                "Method must be tfidf, semantic, or hybrid.",
                400,
            )
        limit = payload.get("limit", 10)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= app.config["MAX_SEARCH_LIMIT"]
        ):
            return _api_error(
                "invalid_limit",
                f"Limit must be between 1 and {app.config['MAX_SEARCH_LIMIT']}.",
                400,
            )
        user, _, error_response = authenticated_user_context()
        if error_response:
            return error_response
        recommender = app.extensions["personalized_recommendation_service"]
        if recommender is None:
            return _api_error(
                "recommendations_unavailable",
                "Preference-aware recommendations are not configured.",
                503,
            )
        try:
            movies = recommender.recommend(user, query, method, limit)
        except ToolExecutionError as error:
            return _api_error(error.code, str(error), error.status)
        except UserRepositoryError:
            return _api_error(
                "user_data_unavailable",
                "Personal preferences are temporarily unavailable.",
                503,
            )
        except RepositoryError:
            return _api_error(
                "database_unavailable",
                "Movie metadata is temporarily unavailable.",
                503,
            )
        return jsonify({"movies": movies, "retrieval_method": method})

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
