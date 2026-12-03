import base64
import binascii
import json
import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
_movies_csv = Path(os.getenv("MOVIES_CSV", "data/movies.csv")).expanduser()
if not _movies_csv.is_absolute():
    _movies_csv = BASE_DIR / _movies_csv


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _is_public_supabase_key(value: str | None) -> bool:
    if not isinstance(value, str):
        return False
    value = value.strip()
    if value.startswith("sb_publishable_"):
        return bool(value.removeprefix("sb_publishable_"))
    if value.startswith("sb_secret_"):
        return False

    segments = value.split(".")
    if len(segments) != 3:
        return False
    encoded_payload = segments[1]
    try:
        payload = base64.urlsafe_b64decode(
            encoded_payload + "=" * (-len(encoded_payload) % 4)
        )
        claims = json.loads(payload)
    except (ValueError, TypeError, binascii.Error, UnicodeDecodeError):
        return False
    return isinstance(claims, dict) and claims.get("role") == "anon"


def resolve_supabase_public_key(
    publishable_key: str | None, anon_key: str | None
) -> str | None:
    for candidate in (publishable_key, anon_key):
        if _is_public_supabase_key(candidate):
            return candidate.strip()
    return None


_supabase_publishable_key = resolve_supabase_public_key(
    os.getenv("SUPABASE_PUBLISHABLE_KEY"), None
)
_supabase_public_key = resolve_supabase_public_key(
    _supabase_publishable_key, os.getenv("SUPABASE_ANON_KEY")
)


class Config:
    DEBUG = _env_bool("FLASK_DEBUG", default=False)
    HOST = os.getenv("FLASK_HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", "5001"))
    SECRET_KEY = os.getenv("SECRET_KEY")
    DATABASE_URL = os.getenv("DATABASE_URL")
    MOVIES_CSV = _movies_csv
    MAX_CONTENT_LENGTH = 16 * 1024
    MAX_QUERY_LENGTH = 200
    MAX_SEARCH_LIMIT = 50
    CORS_ALLOWED_ORIGINS = os.getenv("CORS_ALLOWED_ORIGINS", "")
    TRUST_PROXY_HEADERS = _env_bool("TRUST_PROXY_HEADERS", default=False)
    API_RATE_LIMIT_PER_MINUTE = int(
        os.getenv("API_RATE_LIMIT_PER_MINUTE", "120")
    )
    AGENT_RATE_LIMIT_PER_MINUTE = int(
        os.getenv("AGENT_RATE_LIMIT_PER_MINUTE", "10")
    )
    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_MODEL_REVISION = os.getenv(
        "EMBEDDING_MODEL_REVISION",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )
    EMBEDDING_DIMENSION = 384
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    SEMANTIC_CANDIDATE_LIMIT = int(os.getenv("SEMANTIC_CANDIDATE_LIMIT", "50"))
    HYBRID_TFIDF_WEIGHT = float(os.getenv("HYBRID_TFIDF_WEIGHT", "0.5"))
    HYBRID_SEMANTIC_WEIGHT = float(os.getenv("HYBRID_SEMANTIC_WEIGHT", "0.5"))
    HYBRID_RRF_K = int(os.getenv("HYBRID_RRF_K", "60"))
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL")
    GROQ_TIMEOUT_SECONDS = os.getenv("GROQ_TIMEOUT_SECONDS", "20")
    AGENT_MAX_TOOL_ITERATIONS = os.getenv("AGENT_MAX_TOOL_ITERATIONS", "4")
    SUPABASE_URL = os.getenv("SUPABASE_URL")
    SUPABASE_PUBLISHABLE_KEY = _supabase_public_key
    SUPABASE_ANON_KEY = _supabase_public_key
    SUPABASE_AUTH_TIMEOUT_SECONDS = os.getenv(
        "SUPABASE_AUTH_TIMEOUT_SECONDS", "5"
    )
    TMDB_API_KEY = os.getenv("TMDB_API_KEY")
    TMDB_API_READ_ACCESS_TOKEN = os.getenv("TMDB_API_READ_ACCESS_TOKEN")
    TMDB_API_BASE_URL = "https://api.themoviedb.org/3"
    MAX_AGENT_MESSAGE_LENGTH = 2000
    MAX_AGENT_MOVIE_LIMIT = 10
