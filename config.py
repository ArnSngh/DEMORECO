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
