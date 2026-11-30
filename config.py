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
    MOVIES_CSV = _movies_csv
    MAX_CONTENT_LENGTH = 16 * 1024
    MAX_QUERY_LENGTH = 200
