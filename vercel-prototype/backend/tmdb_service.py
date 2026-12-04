import math
import re
import time
from datetime import date

import httpx


class TmdbError(RuntimeError):
    pass


class TmdbNotConfigured(TmdbError):
    pass


class TmdbUnavailable(TmdbError):
    pass


class TmdbService:
    def __init__(
        self,
        api_key: str | None,
        read_access_token: str | None = None,
        base_url: str = "https://api.themoviedb.org/3",
        client=None,
        timeout_seconds: float = 8.0,
        sleep=time.sleep,
    ):
        self.api_key = api_key
        self.read_access_token = read_access_token
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout_seconds)
        self.sleep = sleep

    def get_movie(self, tmdb_id: int) -> dict | None:
        if (
            not isinstance(tmdb_id, int)
            or isinstance(tmdb_id, bool)
            or tmdb_id <= 0
        ):
            raise ValueError("TMDB movie ID must be a positive integer.")
        if not self._configured:
            raise TmdbNotConfigured("TMDB credentials are not configured.")

        response = self._get_with_retries(tmdb_id)
        if response.status_code == 404:
            return None
        if response.status_code in {401, 403}:
            raise TmdbNotConfigured(
                "TMDB rejected the configured credentials."
            )
        if response.status_code >= 400:
            raise TmdbUnavailable("TMDB could not complete the request.")
        try:
            payload = response.json()
        except ValueError:
            raise TmdbUnavailable(
                "TMDB returned invalid movie metadata."
            ) from None
        payload_id = payload.get("id") if isinstance(payload, dict) else None
        if (
            isinstance(payload_id, bool)
            or not isinstance(payload_id, int)
            or payload_id != tmdb_id
        ):
            raise TmdbUnavailable("TMDB returned invalid movie metadata.")
        return self._normalize_movie(payload)

    def _get_with_retries(self, tmdb_id: int):
        headers = {"Accept": "application/json"}
        parameters = {}
        if (
            isinstance(self.read_access_token, str)
            and self.read_access_token.strip()
        ):
            headers["Authorization"] = f"Bearer {self.read_access_token.strip()}"
        else:
            parameters["api_key"] = self.api_key
        for attempt in range(3):
            try:
                response = self.client.get(
                    f"{self.base_url}/movie/{tmdb_id}",
                    params=parameters,
                    headers=headers,
                )
            except httpx.TimeoutException:
                if attempt == 2:
                    raise TmdbUnavailable(
                        "TMDB request timed out."
                    ) from None
                self.sleep(0.1 * (2**attempt))
                continue
            except httpx.RequestError:
                if attempt == 2:
                    raise TmdbUnavailable(
                        "TMDB is temporarily unavailable."
                    ) from None
                self.sleep(0.1 * (2**attempt))
                continue

            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 2:
                    return response
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = min(max(float(retry_after), 0.0), 2.0)
                except (TypeError, ValueError):
                    delay = 0.1 * (2**attempt)
                self.sleep(delay)
                continue
            return response
        raise TmdbUnavailable("TMDB is temporarily unavailable.")

    @property
    def _configured(self) -> bool:
        return bool(
            (
                isinstance(self.read_access_token, str)
                and self.read_access_token.strip()
            )
            or (isinstance(self.api_key, str) and self.api_key.strip())
        )

    @classmethod
    def _normalize_movie(cls, payload: dict) -> dict:
        genres = payload.get("genres")
        if not isinstance(genres, list):
            genres = []
        genre_names = []
        genre_ids = []
        for genre in genres:
            if not isinstance(genre, dict):
                continue
            name = genre.get("name")
            genre_id = genre.get("id")
            if isinstance(name, str) and name.strip():
                genre_names.append(name.strip()[:80])
            if (
                isinstance(genre_id, int)
                and not isinstance(genre_id, bool)
                and genre_id > 0
                and genre_id <= 9223372036854775807
            ):
                genre_ids.append(genre_id)

        average = cls._finite_float(payload.get("vote_average"))
        if average is not None and not 0 <= average <= 10:
            average = None
        popularity = cls._finite_float(payload.get("popularity"))
        if popularity is not None and popularity < 0:
            popularity = None
        vote_count = payload.get("vote_count")
        if (
            isinstance(vote_count, bool)
            or not isinstance(vote_count, int)
            or vote_count < 0
            or vote_count > 9223372036854775807
        ):
            vote_count = 0

        release_date = payload.get("release_date")
        if isinstance(release_date, str) and release_date:
            try:
                release_date = date.fromisoformat(release_date).isoformat()
            except ValueError:
                release_date = None
        else:
            release_date = None

        return {
            "tmdb_id": int(payload["id"]),
            "tmdb_title": cls._text(payload.get("title"), 500),
            "tmdb_overview": cls._text(payload.get("overview"), 5000),
            "tmdb_genres": ", ".join(dict.fromkeys(genre_names)),
            "genre_ids": list(dict.fromkeys(genre_ids)),
            "poster_path": cls._safe_image_path(payload.get("poster_path")),
            "backdrop_path": cls._safe_image_path(
                payload.get("backdrop_path")
            ),
            "release_date": release_date,
            "vote_average": average,
            "vote_count": vote_count,
            "popularity": popularity,
        }

    @staticmethod
    def _finite_float(value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _text(value, max_length: int) -> str:
        if not isinstance(value, str):
            return ""
        return " ".join(value.split())[:max_length]

    @staticmethod
    def _safe_image_path(value):
        if (
            not isinstance(value, str)
            or not value.startswith("/")
            or value.startswith("//")
        ):
            return None
        if ".." in value or not re.fullmatch(r"/[A-Za-z0-9._/-]+", value):
            return None
        return value
