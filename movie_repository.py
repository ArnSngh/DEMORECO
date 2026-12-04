import logging
import re
from contextlib import contextmanager
from threading import Lock
from typing import Callable
from urllib.parse import parse_qs, unquote, urlsplit

from embedding_service import normalize_embedding


LOGGER = logging.getLogger(__name__)


class RepositoryError(RuntimeError):
    pass


class PostgresMovieEmbeddingRepository:
    def __init__(
        self,
        database_url: str | None,
        dimension: int = 384,
        connection_factory: Callable | None = None,
        pool_factory: Callable | None = None,
    ):
        self.database_url = database_url
        self.dimension = dimension
        self.connection_factory = connection_factory
        self._pool_factory = pool_factory
        self._pool = None
        self._pool_lock = Lock()

    def _validate_database_url(self) -> None:
        if not self.database_url:
            raise RepositoryError(
                "DATABASE_URL is not configured; check dotenv loading."
            )
        try:
            parsed = urlsplit(self.database_url)
            valid_scheme = parsed.scheme.lower() in {"postgres", "postgresql"}
            valid_host = bool(parsed.hostname)
            parsed_port = parsed.port
        except ValueError:
            raise RepositoryError(
                "DATABASE_URL is malformed; connection details are redacted."
            ) from None

        if not valid_scheme or not valid_host:
            raise RepositoryError(
                "DATABASE_URL must be a PostgreSQL URI with a host; "
                "connection details are redacted."
            )
        if parsed_port is not None and not 1 <= parsed_port <= 65535:
            raise RepositoryError(
                "DATABASE_URL contains an invalid port; connection details are redacted."
            )

    @contextmanager
    def _connection(self):
        self._validate_database_url()

        if self.connection_factory is not None:
            with self.connection_factory() as connection:
                yield connection
            return

        try:
            import psycopg
            from psycopg_pool import ConnectionPool, PoolTimeout
        except ImportError as error:
            raise RepositoryError(
                "The PostgreSQL driver or connection pool is not installed."
            ) from error

        try:
            pool = self._get_pool(
                self._pool_factory or ConnectionPool,
                ConnectionPool.check_connection,
            )
            with pool.connection() as connection:
                yield connection
        except PoolTimeout:
            LOGGER.error("PostgreSQL connection pool checkout timed out.")
            raise RepositoryError(
                "PostgreSQL connection pool is busy; try again."
            ) from None
        except psycopg.Error as error:
            diagnostic = self._safe_diagnostic(error, self.database_url)
            LOGGER.error("PostgreSQL operation failed: %s", diagnostic)
            raise RepositoryError(
                f"PostgreSQL operation failed: {diagnostic}"
            ) from None

    def _get_pool(self, pool_factory, connection_check):
        if self._pool is None:
            with self._pool_lock:
                if self._pool is None:
                    self._pool = pool_factory(
                        conninfo=self.database_url,
                        kwargs={
                            "sslmode": "require",
                            "connect_timeout": 10,
                        },
                        check=connection_check,
                        min_size=1,
                        max_size=2,
                        timeout=10,
                        open=False,
                    )
                    self._pool.open(wait=False)
        return self._pool

    def ping(self) -> None:
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1", ())

    def _safe_diagnostic(self, error: Exception, database_url: str) -> str:
        sqlstate = getattr(error, "sqlstate", None)
        if not isinstance(sqlstate, str) or not re.fullmatch(
            r"[0-9A-Z]{5}", sqlstate
        ):
            sqlstate = "unavailable"
        message = self._redact_error_message(str(error), database_url)
        config_checks = self._safe_connection_config_checks(database_url)
        return (
            f"{type(error).__name__} (SQLSTATE {sqlstate}): "
            f"{message}; {config_checks}"
        )

    @staticmethod
    def _redact_error_message(message: str, database_url: str) -> str:
        try:
            parsed = urlsplit(database_url)
            query = parse_qs(parsed.query, keep_blank_values=True)
        except ValueError:
            return "driver error message redacted because the URI is malformed"

        values_to_redact = {
            database_url,
            parsed.netloc,
            parsed.hostname or "",
            parsed.username or "",
            unquote(parsed.username or ""),
            parsed.password or "",
            unquote(parsed.password or ""),
            unquote(parsed.path.lstrip("/")),
        }
        for key in ("host", "user", "username", "password", "dbname"):
            values_to_redact.update(unquote(value) for value in query.get(key, []))

        for value in sorted(
            (value for value in values_to_redact if value),
            key=len,
            reverse=True,
        ):
            message = re.sub(
                re.escape(value),
                "[REDACTED]",
                message,
                flags=re.IGNORECASE,
            )

        message = re.sub(
            r"(?i)(\bport\s*[:=]?\s*)['\"]?\d+['\"]?",
            r"\1[REDACTED]",
            message,
        )
        message = re.sub(
            r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
            "[IP REDACTED]",
            message,
        )
        message = re.sub(
            r"(?<![\w:])(?:[0-9a-fA-F]{1,4}:){2,}[0-9a-fA-F:.]+(?![\w:])",
            "[IP REDACTED]",
            message,
        )
        return " ".join(message.split())[:600] or "empty driver error message"

    @staticmethod
    def _safe_connection_config_checks(database_url: str) -> str:
        try:
            parsed = urlsplit(database_url)
            host = (parsed.hostname or "").lower()
            username = unquote(parsed.username or "")
            port = parsed.port or 5432
        except ValueError:
            return "connection configuration checks unavailable; sslmode=require"

        pooler_hostname_valid = bool(
            re.fullmatch(
                r"aws-\d+-[a-z0-9-]+\.pooler\.supabase\.com",
                host,
            )
        )
        session_pooler_port_valid = port == 5432
        pooler_username_valid = bool(
            re.fullmatch(r"postgres\.[a-z0-9]{20}", username)
        )
        database_path_valid = unquote(parsed.path) == "/postgres"
        return (
            "Session Pooler checks: "
            f"hostname_format_valid={pooler_hostname_valid}, "
            f"port_format_valid={session_pooler_port_valid}, "
            f"username_format_valid={pooler_username_valid}, "
            f"database_path_is_postgres={database_path_valid}, "
            "sslmode=require (forced)"
        )

    def search(
        self, embedding, model_id: str, limit: int = 10
    ) -> list[dict]:
        if limit <= 0:
            return []
        vector_literal = self._vector_literal(embedding)
        query = """
            SELECT m.tmdb_id, m.title, m.genres, m.overview,
                   1 - (e.embedding <=> %s::vector) AS similarity
            FROM movie_embeddings AS e
            JOIN movies AS m ON m.tmdb_id = e.tmdb_id
            WHERE e.model_id = %s
            ORDER BY e.embedding <=> %s::vector ASC, m.tmdb_id ASC
            LIMIT %s
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (vector_literal, model_id, vector_literal, limit),
                )
                rows = self._fetch_dicts(cursor)

        return [
            {
                **row,
                "tmdb_id": int(row["tmdb_id"]),
                "similarity": float(row["similarity"]),
                "score": float(row["similarity"]),
            }
            for row in rows
        ]

    def get_movie_details(self, tmdb_id: int) -> dict | None:
        if (
            isinstance(tmdb_id, bool)
            or not isinstance(tmdb_id, int)
            or tmdb_id <= 0
        ):
            return None
        query = """
            SELECT tmdb_id, title, genres, overview
            FROM movies
            WHERE tmdb_id = %s
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (tmdb_id,))
                rows = self._fetch_dicts(cursor)
        if not rows:
            return None
        rows[0]["tmdb_id"] = int(rows[0]["tmdb_id"])
        return rows[0]

    def get_movies_by_ids(self, tmdb_ids: list[int]) -> list[dict]:
        unique_ids = list(
            dict.fromkeys(
                movie_id
                for movie_id in tmdb_ids
                if isinstance(movie_id, int)
                and not isinstance(movie_id, bool)
                and movie_id > 0
            )
        )
        if not unique_ids:
            return []
        query = """
            SELECT tmdb_id, title, genres, overview
            FROM movies
            WHERE tmdb_id = ANY(%s)
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (unique_ids,))
                rows = self._fetch_dicts(cursor)
        movies_by_id = {int(row["tmdb_id"]): row for row in rows}
        return [
            movies_by_id[movie_id]
            for movie_id in unique_ids
            if movie_id in movies_by_id
        ]

    def get_movie_with_metadata(self, tmdb_id: int) -> dict | None:
        rows = self.get_movies_with_metadata_by_ids([tmdb_id])
        return rows[0] if rows else None

    def get_movies_with_metadata_by_ids(
        self, tmdb_ids: list[int]
    ) -> list[dict]:
        unique_ids = list(
            dict.fromkeys(
                movie_id
                for movie_id in tmdb_ids
                if isinstance(movie_id, int)
                and not isinstance(movie_id, bool)
                and movie_id > 0
            )
        )
        if not unique_ids:
            return []
        query = """
            SELECT tmdb_id, title, genres, overview, tmdb_title,
                   tmdb_overview, tmdb_genres, genre_ids, poster_path,
                   backdrop_path, release_date, vote_average, vote_count,
                   popularity, tmdb_metadata_updated_at
            FROM movies
            WHERE tmdb_id = ANY(%s)
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (unique_ids,))
                rows = self._fetch_dicts(cursor)
        movies_by_id = {int(row["tmdb_id"]): row for row in rows}
        return [
            movies_by_id[movie_id]
            for movie_id in unique_ids
            if movie_id in movies_by_id
        ]

    def list_movies(
        self,
        limit: int = 20,
        genre_id: int | None = None,
        year: int | None = None,
    ) -> list[dict]:
        if limit <= 0:
            return []
        query = """
            SELECT tmdb_id, title, genres, overview, tmdb_title,
                   tmdb_overview, tmdb_genres, genre_ids, poster_path,
                   backdrop_path, release_date, vote_average, vote_count,
                   popularity, tmdb_metadata_updated_at
            FROM movies
            WHERE (%s::BIGINT IS NULL OR %s = ANY(genre_ids))
              AND (%s::INTEGER IS NULL OR EXTRACT(YEAR FROM release_date) = %s)
            ORDER BY popularity DESC NULLS LAST,
                     vote_average DESC NULLS LAST,
                     tmdb_id
            LIMIT %s
        """
        parameters = (genre_id, genre_id, year, year, limit)
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, parameters)
                return self._fetch_dicts(cursor)

    def update_tmdb_metadata(self, movie: dict) -> bool:
        query = """
            UPDATE movies
            SET tmdb_title = %s,
                tmdb_overview = %s,
                tmdb_genres = %s,
                genre_ids = %s,
                poster_path = %s,
                backdrop_path = %s,
                release_date = %s,
                vote_average = %s,
                vote_count = %s,
                popularity = %s,
                tmdb_metadata_updated_at = now()
            WHERE tmdb_id = %s
            RETURNING tmdb_id
        """
        parameters = (
            movie["tmdb_title"],
            movie["tmdb_overview"],
            movie["tmdb_genres"],
            movie["genre_ids"],
            movie["poster_path"],
            movie["backdrop_path"],
            movie["release_date"],
            movie["vote_average"],
            movie["vote_count"],
            movie["popularity"],
            movie["tmdb_id"],
        )
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, parameters)
                return bool(cursor.fetchall())

    def list_tmdb_refresh_candidates(
        self, limit: int = 100, stale_days: int = 30
    ) -> list[int]:
        if limit <= 0 or stale_days < 0:
            return []
        query = """
            SELECT tmdb_id
            FROM movies
            WHERE tmdb_metadata_updated_at IS NULL
               OR tmdb_metadata_updated_at < now() - (%s * INTERVAL '1 day')
            ORDER BY tmdb_metadata_updated_at NULLS FIRST, tmdb_id
            LIMIT %s
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (stale_days, limit))
                return [int(row[0]) for row in cursor.fetchall()]

    def existing_embedding_hashes(
        self, tmdb_ids: list[int], model_id: str
    ) -> dict[int, str]:
        if not tmdb_ids:
            return {}
        query = """
            SELECT tmdb_id, content_hash
            FROM movie_embeddings
            WHERE tmdb_id = ANY(%s) AND model_id = %s
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (tmdb_ids, model_id))
                rows = cursor.fetchall()
        return {int(tmdb_id): content_hash for tmdb_id, content_hash in rows}

    def delete_embeddings(self, tmdb_ids: list[int], model_id: str) -> None:
        if not tmdb_ids:
            return
        query = """
            DELETE FROM movie_embeddings
            WHERE tmdb_id = ANY(%s) AND model_id = %s
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (tmdb_ids, model_id))

    def upsert_movies(self, movies: list[dict]) -> None:
        if not movies:
            return
        query = """
            INSERT INTO movies (tmdb_id, title, genres, overview, updated_at)
            VALUES (%s, %s, %s, %s, now())
            ON CONFLICT (tmdb_id) DO UPDATE SET
                title = EXCLUDED.title,
                genres = EXCLUDED.genres,
                overview = EXCLUDED.overview,
                updated_at = now()
        """
        parameters = [
            (
                movie["tmdb_id"],
                movie["title"],
                movie["genres"],
                movie["overview"],
            )
            for movie in movies
        ]
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(query, parameters)

    def upsert_embeddings(self, embeddings: list[dict], model_id: str) -> None:
        if not embeddings:
            return
        query = """
            INSERT INTO movie_embeddings
                (tmdb_id, model_id, embedding, content_hash, created_at, updated_at)
            VALUES (%s, %s, %s::vector, %s, now(), now())
            ON CONFLICT (tmdb_id, model_id) DO UPDATE SET
                embedding = EXCLUDED.embedding,
                content_hash = EXCLUDED.content_hash,
                updated_at = now()
            WHERE movie_embeddings.content_hash IS DISTINCT FROM EXCLUDED.content_hash
        """
        parameters = [
            (
                movie["tmdb_id"],
                model_id,
                self._vector_literal(movie["embedding"]),
                movie["content_hash"],
            )
            for movie in embeddings
        ]
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(query, parameters)

    def _vector_literal(self, embedding) -> str:
        normalized = normalize_embedding(embedding, self.dimension)
        return "[" + ",".join(format(float(value), ".9g") for value in normalized) + "]"

    @staticmethod
    def _fetch_dicts(cursor) -> list[dict]:
        columns = [
            column.name if hasattr(column, "name") else column[0]
            for column in cursor.description
        ]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
