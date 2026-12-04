from datetime import date, datetime
from numbers import Integral

from tmdb_service import TmdbNotConfigured, TmdbUnavailable


class MovieCatalogUnavailable(RuntimeError):
    pass


class MovieCatalogService:
    def __init__(
        self,
        movie_repository,
        recommender_service,
        semantic_search_service=None,
        hybrid_recommendation_service=None,
        tmdb_service=None,
        candidate_limit: int = 50,
        max_query_length: int = 200,
    ):
        self.movie_repository = movie_repository
        self.recommender_service = recommender_service
        self.semantic_search_service = semantic_search_service
        self.hybrid_recommendation_service = hybrid_recommendation_service
        self.tmdb_service = tmdb_service
        self.candidate_limit = candidate_limit
        self.max_query_length = max_query_length

    def search(
        self,
        query: str = "",
        method: str = "hybrid",
        limit: int = 20,
        genre_id: int | None = None,
        year: int | None = None,
    ) -> list[dict]:
        if not query.strip():
            return self.movie_repository.list_movies(
                limit=limit,
                genre_id=genre_id,
                year=year,
            )
        if method == "tfidf":
            candidates = self.recommender_service.search_by_query(
                query, self.candidate_limit
            )
        elif method == "semantic":
            if self.semantic_search_service is None:
                raise MovieCatalogUnavailable(
                    "Semantic search is not configured."
                )
            candidates = self.semantic_search_service.search(
                query, self.candidate_limit
            )
        elif method == "hybrid":
            if self.hybrid_recommendation_service is None:
                raise MovieCatalogUnavailable(
                    "Hybrid search is not configured."
                )
            candidates = self.hybrid_recommendation_service.recommend(
                query, self.candidate_limit
            )
        else:
            raise ValueError("Unsupported movie retrieval method.")

        candidate_ids = [
            self._movie_id(item.get("tmdb_id")) for item in candidates
        ]
        candidate_ids = [movie_id for movie_id in candidate_ids if movie_id]
        if not candidate_ids:
            return []
        movies = self.movie_repository.get_movies_with_metadata_by_ids(
            candidate_ids
        )
        movies_by_id = {int(movie["tmdb_id"]): movie for movie in movies}
        ranked = []
        seen_movie_ids = set()
        for candidate in candidates:
            movie_id = self._movie_id(candidate.get("tmdb_id"))
            movie = movies_by_id.get(movie_id)
            if (
                movie is None
                or movie_id in seen_movie_ids
                or not self._matches_filters(movie, genre_id, year)
            ):
                continue
            seen_movie_ids.add(movie_id)
            record = dict(movie)
            score = candidate.get("score", candidate.get("similarity"))
            if score is not None:
                record["score"] = float(score)
            ranked.append(record)
            if len(ranked) >= limit:
                break
        return ranked

    def get_movie_details(self, tmdb_id: int) -> dict | None:
        movie = self.movie_repository.get_movie_with_metadata(tmdb_id)
        if movie is None:
            return None
        if (
            self.tmdb_service is None
            or movie.get("tmdb_metadata_updated_at") is not None
        ):
            return movie
        try:
            metadata = self.tmdb_service.get_movie(tmdb_id)
        except TmdbNotConfigured as error:
            raise MovieCatalogUnavailable(str(error)) from None
        except TmdbUnavailable as error:
            raise MovieCatalogUnavailable(str(error)) from None
        if metadata is None:
            return movie
        if not self.movie_repository.update_tmdb_metadata(metadata):
            return None
        return self.movie_repository.get_movie_with_metadata(tmdb_id)

    def recommend_similar(
        self,
        tmdb_id: int,
        method: str = "hybrid",
        limit: int = 10,
    ) -> list[dict]:
        movie = self.get_movie_details(tmdb_id)
        if movie is None:
            return []
        query = " ".join(
            str(movie.get(field) or "").strip()
            for field in (
                "tmdb_title",
                "title",
                "tmdb_genres",
                "genres",
                "tmdb_overview",
                "overview",
            )
            if str(movie.get(field) or "").strip()
        )[: self.max_query_length]
        results = self.search(
            query=query,
            method=method,
            limit=min(self.candidate_limit, limit + 1),
        )
        return [
            result for result in results if int(result["tmdb_id"]) != tmdb_id
        ][:limit]

    @staticmethod
    def _movie_id(value) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, Integral) and value > 0:
            return int(value)
        if isinstance(value, float) and value.is_integer() and value > 0:
            return int(value)
        return None

    @staticmethod
    def _matches_filters(movie: dict, genre_id, year) -> bool:
        if genre_id is not None:
            genre_ids = movie.get("genre_ids") or []
            if genre_id not in genre_ids:
                return False
        if year is not None:
            release_date = movie.get("release_date")
            if isinstance(release_date, (date, datetime)):
                release_year = release_date.year
            elif isinstance(release_date, str) and len(release_date) >= 4:
                release_year = release_date[:4]
            else:
                return False
            if str(release_year) != str(year):
                return False
        return True
