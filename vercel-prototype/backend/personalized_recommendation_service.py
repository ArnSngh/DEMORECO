import re

from agent_tools import MovieAgentTools


class PreferenceAwareRecommendationService:
    def __init__(
        self,
        recommender_service,
        semantic_search_service,
        hybrid_recommendation_service,
        movie_repository,
        user_repository,
        candidate_limit: int = 50,
        max_query_length: int = 200,
    ):
        self.movie_tools = MovieAgentTools(
            recommender_service,
            semantic_search_service,
            hybrid_recommendation_service,
            movie_repository,
            max_limit=candidate_limit,
            max_query_length=max_query_length,
        )
        self.user_repository = user_repository
        self.candidate_limit = candidate_limit

    def recommend(
        self,
        user,
        query: str,
        method: str = "hybrid",
        limit: int = 10,
    ) -> list[dict]:
        candidates = self.movie_tools.execute(
            "search_movies",
            {
                "query": query,
                "method": method,
                "limit": self.candidate_limit,
            },
        )["movies"]
        return self.rerank_candidates(user, candidates, limit)

    def rerank_candidates(
        self, user, candidates: list[dict], limit: int
    ) -> list[dict]:
        preferences = self.user_repository.get_user_preferences(user)
        watchlist_ids = {
            int(movie["tmdb_id"])
            for movie in self.user_repository.get_watchlist(user)
            if movie.get("tmdb_id") is not None
        }

        liked_movie_ids = set()
        disliked_movie_ids = set()
        not_interested_movie_ids = set()
        liked_genres = set()
        disliked_genres = set()
        liked_genre_labels = {}
        for preference in preferences["movie_preferences"]:
            movie_id = int(preference["tmdb_id"])
            genres = self._extract_genres(preference.get("genres", ""))
            if preference["preference"] > 0:
                liked_movie_ids.add(movie_id)
                liked_genres.update(genres)
                for genre in self._genre_labels(preference.get("genres", "")):
                    liked_genre_labels.setdefault(
                        self._normalize_genre(genre), genre
                    )
            elif preference["preference"] == -2:
                not_interested_movie_ids.add(movie_id)
            else:
                disliked_movie_ids.add(movie_id)
                disliked_genres.update(genres)

        explicit_genres = {
            self._normalize_genre(item["genre"]): item
            for item in preferences["genre_preferences"]
        }
        for normalized_genre, item in explicit_genres.items():
            preference_value = int(item["preference"])
            if preference_value > 0:
                liked_genres.add(normalized_genre)
                disliked_genres.discard(normalized_genre)
                liked_genre_labels[normalized_genre] = item["genre"]
            else:
                disliked_genres.add(normalized_genre)
                liked_genres.discard(normalized_genre)
                liked_genre_labels.pop(normalized_genre, None)

        ranked = []
        count = len(candidates)
        for rank, movie in enumerate(candidates, start=1):
            movie_id = int(movie["tmdb_id"])
            if (
                movie_id in disliked_movie_ids
                or movie_id in not_interested_movie_ids
                or movie_id in watchlist_ids
            ):
                continue
            genres = self._extract_genres(movie.get("genres", ""))
            matching_likes = len(genres & liked_genres)
            matching_dislikes = len(genres & disliked_genres)
            matching_genre_labels = sorted(
                liked_genre_labels[genre]
                for genre in genres & liked_genres
                if genre in liked_genre_labels
            )
            adjustment = (
                0.3 * (movie_id in liked_movie_ids)
                + 0.1 * matching_likes
                - 0.2 * matching_dislikes
            )
            base_score = 1.0 - (rank - 1) / max(count, 1)
            if matching_genre_labels:
                reason = (
                    "Matches your saved preference for "
                    + ", ".join(matching_genre_labels)
                    + "."
                )
            elif movie_id in liked_movie_ids:
                reason = "You liked this movie previously."
            else:
                reason = "Matched your request in the movie catalog."
            ranked.append(
                {
                    **movie,
                    "base_score": base_score,
                    "preference_adjustment": adjustment,
                    "score": base_score + adjustment,
                    "recommendation_reason": reason,
                }
            )

        ranked.sort(
            key=lambda movie: (
                -movie["score"],
                -movie["base_score"],
                int(movie["tmdb_id"]),
            )
        )
        return ranked[:limit]

    @classmethod
    def _genre_labels(cls, value) -> set[str]:
        if isinstance(value, list):
            return {
                item.get("name", "") if isinstance(item, dict) else str(item)
                for item in value
            }
        if isinstance(value, str):
            extracted_names = re.findall(
                r"""['"]name['"]\s*:\s*['"]([^'"]+)['"]""",
                value,
                flags=re.IGNORECASE,
            )
            if extracted_names:
                return set(extracted_names)
            return {
                part.strip()
                for part in re.split(r"[,|/]", value)
                if part.strip()
            }
        return set()

    @classmethod
    def _extract_genres(cls, value) -> set[str]:
        if isinstance(value, list):
            names = [
                item.get("name", "") if isinstance(item, dict) else str(item)
                for item in value
            ]
            return {cls._normalize_genre(name) for name in names if name}
        if not isinstance(value, str) or not value.strip():
            return set()
        extracted_names = re.findall(
            r"""['"]name['"]\s*:\s*['"]([^'"]+)['"]""",
            value,
            flags=re.IGNORECASE,
        )
        if extracted_names:
            return {cls._normalize_genre(name) for name in extracted_names}
        parts = re.split(r"[,|/]", value)
        return {cls._normalize_genre(part) for part in parts if part.strip()}

    @staticmethod
    def _normalize_genre(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip().casefold()
