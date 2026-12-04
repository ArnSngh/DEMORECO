import httpx


class UserRepositoryError(RuntimeError):
    pass


class SupabaseUserRepository:
    def __init__(
        self,
        supabase_url: str,
        anon_key: str,
        movie_repository,
        client=None,
        timeout_seconds: float = 5.0,
    ):
        self.base_url = supabase_url.rstrip("/") + "/rest/v1"
        self.anon_key = anon_key
        self.movie_repository = movie_repository
        self.client = client or httpx.Client(timeout=timeout_seconds)

    def get_user_preferences(self, user) -> dict:
        user_preferences = self._request(
            user,
            "GET",
            "user_movie_preferences",
            params={
                "select": "tmdb_id,preference,updated_at",
                "user_id": f"eq.{user.user_id}",
                "order": "updated_at.desc",
            },
        )
        genre_preferences = self._request(
            user,
            "GET",
            "user_genre_preferences",
            params={
                "select": "genre,preference,updated_at",
                "user_id": f"eq.{user.user_id}",
                "order": "genre.asc",
            },
        )
        movie_ids = [
            int(item["tmdb_id"])
            for item in user_preferences
            if item.get("tmdb_id") is not None
        ]
        movies = self.movie_repository.get_movies_with_metadata_by_ids(
            movie_ids
        )
        movies_by_id = {int(movie["tmdb_id"]): movie for movie in movies}
        return {
            "movie_preferences": [
                {
                    **item,
                    **movies_by_id.get(int(item["tmdb_id"]), {}),
                }
                for item in user_preferences
            ],
            "genre_preferences": genre_preferences,
        }

    def set_movie_preference(
        self, user, tmdb_id: int, preference: int
    ) -> dict | None:
        if self.movie_repository.get_movie_details(tmdb_id) is None:
            return None
        rows = self._request(
            user,
            "POST",
            "user_movie_preferences",
            params={
                "on_conflict": "user_id,tmdb_id",
                "select": "tmdb_id,preference,updated_at",
            },
            payload=[
                {
                    "user_id": user.user_id,
                    "tmdb_id": tmdb_id,
                    "preference": preference,
                }
            ],
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows[0] if rows else None

    def delete_movie_preference(self, user, tmdb_id: int) -> bool:
        rows = self._request(
            user,
            "DELETE",
            "user_movie_preferences",
            params={
                "user_id": f"eq.{user.user_id}",
                "tmdb_id": f"eq.{tmdb_id}",
                "select": "tmdb_id",
            },
            prefer="return=representation",
        )
        return bool(rows)

    def set_genre_preference(
        self, user, genre: str, preference: int
    ) -> dict | None:
        rows = self._request(
            user,
            "POST",
            "user_genre_preferences",
            params={
                "on_conflict": "user_id,genre",
                "select": "genre,preference,updated_at",
            },
            payload=[
                {
                    "user_id": user.user_id,
                    "genre": genre,
                    "preference": preference,
                }
            ],
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows[0] if rows else None

    def delete_genre_preference(self, user, genre: str) -> bool:
        rows = self._request(
            user,
            "DELETE",
            "user_genre_preferences",
            params={
                "user_id": f"eq.{user.user_id}",
                "genre": f"eq.{genre}",
                "select": "genre",
            },
            prefer="return=representation",
        )
        return bool(rows)

    def delete_user_preferences(self, user) -> None:
        self._request(
            user,
            "POST",
            "rpc/delete_my_preferences",
            payload={},
        )

    def get_watchlist(self, user) -> list[dict]:
        watchlist_rows = self._request(
            user,
            "GET",
            "user_watchlist",
            params={
                "select": "tmdb_id,created_at",
                "user_id": f"eq.{user.user_id}",
                "order": "created_at.desc",
            },
        )
        movie_ids = [
            int(item["tmdb_id"])
            for item in watchlist_rows
            if item.get("tmdb_id") is not None
        ]
        movies = self.movie_repository.get_movies_with_metadata_by_ids(
            movie_ids
        )
        movies_by_id = {int(movie["tmdb_id"]): movie for movie in movies}
        return [
            {
                **movies_by_id[int(item["tmdb_id"])],
                "created_at": item["created_at"],
            }
            for item in watchlist_rows
            if int(item["tmdb_id"]) in movies_by_id
        ]

    def add_to_watchlist(self, user, tmdb_id: int) -> bool:
        if self.movie_repository.get_movie_details(tmdb_id) is None:
            return False
        rows = self._request(
            user,
            "POST",
            "user_watchlist",
            params={"on_conflict": "user_id,tmdb_id"},
            payload=[{"user_id": user.user_id, "tmdb_id": tmdb_id}],
            prefer="resolution=ignore-duplicates,return=representation",
        )
        return bool(rows)

    def remove_from_watchlist(self, user, tmdb_id: int) -> bool:
        rows = self._request(
            user,
            "DELETE",
            "user_watchlist",
            params={
                "user_id": f"eq.{user.user_id}",
                "tmdb_id": f"eq.{tmdb_id}",
                "select": "tmdb_id",
            },
            prefer="return=representation",
        )
        return bool(rows)

    def _request(
        self,
        user,
        method: str,
        resource: str,
        params=None,
        payload=None,
        prefer: str | None = None,
    ) -> list[dict]:
        headers = {
            "apikey": self.anon_key,
            "Authorization": f"Bearer {user.access_token}",
            "Accept": "application/json",
        }
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if prefer:
            headers["Prefer"] = prefer
        try:
            response = self.client.request(
                method,
                f"{self.base_url}/{resource}",
                params=params,
                json=payload,
                headers=headers,
            )
        except httpx.TimeoutException:
            raise UserRepositoryError(
                "Supabase user data is temporarily unavailable."
            ) from None
        except httpx.RequestError:
            raise UserRepositoryError(
                "Supabase user data is temporarily unavailable."
            ) from None

        if response.status_code in {401, 403}:
            raise UserRepositoryError(
                "Supabase denied access to the requested user data."
            )
        if response.status_code >= 400:
            raise UserRepositoryError(
                "Supabase could not complete the user data request."
            )
        if response.status_code == 204 or not response.content:
            return []
        try:
            result = response.json()
        except ValueError:
            raise UserRepositoryError(
                "Supabase returned an invalid user data response."
            ) from None
        if isinstance(result, list):
            return [item for item in result if isinstance(item, dict)]
        if isinstance(result, dict):
            return [result]
        raise UserRepositoryError(
            "Supabase returned an invalid user data response."
        )
