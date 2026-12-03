import json
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest

from app import create_app
from auth_service import (
    AuthenticationError,
    AuthenticationUnavailable,
    AuthenticatedUser,
    SupabaseAuthVerifier,
)
from personalized_recommendation_service import (
    PreferenceAwareRecommendationService,
)
from recommendation_service import RecommendationService
from user_repository import SupabaseUserRepository, UserRepositoryError


USER_A = "11111111-1111-4111-8111-111111111111"
USER_B = "22222222-2222-4222-8222-222222222222"
MOVIE_ROWS = {
    1: {"tmdb_id": 1, "title": "Bad Night", "genres": "Horror"},
    2: {"tmdb_id": 2, "title": "Quiet Drama", "genres": "Drama"},
    3: {"tmdb_id": 3, "title": "Funny Day", "genres": "Comedy"},
}


class FakeMovieRepository:
    def get_movie_details(self, tmdb_id):
        return MOVIE_ROWS.get(tmdb_id)

    def get_movies_by_ids(self, movie_ids):
        return [
            MOVIE_ROWS[movie_id]
            for movie_id in dict.fromkeys(movie_ids)
            if movie_id in MOVIE_ROWS
        ]

    def get_movies_with_metadata_by_ids(self, movie_ids):
        return self.get_movies_by_ids(movie_ids)


class FakeAuthService:
    def authenticate(self, authorization):
        if authorization == "Bearer valid-user-a-token":
            return AuthenticatedUser(USER_A, "valid-user-a-token")
        if authorization == "Bearer valid-user-b-token":
            return AuthenticatedUser(USER_B, "valid-user-b-token")
        raise AuthenticationError("invalid")


class FakeUserRepository:
    def __init__(self):
        self.calls = []

    def get_user_preferences(self, user):
        self.calls.append(("get_preferences", user.user_id))
        return {"movie_preferences": [], "genre_preferences": []}

    def set_movie_preference(self, user, movie_id, preference):
        self.calls.append(
            ("set_movie_preference", user.user_id, movie_id, preference)
        )
        return {"tmdb_id": movie_id, "preference": preference}

    def delete_movie_preference(self, user, movie_id):
        self.calls.append(("delete_movie_preference", user.user_id, movie_id))
        return True

    def set_genre_preference(self, user, genre, preference):
        self.calls.append(
            ("set_genre_preference", user.user_id, genre, preference)
        )
        return {"genre": genre, "preference": preference}

    def delete_genre_preference(self, user, genre):
        self.calls.append(("delete_genre_preference", user.user_id, genre))
        return True

    def delete_user_preferences(self, user):
        self.calls.append(("delete_preferences", user.user_id))

    def get_watchlist(self, user):
        self.calls.append(("get_watchlist", user.user_id))
        return []

    def add_to_watchlist(self, user, movie_id):
        self.calls.append(("add_watchlist", user.user_id, movie_id))
        return True

    def remove_from_watchlist(self, user, movie_id):
        self.calls.append(("remove_watchlist", user.user_id, movie_id))
        return True


class FakeHybridService:
    def recommend(self, query, limit):
        return [
            {"tmdb_id": 1, "title": "untrusted", "score": 0.9},
            {"tmdb_id": 2, "title": "untrusted", "score": 0.8},
            {"tmdb_id": 3, "title": "untrusted", "score": 0.7},
        ][:limit]


def test_supabase_auth_verifier_validates_access_token_remotely():
    request_records = []

    def handler(request):
        request_records.append(request)
        return httpx.Response(200, json={"id": USER_A, "email": "private@example.test"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    verifier = SupabaseAuthVerifier(
        "https://project.supabase.co",
        "public-anon-key",
        client=client,
    )

    user = verifier.authenticate("Bearer token-value")

    assert user.user_id == USER_A
    assert user.access_token == "token-value"
    assert request_records[0].url.path == "/auth/v1/user"
    assert request_records[0].headers["apikey"] == "public-anon-key"
    assert request_records[0].headers["authorization"] == "Bearer token-value"
    assert "private@example.test" not in repr(user)


def test_supabase_auth_verifier_rejects_invalid_tokens_and_hides_provider_body():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                401, json={"message": "provider details"}
            )
        )
    )
    verifier = SupabaseAuthVerifier(
        "https://project.supabase.co",
        "public-anon-key",
        client=client,
    )

    with pytest.raises(AuthenticationError) as error:
        verifier.authenticate("Bearer expired-token")

    assert "provider details" not in str(error.value)


def test_supabase_auth_verifier_reports_auth_service_outage_safely():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(503, json={"message": "internal"})
        )
    )
    verifier = SupabaseAuthVerifier(
        "https://project.supabase.co",
        "public-anon-key",
        client=client,
    )

    with pytest.raises(AuthenticationUnavailable):
        verifier.authenticate("Bearer valid-token")


def test_supabase_auth_verifier_hides_network_error_details():
    def handler(request):
        raise httpx.ConnectError("private host details", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    verifier = SupabaseAuthVerifier(
        "https://project.supabase.co",
        "public-anon-key",
        client=client,
    )

    with pytest.raises(AuthenticationUnavailable) as error:
        verifier.authenticate("Bearer valid-token")

    assert "private host details" not in str(error.value)


def test_supabase_user_repository_uses_user_jwt_and_rls_scoped_queries():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith("user_movie_preferences"):
            return httpx.Response(
                200,
                json=[
                    {
                        "tmdb_id": 2,
                        "preference": 1,
                        "updated_at": "2026-01-01T00:00:00Z",
                    }
                ],
            )
        return httpx.Response(
            200,
            json=[
                {
                    "genre": "Drama",
                    "preference": 1,
                    "updated_at": "2026-01-01T00:00:00Z",
                }
            ],
        )

    user_repo = SupabaseUserRepository(
        "https://project.supabase.co",
        "public-anon-key",
        FakeMovieRepository(),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    preferences = user_repo.get_user_preferences(
        AuthenticatedUser(USER_A, "user-a-token")
    )

    assert preferences["movie_preferences"][0]["title"] == "Quiet Drama"
    assert preferences["genre_preferences"][0]["genre"] == "Drama"
    assert len(requests) == 2
    assert all(
        request.headers["authorization"] == "Bearer user-a-token"
        for request in requests
    )
    assert all(
        request.url.params["user_id"] == f"eq.{USER_A}"
        for request in requests
    )


def test_supabase_user_repository_upserts_only_verified_user_id():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            201,
            json=[{"tmdb_id": 2, "preference": 1}],
        )

    user_repo = SupabaseUserRepository(
        "https://project.supabase.co",
        "public-anon-key",
        FakeMovieRepository(),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = user_repo.set_movie_preference(
        AuthenticatedUser(USER_A, "user-a-token"), 2, 1
    )

    assert result["tmdb_id"] == 2
    assert json.loads(requests[0].content)[0]["user_id"] == USER_A
    assert requests[0].headers["authorization"] == "Bearer user-a-token"


def test_supabase_user_repository_delete_genre_is_scoped_to_verified_user():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=[{"genre": "Drama"}])

    user_repo = SupabaseUserRepository(
        "https://project.supabase.co",
        "public-anon-key",
        FakeMovieRepository(),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    removed = user_repo.delete_genre_preference(
        AuthenticatedUser(USER_A, "user-a-token"), "Drama"
    )

    assert removed is True
    assert len(requests) == 1
    assert requests[0].method == "DELETE"
    assert requests[0].url.path.endswith("/user_genre_preferences")
    assert requests[0].url.params["user_id"] == f"eq.{USER_A}"
    assert requests[0].url.params["genre"] == "eq.Drama"
    assert requests[0].headers["authorization"] == "Bearer user-a-token"
    assert requests[0].headers["prefer"] == "return=representation"


def test_user_api_ignores_client_user_ids_and_requires_authentication():
    user_repository = FakeUserRepository()
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        recommender_service=RecommendationService(
            pd.DataFrame([{"id": 2, "title": "Quiet Drama"}])
        ),
        movie_repository=FakeMovieRepository(),
        auth_service=FakeAuthService(),
        user_repository=user_repository,
    )
    client = app.test_client()

    unauthorized = client.get("/api/me/preferences")
    response = client.put(
        "/api/me/preferences/movies/2",
        headers={"Authorization": "Bearer valid-user-a-token"},
        json={"preference": 1, "user_id": USER_B},
    )
    profile = client.get(
        f"/api/me/preferences?user_id={USER_B}",
        headers={"Authorization": "Bearer valid-user-a-token"},
    )

    assert unauthorized.status_code == 401
    assert response.status_code == 200
    assert profile.status_code == 200
    assert ("set_movie_preference", USER_A, 2, 1) in user_repository.calls
    assert ("get_preferences", USER_A) in user_repository.calls
    assert all(USER_B not in call for call in user_repository.calls)


def test_user_api_supports_watchlist_and_preference_deletion():
    user_repository = FakeUserRepository()
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        movie_repository=FakeMovieRepository(),
        auth_service=FakeAuthService(),
        user_repository=user_repository,
    )
    client = app.test_client()
    headers = {"Authorization": "Bearer valid-user-a-token"}

    added = client.post(
        "/api/me/watchlist",
        headers=headers,
        json={"movie_id": 2},
    )
    preferences_deleted = client.delete(
        "/api/me/preferences",
        headers=headers,
    )
    watchlist = client.get("/api/me/watchlist", headers=headers)

    assert added.status_code == 201
    assert preferences_deleted.get_json() == {"deleted": True}
    assert watchlist.get_json() == {"movies": []}
    assert ("add_watchlist", USER_A, 2) in user_repository.calls
    assert ("delete_preferences", USER_A) in user_repository.calls


def test_user_api_supports_individual_genre_preference_deletion():
    user_repository = FakeUserRepository()
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        movie_repository=FakeMovieRepository(),
        auth_service=FakeAuthService(),
        user_repository=user_repository,
    )
    client = app.test_client()
    headers = {"Authorization": "Bearer valid-user-a-token"}

    response = client.delete(
        "/api/me/preferences/genres",
        headers=headers,
        json={"genre": " Drama "},
    )

    assert response.status_code == 200
    assert response.get_json() == {"genre": "Drama", "removed": True}
    assert ("delete_genre_preference", USER_A, "Drama") in user_repository.calls


def test_user_api_rejects_unauthenticated_preference_and_watchlist_crud():
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        movie_repository=FakeMovieRepository(),
        auth_service=FakeAuthService(),
        user_repository=FakeUserRepository(),
    )
    client = app.test_client()

    responses = [
        client.get("/api/me/preferences"),
        client.put("/api/me/preferences/movies/2", json={"preference": 1}),
        client.delete("/api/me/preferences/movies/2"),
        client.put(
            "/api/me/preferences/genres",
            json={"genre": "Drama", "preference": 1},
        ),
        client.delete(
            "/api/me/preferences/genres",
            json={"genre": "Drama"},
        ),
        client.get("/api/me/watchlist"),
        client.post("/api/me/watchlist", json={"movie_id": 2}),
        client.delete("/api/me/watchlist/2"),
        client.post(
            "/api/recommendations/personalized",
            json={"query": "thoughtful science fiction"},
        ),
    ]

    assert [response.status_code for response in responses] == [401] * 9


def test_two_authenticated_users_have_isolated_preferences_and_watchlists():
    class IsolatedUserRepository:
        def __init__(self):
            self.movies = {}
            self.genres = {}
            self.watchlists = {}

        @staticmethod
        def _user_data(store, user):
            return store.setdefault(user.user_id, {})

        def get_user_preferences(self, user):
            return {
                "movie_preferences": list(
                    self._user_data(self.movies, user).values()
                ),
                "genre_preferences": list(
                    self._user_data(self.genres, user).values()
                ),
            }

        def set_movie_preference(self, user, movie_id, preference):
            if movie_id not in MOVIE_ROWS:
                return None
            row = {"tmdb_id": movie_id, "preference": preference}
            self._user_data(self.movies, user)[movie_id] = row
            return row

        def delete_movie_preference(self, user, movie_id):
            return self._user_data(self.movies, user).pop(movie_id, None) is not None

        def set_genre_preference(self, user, genre, preference):
            row = {"genre": genre, "preference": preference}
            self._user_data(self.genres, user)[genre] = row
            return row

        def delete_genre_preference(self, user, genre):
            return self._user_data(self.genres, user).pop(genre, None) is not None

        def get_watchlist(self, user):
            return [
                MOVIE_ROWS[movie_id]
                for movie_id in self._user_data(self.watchlists, user)
                if movie_id in MOVIE_ROWS
            ]

        def add_to_watchlist(self, user, movie_id):
            if movie_id not in MOVIE_ROWS:
                return False
            movies = self._user_data(self.watchlists, user)
            if movie_id in movies:
                return False
            movies[movie_id] = True
            return True

        def remove_from_watchlist(self, user, movie_id):
            return self._user_data(self.watchlists, user).pop(movie_id, None) is not None

        def delete_user_preferences(self, user):
            self._user_data(self.movies, user).clear()
            self._user_data(self.genres, user).clear()

    repository = IsolatedUserRepository()
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        movie_repository=FakeMovieRepository(),
        auth_service=FakeAuthService(),
        user_repository=repository,
    )
    client = app.test_client()
    headers_a = {"Authorization": "Bearer valid-user-a-token"}
    headers_b = {"Authorization": "Bearer valid-user-b-token"}

    assert client.put(
        "/api/me/preferences/movies/2",
        headers=headers_a,
        json={"preference": 1},
    ).status_code == 200
    assert client.put(
        "/api/me/preferences/genres",
        headers=headers_a,
        json={"genre": "Drama", "preference": 1},
    ).status_code == 200
    assert client.post(
        "/api/me/watchlist",
        headers=headers_a,
        json={"movie_id": 2},
    ).status_code == 201

    assert client.get(
        "/api/me/preferences", headers=headers_b
    ).get_json() == {"movie_preferences": [], "genre_preferences": []}
    assert client.get(
        "/api/me/watchlist", headers=headers_b
    ).get_json() == {"movies": []}
    assert client.delete(
        "/api/me/preferences/movies/2", headers=headers_b
    ).get_json()["removed"] is False
    assert client.delete(
        "/api/me/preferences/genres",
        headers=headers_b,
        json={"genre": "Drama"},
    ).get_json()["removed"] is False
    assert client.delete(
        "/api/me/watchlist/2", headers=headers_b
    ).get_json()["removed"] is False

    assert client.get(
        "/api/me/preferences", headers=headers_a
    ).get_json() == {
        "movie_preferences": [{"tmdb_id": 2, "preference": 1}],
        "genre_preferences": [{"genre": "Drama", "preference": 1}],
    }
    assert client.get(
        "/api/me/watchlist", headers=headers_a
    ).get_json() == {"movies": [MOVIE_ROWS[2]]}
    assert client.put(
        "/api/me/preferences/movies/2",
        headers=headers_a,
        json={"preference": -1},
    ).get_json() == {"tmdb_id": 2, "preference": -1}
    assert client.delete(
        "/api/me/preferences/movies/2", headers=headers_a
    ).get_json()["removed"] is True
    assert client.delete(
        "/api/me/preferences/genres",
        headers=headers_a,
        json={"genre": "Drama"},
    ).get_json()["removed"] is True
    assert client.delete(
        "/api/me/watchlist/2", headers=headers_a
    ).get_json()["removed"] is True
    assert client.get(
        "/api/me/preferences", headers=headers_a
    ).get_json() == {"movie_preferences": [], "genre_preferences": []}
    assert client.get(
        "/api/me/watchlist", headers=headers_a
    ).get_json() == {"movies": []}


def test_user_api_validates_preference_and_personalized_method():
    user_repository = FakeUserRepository()
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        movie_repository=FakeMovieRepository(),
        auth_service=FakeAuthService(),
        user_repository=user_repository,
    )
    client = app.test_client()
    headers = {"Authorization": "Bearer valid-user-a-token"}

    invalid_preference = client.put(
        "/api/me/preferences/movies/2",
        headers=headers,
        json={"preference": 0},
    )
    invalid_method = client.post(
        "/api/recommendations/personalized",
        headers=headers,
        json={"query": "drama", "method": []},
    )

    assert invalid_preference.status_code == 400
    assert invalid_preference.get_json()["error"]["code"] == "invalid_preference"
    invalid_genre_feedback = client.put(
        "/api/me/preferences/genres",
        headers=headers,
        json={"genre": "Drama", "preference": -2},
    )
    assert invalid_genre_feedback.status_code == 400
    assert invalid_method.status_code == 400
    assert invalid_method.get_json()["error"]["code"] == "invalid_method"


def test_user_api_persists_not_interested_feedback_for_authenticated_user():
    user_repository = FakeUserRepository()
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        movie_repository=FakeMovieRepository(),
        auth_service=FakeAuthService(),
        user_repository=user_repository,
    )
    response = app.test_client().put(
        "/api/me/preferences/movies/2",
        headers={"Authorization": "Bearer valid-user-a-token"},
        json={"preference": -2, "user_id": USER_B},
    )

    assert response.status_code == 200
    assert response.get_json() == {"tmdb_id": 2, "preference": -2}
    assert ("set_movie_preference", USER_A, 2, -2) in user_repository.calls


def test_preference_aware_retrieval_excludes_dislikes_and_boosts_genres():
    class UserRepository:
        def get_user_preferences(self, _user):
            return {
                "movie_preferences": [
                    {
                        "tmdb_id": 1,
                        "preference": -1,
                        "genres": "Horror",
                    }
                ],
                "genre_preferences": [
                    {"genre": "Drama", "preference": 1}
                ],
            }

        def get_watchlist(self, _user):
            return [MOVIE_ROWS[3]]

    service = PreferenceAwareRecommendationService(
        recommender_service=None,
        semantic_search_service=None,
        hybrid_recommendation_service=FakeHybridService(),
        movie_repository=FakeMovieRepository(),
        user_repository=UserRepository(),
        candidate_limit=3,
    )

    results = service.recommend(
        AuthenticatedUser(USER_A, "user-a-token"),
        "movie",
        method="hybrid",
        limit=3,
    )

    assert [movie["tmdb_id"] for movie in results] == [2]
    assert results[0]["preference_adjustment"] > 0
    assert results[0]["recommendation_reason"] == (
        "Matches your saved preference for Drama."
    )


def test_preference_aware_retrieval_excludes_not_interested_movies():
    class UserRepository:
        def get_user_preferences(self, _user):
            return {
                "movie_preferences": [
                    {"tmdb_id": 3, "preference": -2, "genres": "Comedy"}
                ],
                "genre_preferences": [],
            }

        def get_watchlist(self, _user):
            return []

    service = PreferenceAwareRecommendationService(
        recommender_service=None,
        semantic_search_service=None,
        hybrid_recommendation_service=FakeHybridService(),
        movie_repository=FakeMovieRepository(),
        user_repository=UserRepository(),
        candidate_limit=3,
    )

    results = service.recommend(
        AuthenticatedUser(USER_A, "user-a-token"),
        "movie",
        method="hybrid",
        limit=3,
    )

    assert 3 not in [movie["tmdb_id"] for movie in results]


def test_rls_migration_scopes_every_table_and_privileged_rpc_to_auth_uid():
    from pathlib import Path

    migration = (
        Path(__file__).resolve().parents[1]
        / "migrations"
        / "004_user_preferences_rls.sql"
    ).read_text(encoding="utf-8")

    assert migration.count("ENABLE ROW LEVEL SECURITY") == 3
    assert migration.count("auth.uid() = user_id") >= 7
    assert "SECURITY INVOKER" in migration
    assert "SERVICE_ROLE" not in migration.upper()


def test_rls_hardening_migration_grants_genre_access_and_limits_roles():
    from pathlib import Path

    migration = (
        Path(__file__).resolve().parents[1]
        / "migrations"
        / "007_harden_user_preferences_rls.sql"
    ).read_text(encoding="utf-8")

    assert migration.count("TO authenticated") == 15
    assert (
        "GRANT SELECT, INSERT, UPDATE, DELETE\n"
        "    ON TABLE public.user_genre_preferences TO authenticated;"
    ) in migration
    assert (
        "REVOKE ALL ON FUNCTION public.delete_my_preferences() "
        "FROM anon, PUBLIC;"
    ) in migration
    assert (
        "GRANT EXECUTE ON FUNCTION public.delete_my_preferences() "
        "TO authenticated;"
    ) in migration


def test_not_interested_migration_only_expands_movie_feedback_constraint():
    from pathlib import Path

    migration = (
        Path(__file__).resolve().parents[1]
        / "migrations"
        / "008_add_not_interested_movie_feedback.sql"
    ).read_text(encoding="utf-8")

    assert "public.user_movie_preferences" in migration
    assert "CHECK (preference IN (-2, -1, 1))" in migration
    assert "DELETE FROM" not in migration.upper()
    assert "DROP TABLE" not in migration.upper()
