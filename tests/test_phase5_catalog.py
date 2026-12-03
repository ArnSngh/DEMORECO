from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pandas as pd

from app import create_app
from movie_catalog_service import (
    MovieCatalogService,
    MovieCatalogUnavailable,
)
from recommendation_service import RecommendationService
from scripts.enrich_tmdb_metadata import enrich_movies
from tmdb_service import TmdbNotConfigured, TmdbService, TmdbUnavailable


class FakeCatalogRepository:
    def __init__(self):
        self.movies = {
            1: {
                "tmdb_id": 1,
                "title": "Original Title",
                "genres": "Science Fiction",
                "overview": "A voyage across the stars.",
                "tmdb_title": "",
                "tmdb_overview": "",
                "tmdb_genres": "",
                "genre_ids": [],
                "poster_path": None,
                "backdrop_path": None,
                "release_date": None,
                "vote_average": None,
                "vote_count": 0,
                "popularity": 3.2,
                "tmdb_metadata_updated_at": None,
            },
            2: {
                "tmdb_id": 2,
                "title": "Quiet Garden",
                "genres": "Drama",
                "overview": "Two people meet.",
                "tmdb_title": "Quiet Garden",
                "tmdb_overview": "Two people meet.",
                "tmdb_genres": "Drama",
                "genre_ids": [18],
                "poster_path": "/quiet.jpg",
                "backdrop_path": None,
                "release_date": "2021-08-03",
                "vote_average": 7.4,
                "vote_count": 100,
                "popularity": 8.1,
                "tmdb_metadata_updated_at": datetime.now(timezone.utc),
            },
        }
        self.updated = []
        self.list_call = None

    def get_movie_with_metadata(self, movie_id):
        return self.movies.get(movie_id)

    def get_movies_with_metadata_by_ids(self, movie_ids):
        return [
            self.movies[movie_id]
            for movie_id in dict.fromkeys(movie_ids)
            if movie_id in self.movies
        ]

    def list_movies(self, limit, genre_id=None, year=None):
        self.list_call = (limit, genre_id, year)
        return list(self.movies.values())[:limit]

    def update_tmdb_metadata(self, movie):
        self.updated.append(movie)
        self.movies[movie["tmdb_id"]].update(movie)
        self.movies[movie["tmdb_id"]]["tmdb_metadata_updated_at"] = (
            datetime.now(timezone.utc)
        )
        return True


class FakeRecommender:
    def __init__(self, results=None):
        self.results = results or []

    def search_by_query(self, query, limit):
        return self.results[:limit]


class FakeSemanticService:
    def __init__(self, results=None):
        self.results = results or []

    def search(self, query, limit):
        return self.results[:limit]


class FakeHybridService:
    def __init__(self, results=None):
        self.results = results or []

    def recommend(self, query, limit):
        return self.results[:limit]


def tmdb_payload(movie_id=1):
    return {
        "id": movie_id,
        "title": "TMDB Title",
        "overview": "A film from TMDB.",
        "genres": [{"id": 878, "name": "Science Fiction"}],
        "poster_path": "/poster.jpg",
        "backdrop_path": "/backdrop.jpg",
        "release_date": "2020-02-03",
        "vote_average": 7.5,
        "vote_count": 120,
        "popularity": 41.2,
    }


def test_tmdb_service_uses_bearer_token_and_normalizes_metadata():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=tmdb_payload())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = TmdbService(
        "unused-api-key",
        read_access_token="read-token",
        client=client,
    )

    movie = service.get_movie(1)

    assert movie["tmdb_id"] == 1
    assert movie["tmdb_genres"] == "Science Fiction"
    assert movie["genre_ids"] == [878]
    assert movie["poster_path"] == "/poster.jpg"
    assert movie["release_date"] == "2020-02-03"
    assert requests[0].headers["authorization"] == "Bearer read-token"
    assert "api_key" not in requests[0].url.params


def test_tmdb_service_handles_missing_fields_and_untrusted_image_paths():
    payload = tmdb_payload()
    payload.update(
        {
            "overview": None,
            "genres": None,
            "poster_path": "//attacker.example/poster.jpg",
            "backdrop_path": "/../private.jpg",
            "release_date": "not-a-date",
            "vote_average": "NaN",
        }
    )
    service = TmdbService(
        "api-key",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, json=payload)
            )
        ),
    )

    movie = service.get_movie(1)

    assert movie["tmdb_overview"] == ""
    assert movie["tmdb_genres"] == ""
    assert movie["poster_path"] is None
    assert movie["backdrop_path"] is None
    assert movie["release_date"] is None
    assert movie["vote_average"] is None


def test_tmdb_service_reports_unconfigured_and_not_found_without_secrets():
    unconfigured = TmdbService(None, client=SimpleNamespace())
    try:
        unconfigured.get_movie(1)
    except TmdbNotConfigured as error:
        assert "None" not in str(error)
    else:
        raise AssertionError("Expected missing TMDB configuration to fail.")

    not_found = TmdbService(
        "private-api-key",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(404)
            )
        ),
    )
    assert not_found.get_movie(999) is None


def test_tmdb_service_retries_temporary_failures_and_sanitizes_errors():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(503)

    service = TmdbService(
        "private-api-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _delay: None,
    )
    try:
        service.get_movie(1)
    except TmdbUnavailable as error:
        assert "private-api-key" not in str(error)
    else:
        raise AssertionError("Expected TMDB unavailability.")
    assert len(requests) == 3


def test_tmdb_service_retries_timeouts_without_leaking_provider_details():
    requests = []
    delays = []

    def handler(request):
        requests.append(request)
        raise httpx.ReadTimeout("private timeout details", request=request)

    service = TmdbService(
        "private-api-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=delays.append,
    )

    try:
        service.get_movie(1)
    except TmdbUnavailable as error:
        assert "private timeout details" not in str(error)
        assert "private-api-key" not in str(error)
    else:
        raise AssertionError("Expected TMDB timeout.")

    assert len(requests) == 3
    assert delays == [0.1, 0.2]


def test_tmdb_service_retries_rate_limits_and_caps_retry_after():
    requests = []
    delays = []

    def handler(request):
        requests.append(request)
        return httpx.Response(429, headers={"Retry-After": "30"})

    service = TmdbService(
        "private-api-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=delays.append,
    )

    try:
        service.get_movie(1)
    except TmdbUnavailable as error:
        assert "private-api-key" not in str(error)
        assert "30" not in str(error)
    else:
        raise AssertionError("Expected TMDB rate limiting.")

    assert len(requests) == 3
    assert delays == [2.0, 2.0]


def test_catalog_search_hydrates_database_rows_filters_and_deduplicates():
    repository = FakeCatalogRepository()
    recommender = FakeRecommender(
        [
            {"tmdb_id": 2, "title": "Untrusted", "score": 0.9},
            {"tmdb_id": 2, "title": "Duplicate", "score": 0.8},
            {"tmdb_id": 1, "title": "Untrusted", "score": 0.7},
        ]
    )
    service = MovieCatalogService(
        repository,
        recommender,
        FakeSemanticService(),
        FakeHybridService(),
    )

    results = service.search(
        "quiet gardens",
        method="tfidf",
        limit=10,
        genre_id=18,
        year=2021,
    )

    assert [movie["tmdb_id"] for movie in results] == [2]
    assert results[0]["title"] == "Quiet Garden"
    assert results[0]["score"] == 0.9


def test_catalog_empty_query_uses_database_listing_and_filters():
    repository = FakeCatalogRepository()
    service = MovieCatalogService(repository, FakeRecommender())

    movies = service.search("", limit=5, genre_id=18, year=2021)

    assert len(movies) == 2
    assert repository.list_call == (5, 18, 2021)


def test_catalog_details_enrich_once_and_similar_excludes_source():
    repository = FakeCatalogRepository()
    tmdb = TmdbService(
        "test-key",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, json=tmdb_payload())
            )
        ),
    )
    hybrid = FakeHybridService(
        [
            {"tmdb_id": 1, "title": "Source"},
            {"tmdb_id": 2, "title": "Other"},
        ]
    )
    service = MovieCatalogService(
        repository,
        FakeRecommender(),
        FakeSemanticService(),
        hybrid,
        tmdb,
    )

    detail = service.get_movie_details(1)
    again = service.get_movie_details(1)
    similar = service.recommend_similar(1, limit=3)

    assert detail["tmdb_title"] == "TMDB Title"
    assert again["tmdb_metadata_updated_at"] is not None
    assert len(repository.updated) == 1
    assert [movie["tmdb_id"] for movie in similar] == [2]


def test_catalog_reports_rejected_tmdb_credentials_without_leaking_them():
    repository = FakeCatalogRepository()
    tmdb = TmdbService(
        "private-api-key",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(401)
            )
        ),
    )
    service = MovieCatalogService(
        repository,
        FakeRecommender(),
        tmdb_service=tmdb,
    )

    try:
        service.get_movie_details(1)
    except MovieCatalogUnavailable as error:
        assert "private-api-key" not in str(error)
        assert "credentials" in str(error)
    else:
        raise AssertionError("Expected rejected TMDB credentials to be surfaced.")


def test_tmdb_enrichment_counts_results_and_does_not_stop_on_tmdb_errors():
    class FakeTmdb:
        def get_movie(self, movie_id):
            if movie_id == 2:
                raise TmdbUnavailable("temporary")
            if movie_id == 999:
                return None
            return TmdbService._normalize_movie(tmdb_payload(movie_id))

    repository = FakeCatalogRepository()
    result = enrich_movies(
        repository,
        FakeTmdb(),
        [1, 2, 999],
        delay_seconds=0,
    )

    assert result == {"updated": 1, "missing": 1, "failed": 1}
    assert [movie["tmdb_id"] for movie in repository.updated] == [1]


def make_catalog_client(catalog):
    recommender = RecommendationService(pd.DataFrame([{"title": "Sample"}]))
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": "",
        },
        recommender_service=recommender,
        movie_catalog_service=catalog,
    )
    return app.test_client()


def test_catalog_endpoints_validate_inputs_and_return_database_records():
    repository = FakeCatalogRepository()
    service = MovieCatalogService(
        repository,
        FakeRecommender(
            [{"tmdb_id": 2, "title": "Untrusted title", "score": 0.9}]
        ),
        FakeSemanticService(),
        FakeHybridService(),
    )
    client = make_catalog_client(service)

    response = client.post(
        "/api/movies/search",
        json={"query": "quiet", "method": "tfidf", "limit": 1},
    )
    invalid = client.post(
        "/api/movies/search",
        json={"query": "quiet", "genre_id": 999999},
    )
    genres = client.get("/api/movies/genres")

    assert response.status_code == 200
    assert response.get_json()["movies"][0]["title"] == "Quiet Garden"
    assert invalid.status_code == 400
    assert invalid.get_json()["error"]["code"] == "invalid_genre"
    assert {"id": 878, "name": "Science Fiction"} in genres.get_json()["genres"]


def test_authenticated_similar_results_are_filtered_by_saved_feedback():
    class FakeCatalog:
        def recommend_similar(self, _movie_id, _method, limit):
            return [
                {"tmdb_id": 2, "title": "Keep"},
                {"tmdb_id": 3, "title": "Not interested"},
            ][:limit]

    class AuthService:
        def authenticate(self, authorization):
            assert authorization == "Bearer valid-user-token"
            return SimpleNamespace(
                user_id="11111111-1111-4111-8111-111111111111",
                access_token="valid-user-token",
            )

    class PreferenceService:
        def rerank_candidates(self, user, movies, limit):
            assert user.user_id == "11111111-1111-4111-8111-111111111111"
            return [movie for movie in movies if movie["tmdb_id"] != 3][:limit]

    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        movie_catalog_service=FakeCatalog(),
        auth_service=AuthService(),
        user_repository=object(),
        personalized_recommendation_service=PreferenceService(),
    )

    response = app.test_client().get(
        "/api/movies/1/similar",
        headers={"Authorization": "Bearer valid-user-token"},
    )

    assert response.status_code == 200
    assert [movie["tmdb_id"] for movie in response.get_json()["movies"]] == [2]


def test_catalog_details_endpoint_returns_404_for_missing_records():
    service = MovieCatalogService(
        FakeCatalogRepository(),
        FakeRecommender(),
        FakeSemanticService(),
        FakeHybridService(),
    )
    client = make_catalog_client(service)

    found = client.get("/api/movies/2")
    missing = client.get("/api/movies/999")

    assert found.status_code == 200
    assert found.get_json()["movie"]["tmdb_id"] == 2
    assert missing.status_code == 404
    assert missing.get_json()["error"]["code"] == "movie_not_found"
