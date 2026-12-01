import pandas as pd

from app import create_app
from movie_repository import RepositoryError
from recommendation_service import RecommendationService


class FakeSemanticService:
    def __init__(self, result=None, error=None):
        self.result = result or []
        self.error = error
        self.calls = []

    def search(self, query, limit):
        self.calls.append((query, limit))
        if self.error:
            raise self.error
        return self.result[:limit]


class FakeHybridService:
    def __init__(self, result=None, error=None):
        self.result = result or []
        self.error = error

    def recommend(self, query, limit):
        if self.error:
            raise self.error
        return self.result[:limit]


def make_client(semantic=None, hybrid=None, database_url=""):
    tfidf = RecommendationService(
        pd.DataFrame(
            [
                {"id": 1, "title": "Star Voyage", "genres": "Sci-Fi"},
                {"id": 2, "title": "Garden Hearts", "genres": "Romance"},
            ]
        )
    )
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": database_url,
        },
        recommender_service=tfidf,
        semantic_search_service=semantic,
        hybrid_recommendation_service=hybrid,
    )
    return app.test_client()


def test_semantic_endpoint_returns_movie_records_and_scores():
    semantic = FakeSemanticService(
        [{"tmdb_id": 19995, "title": "Avatar", "similarity": 0.88, "score": 0.88}]
    )
    client = make_client(semantic=semantic)

    response = client.post(
        "/search/semantic",
        json={"query": "alien moon adventure", "limit": 1},
    )

    assert response.status_code == 200
    assert response.get_json()["movies"][0]["tmdb_id"] == 19995
    assert response.get_json()["movies"][0]["similarity"] == 0.88
    assert semantic.calls == [("alien moon adventure", 1)]


def test_semantic_endpoint_handles_empty_query_without_database():
    client = make_client()

    response = client.post("/search/semantic", json={"query": " "})

    assert response.status_code == 200
    assert response.get_json() == {"movies": []}


def test_semantic_endpoint_reports_missing_configuration():
    client = make_client()

    response = client.post("/search/semantic", json={"query": "space"})

    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "semantic_unavailable"


def test_semantic_endpoint_reports_database_failure_without_details():
    secret_like_connection_string = (
        "postgresql://user:do-not-return-this@example.invalid/database"
    )
    semantic = FakeSemanticService(error=RepositoryError(secret_like_connection_string))
    client = make_client(semantic=semantic)

    response = client.post("/search/semantic", json={"query": "space"})
    body = response.get_data(as_text=True)

    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "database_unavailable"
    assert secret_like_connection_string not in body
    assert "do-not-return-this" not in body


def test_hybrid_endpoint_returns_fused_movies():
    hybrid = FakeHybridService(
        [{"tmdb_id": 12, "title": "Finding Nemo", "score": 0.02}]
    )
    client = make_client(hybrid=hybrid)

    response = client.post("/search/hybrid", json={"query": "lost fish"})

    assert response.status_code == 200
    assert response.get_json() == {
        "movies": [{"tmdb_id": 12, "title": "Finding Nemo", "score": 0.02}]
    }


def test_semantic_endpoint_validates_limit():
    client = make_client(semantic=FakeSemanticService())

    response = client.post("/search/semantic", json={"query": "space", "limit": 0})

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_limit"


def test_existing_tfidf_endpoint_remains_title_list_compatible():
    client = make_client()

    response = client.post("/search", json={"query": "star voyage"})

    assert response.status_code == 200
    assert response.get_json() == {"movies": ["Star Voyage"]}
