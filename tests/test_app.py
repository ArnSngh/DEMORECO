import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import recommender
from app import create_app
from recommendation_service import RecommendationService


@pytest.fixture
def movies_csv(tmp_path):
    movies = pd.DataFrame(
        [
            {
                "title": "Star Voyage",
                "genres": "science fiction adventure",
                "keywords": "space ship exploration",
                "tagline": "Across the stars",
                "overview": "A crew explores distant galaxies.",
            },
            {
                "title": "Star Voyage Returns",
                "genres": "science fiction adventure",
                "keywords": "space ship exploration",
                "tagline": "Across the stars",
                "overview": "A crew explores distant galaxies.",
            },
            {
                "title": "Garden Hearts",
                "genres": "romance drama",
                "keywords": "garden flowers",
                "tagline": "A new season",
                "overview": "Two people meet in a garden.",
            },
        ]
    )
    path = tmp_path / "movies.csv"
    movies.to_csv(path, index=False)
    return path


@pytest.fixture
def client(movies_csv):
    app = create_app({"TESTING": True, "MOVIES_CSV": movies_csv})
    return app.test_client()


def test_homepage_still_renders(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"Netflix Clone" in response.data


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_search_preserves_response_shape_and_title_matching(client):
    response = client.post("/search", json={"query": "star voyage"})

    assert response.status_code == 200
    assert response.get_json() == {
        "movies": ["Star Voyage", "Star Voyage Returns"]
    }


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_search_returns_empty_list(client, query):
    response = client.post("/search", json={"query": query})

    assert response.status_code == 200
    assert response.get_json() == {"movies": []}


def test_unmatched_search_does_not_return_zero_score_titles(client):
    response = client.post("/search", json={"query": "unrelatedxyz"})

    assert response.status_code == 200
    assert response.get_json() == {"movies": []}


def test_search_rejects_non_json_body(client):
    response = client.post("/search", data="query=star")

    assert response.status_code == 400
    assert response.get_json() == {
        "error": {
            "code": "invalid_content_type",
            "message": "Content-Type must be application/json.",
        }
    }


def test_search_rejects_malformed_json(client):
    response = client.post(
        "/search",
        data='{"query":',
        content_type="application/json",
    )

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_json"


@pytest.mark.parametrize(
    ("payload", "error_code"),
    [
        (["star"], "invalid_request"),
        ({"query": 123}, "invalid_query"),
    ],
)
def test_search_rejects_invalid_json_shapes(client, payload, error_code):
    response = client.post("/search", json=payload)

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == error_code


def test_search_rejects_overlong_query(client):
    response = client.post("/search", json={"query": "a" * 201})

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "query_too_long"


def test_title_vectorizer_is_cached_between_queries(movies_csv):
    service = RecommendationService.from_csv(movies_csv)
    cached_matrix = service._title_matrix

    service.recommend_by_query("star")
    service.recommend_by_query("garden")

    assert service._title_matrix is cached_matrix


def test_title_recommendations_match_original_positive_score_order(movies_csv):
    service = RecommendationService.from_csv(movies_csv)
    movies = pd.read_csv(movies_csv)
    vectorizer = TfidfVectorizer(stop_words="english")
    title_matrix = vectorizer.fit_transform(movies["title"])
    query_vector = vectorizer.transform(["star voyage"])
    scores = cosine_similarity(query_vector, title_matrix).flatten()
    indices = scores.argsort()[-10:][::-1]
    original_positive_results = [
        movies["title"].iloc[index] for index in indices if scores[index] > 0
    ]

    assert service.recommend_by_query("star voyage") == original_positive_results


def test_content_recommender_returns_similar_titles(movies_csv, monkeypatch):
    service = RecommendationService.from_csv(movies_csv)
    monkeypatch.setattr(recommender, "_service", service)

    assert recommender.recommend_movies("STAR VOYAGE") == [
        "Star Voyage Returns",
        "Garden Hearts",
    ]


def test_legacy_content_recommender_unknown_title_message(movies_csv, monkeypatch):
    service = RecommendationService.from_csv(movies_csv)
    monkeypatch.setattr(recommender, "_service", service)

    assert recommender.recommend_movies("unknown") == [
        "Movie not found. Please try again."
    ]


def test_legacy_content_recommender_empty_result_for_known_single_movie(monkeypatch):
    service = RecommendationService(
        pd.DataFrame(
            [
                {
                    "title": "Solo Story",
                    "genres": "adventure",
                    "overview": "A lone journey.",
                }
            ]
        )
    )
    monkeypatch.setattr(recommender, "_service", service)

    assert recommender.recommend_movies("Solo Story") == []
