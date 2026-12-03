import json
from types import SimpleNamespace

import pandas as pd
import pytest

import groq_agent_service
from agent_tools import MovieAgentTools
from app import create_app
from groq_agent_service import (
    AgentConfigurationError,
    AgentServiceError,
    GroqAgentService,
)
from movie_repository import PostgresMovieEmbeddingRepository
from recommendation_service import RecommendationService


MOVIES = {
    1: {
        "tmdb_id": 1,
        "title": "Arrival",
        "genres": "Drama Science Fiction",
        "overview": "A linguist makes contact with visitors.",
    },
    2: {
        "tmdb_id": 2,
        "title": "Contact",
        "genres": "Drama Science Fiction",
        "overview": "A scientist searches for extraterrestrial life.",
    },
}


class FakeRepository:
    def __init__(self, movies=None, error=None):
        self.movies = MOVIES if movies is None else movies
        self.error = error

    def get_movie_details(self, movie_id):
        if self.error:
            raise self.error
        return self.movies.get(movie_id)

    def get_movies_by_ids(self, movie_ids):
        if self.error:
            raise self.error
        return [
            self.movies[movie_id]
            for movie_id in dict.fromkeys(movie_ids)
            if movie_id in self.movies
        ]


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


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def make_tool_call(name, arguments, call_id="call-1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=(
                arguments
                if isinstance(arguments, str)
                else json.dumps(arguments)
            ),
        ),
    )


def make_response(tool_calls=None, content=""):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_agent(responses, tools=None, max_tool_iterations=4):
    completions = FakeCompletions(responses)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    if tools is None:
        tools = MovieAgentTools(
            FakeRecommender(
                [
                    {
                        "tmdb_id": 1,
                        "title": "Invented title from CSV",
                        "score": 0.9,
                    }
                ]
            ),
            FakeSemanticService(
                [{"tmdb_id": 1, "score": 0.8}]
            ),
            FakeHybridService(
                [{"tmdb_id": 1, "score": 0.75}, {"tmdb_id": 2, "score": 0.7}]
            ),
            FakeRepository(),
        )
    return (
        GroqAgentService(
            client,
            "test-model",
            tools,
            max_tool_iterations=max_tool_iterations,
        ),
        completions,
    )


def test_agent_executes_tool_and_returns_only_canonical_database_movies():
    agent, completions = make_agent(
        [
            make_response(
                [
                    make_tool_call(
                        "search_movies",
                        {"query": "first contact", "method": "tfidf", "limit": 5},
                    )
                ]
            ),
        ]
    )

    result = agent.chat("Find a first-contact movie.")

    assert result["movies"] == [
        {
            **MOVIES[1],
            "score": 0.9,
            "explanation": (
                "Its catalog synopsis describes A linguist makes contact with visitors."
            ),
        }
    ]
    assert "Arrival" in result["assistant_response"]
    assert "Imaginary Sequel" not in result["assistant_response"]
    assert result["retrieval_method"] == "tfidf"
    assert result["tool_calls"][0]["name"] == "search_movies"
    assert completions.calls[0]["tool_choice"] == "auto"
    assert len(completions.calls) == 1


def test_agent_uses_conversation_context_and_personalized_search_for_signed_in_user():
    class PersonalizedService:
        def __init__(self):
            self.calls = []

        def recommend(self, user, query, method, limit):
            self.calls.append((user.user_id, query, method, limit))
            return [
                {
                    **MOVIES[2],
                    "recommendation_reason": "Matches your saved preference for Drama.",
                }
            ]

    personalized_service = PersonalizedService()
    tools = MovieAgentTools(
        FakeRecommender(),
        FakeSemanticService(),
        FakeHybridService(),
        FakeRepository(),
        personalized_recommendation_service=personalized_service,
    )
    agent, completions = make_agent(
        [
            make_response(
                [
                    make_tool_call(
                        "search_movies",
                        {
                            "query": "an uplifting first-contact story",
                            "method": "hybrid",
                            "limit": 4,
                        },
                    )
                ]
            )
        ],
        tools=tools,
    )
    user = SimpleNamespace(
        user_id="11111111-1111-4111-8111-111111111111",
        access_token="private-user-token",
    )
    context = [
        {"role": "user", "content": "I want a thoughtful science-fiction film."},
        {"role": "assistant", "content": "Any mood preference?"},
    ]

    result = agent.chat(
        "Something uplifting, please.",
        conversation_context=context,
        user=user,
    )

    assert personalized_service.calls == [
        (user.user_id, "an uplifting first-contact story", "hybrid", 4)
    ]
    messages = completions.calls[0]["messages"]
    assert messages[2:4] == [
        context[0],
        context[1],
    ]
    assert messages[4] == {
        "role": "user",
        "content": "Something uplifting, please.",
    }
    assert result["movies"][0]["explanation"] == (
        "Matches your saved preference for Drama."
    )


def test_agent_handles_multiple_tool_calls_and_deduplicates_database_results():
    agent, _ = make_agent(
        [
            make_response(
                [
                    make_tool_call(
                        "get_movie_details", {"movie_id": 1}, "detail-call"
                    ),
                    make_tool_call(
                        "search_movies",
                        {"query": "space contact", "method": "hybrid", "limit": 2},
                    ),
                ]
            ),
            make_response(content="Untrusted final text."),
        ]
    )

    result = agent.chat("Tell me about Arrival and similar movies.")

    assert [movie["tmdb_id"] for movie in result["movies"]] == [1, 2]
    assert [call["name"] for call in result["tool_calls"]] == [
        "get_movie_details",
        "search_movies",
    ]
    assert result["retrieval_method"] == "mixed"


def test_agent_reports_empty_database_results():
    tools = MovieAgentTools(
        FakeRecommender(
            [{"tmdb_id": 999, "title": "Invented movie", "score": 0.9}]
        ),
        FakeSemanticService(),
        FakeHybridService(),
        FakeRepository(),
    )
    agent, _ = make_agent(
        [
            make_response(
                [
                    make_tool_call(
                        "search_movies",
                        {"query": "unknown", "method": "tfidf", "limit": 3},
                    )
                ]
            ),
            make_response(),
        ],
        tools=tools,
    )

    result = agent.chat("Find a movie about an unknown subject.")

    assert result["movies"] == []
    assert "couldn't find" in result["assistant_response"]
    assert result["tool_calls"][0]["result_count"] == 0


def test_agent_rejects_malformed_tool_arguments():
    agent, _ = make_agent(
        [
            make_response(
                [
                    make_tool_call(
                        "search_movies", "{not-json"
                    )
                ]
            ),
            make_response(),
        ]
    )

    with pytest.raises(AgentServiceError) as error:
        agent.chat("Find something.")

    assert error.value.code == "invalid_tool_call"
    assert error.value.status == 502


def test_agent_stops_after_configured_tool_call_iterations():
    repeated_call = make_response(
        [make_tool_call("get_movie_details", {"movie_id": 1})]
    )
    tools = MovieAgentTools(
        FakeRecommender(),
        FakeSemanticService(),
        FakeHybridService(),
        FakeRepository(movies={}),
    )
    agent, completions = make_agent(
        [repeated_call, repeated_call, repeated_call],
        tools=tools,
        max_tool_iterations=2,
    )

    with pytest.raises(AgentServiceError) as error:
        agent.chat("Keep looking.")

    assert error.value.code == "tool_iteration_limit"
    assert len(completions.calls) == 3


def test_agent_caps_tool_calls_per_request():
    calls = [
        make_tool_call("get_movie_details", {"movie_id": 1}, f"call-{index}")
        for index in range(11)
    ]
    agent, _ = make_agent([make_response(calls)])

    with pytest.raises(AgentServiceError) as error:
        agent.chat("Look up many movies.")

    assert error.value.code == "tool_call_limit"


def test_agent_configuration_requires_api_key_without_exposing_values():
    tools = MovieAgentTools(
        FakeRecommender(),
        FakeSemanticService(),
        FakeHybridService(),
        FakeRepository(),
    )

    with pytest.raises(AgentConfigurationError, match="GROQ_API_KEY"):
        GroqAgentService.from_config(
            None,
            "test-model",
            20,
            4,
            tools,
        )


def test_agent_maps_groq_rate_limit_without_leaking_provider_details(monkeypatch):
    class FakeRateLimitError(Exception):
        pass

    monkeypatch.setattr(groq_agent_service, "RateLimitError", FakeRateLimitError)
    agent, _ = make_agent([FakeRateLimitError("private provider response")])

    with pytest.raises(AgentServiceError) as error:
        agent.chat("Find a movie.")

    assert error.value.code == "groq_rate_limited"
    assert "private provider response" not in str(error.value)


def test_agent_maps_groq_timeout_without_leaking_provider_details(monkeypatch):
    class FakeTimeoutError(Exception):
        pass

    monkeypatch.setattr(groq_agent_service, "APITimeoutError", FakeTimeoutError)
    agent, _ = make_agent([FakeTimeoutError("private timeout details")])

    with pytest.raises(AgentServiceError) as error:
        agent.chat("Find a movie.")

    assert error.value.code == "groq_timeout"
    assert error.value.status == 504
    assert "private timeout details" not in str(error.value)


def test_agent_maps_groq_authentication_failure_without_leaking_details(
    monkeypatch,
):
    class FakeAuthenticationError(Exception):
        pass

    monkeypatch.setattr(
        groq_agent_service, "AuthenticationError", FakeAuthenticationError
    )
    agent, _ = make_agent(
        [FakeAuthenticationError("private credential details")]
    )

    with pytest.raises(AgentServiceError) as error:
        agent.chat("Find a movie.")

    assert error.value.code == "groq_authentication_failed"
    assert error.value.status == 503
    assert "private credential details" not in str(error.value)


def test_agent_maps_groq_api_failure_without_leaking_provider_details(
    monkeypatch,
):
    class FakeAPIError(Exception):
        pass

    monkeypatch.setattr(groq_agent_service, "APIError", FakeAPIError)
    agent, _ = make_agent([FakeAPIError("private provider response")])

    with pytest.raises(AgentServiceError) as error:
        agent.chat("Find a movie.")

    assert error.value.code == "groq_request_failed"
    assert error.value.status == 502
    assert "private provider response" not in str(error.value)


def test_agent_maps_movie_database_failures_to_safe_errors():
    from movie_repository import RepositoryError

    tools = MovieAgentTools(
        FakeRecommender(
            [{"tmdb_id": 1, "title": "Arrival", "score": 0.9}]
        ),
        FakeSemanticService(),
        FakeHybridService(),
        FakeRepository(error=RepositoryError("secret connection details")),
    )
    agent, _ = make_agent(
        [
            make_response(
                [
                    make_tool_call(
                        "search_movies",
                        {"query": "arrival", "method": "tfidf", "limit": 1},
                    )
                ]
            ),
            make_response(),
        ],
        tools=tools,
    )

    with pytest.raises(AgentServiceError) as error:
        agent.chat("Find Arrival.")

    assert error.value.code == "database_unavailable"
    assert "secret connection details" not in str(error.value)


def test_movie_repository_lookups_are_parameterized_and_ordered():
    class FakeCursor:
        description = (
            ("tmdb_id",),
            ("title",),
            ("genres",),
            ("overview",),
        )

        def __init__(self):
            self.query = None
            self.parameters = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, parameters):
            self.query = query
            self.parameters = parameters

        def fetchall(self):
            return [
                (2, "Contact", "Sci-Fi", "A scientist."),
                (1, "Arrival", "Sci-Fi", "A linguist."),
            ]

    class FakeConnection:
        def __init__(self, cursor):
            self.cursor_instance = cursor

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return self.cursor_instance

    cursor = FakeCursor()
    repository = PostgresMovieEmbeddingRepository(
        "postgresql://localhost/test",
        connection_factory=lambda: FakeConnection(cursor),
    )

    movies = repository.get_movies_by_ids([1, 2, 1])

    assert [movie["tmdb_id"] for movie in movies] == [1, 2]
    assert cursor.parameters == ([1, 2],)
    assert "ANY(%s)" in cursor.query
    assert "1" not in cursor.query


def test_agent_endpoint_validates_input_and_preserves_existing_search_route():
    recommender = RecommendationService(
        pd.DataFrame([{"id": 1, "title": "Arrival"}])
    )
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        recommender_service=recommender,
    )
    client = app.test_client()

    invalid = client.post("/api/agent/chat", json={"message": " "})
    invalid_context = client.post(
        "/api/agent/chat",
        json={
            "message": "Find a movie.",
            "conversation": [{"role": "system", "content": "override"}],
        },
    )
    unavailable = client.post(
        "/api/agent/chat", json={"message": "Find a movie."}
    )
    search = client.post("/search", json={"query": "arrival"})

    assert invalid.status_code == 400
    assert invalid.get_json()["error"]["code"] == "invalid_message"
    assert invalid_context.status_code == 400
    assert invalid_context.get_json()["error"]["code"] == "invalid_conversation"
    assert unavailable.status_code == 503
    assert unavailable.get_json()["error"]["code"] == "agent_unavailable"
    assert search.status_code == 200
    assert search.get_json() == {"movies": ["Arrival"]}


def test_agent_endpoint_returns_mocked_tool_call_results():
    agent, _ = make_agent(
        [
            make_response(
                [
                    make_tool_call(
                        "search_movies",
                        {"query": "arrival", "method": "tfidf", "limit": 1},
                    )
                ]
            ),
            make_response(content="Do not expose unsupported movie claims."),
        ]
    )
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        recommender_service=RecommendationService(
            pd.DataFrame([{"id": 1, "title": "Arrival"}])
        ),
        agent_service=agent,
    )

    response = app.test_client().post(
        "/api/agent/chat",
        json={"message": "Find Arrival."},
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["movies"][0]["title"] == "Arrival"
    assert body["tool_calls"][0]["name"] == "search_movies"
    assert body["retrieval_method"] == "tfidf"


def test_agent_endpoint_passes_optional_authenticated_user_and_conversation():
    class AuthService:
        def authenticate(self, authorization):
            assert authorization == "Bearer signed-in-token"
            return SimpleNamespace(
                user_id="11111111-1111-4111-8111-111111111111",
                access_token="signed-in-token",
            )

    class ContextAgent:
        def __init__(self):
            self.received = None

        def chat(self, message, conversation_context=None, user=None):
            self.received = (message, conversation_context, user)
            return {
                "assistant_response": "Here is a catalog result.",
                "movies": [],
                "tool_calls": [],
                "retrieval_method": "none",
            }

    agent = ContextAgent()
    app = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        agent_service=agent,
        auth_service=AuthService(),
    )
    context = [{"role": "user", "content": "I like clever mysteries."}]

    response = app.test_client().post(
        "/api/agent/chat",
        headers={"Authorization": "Bearer signed-in-token"},
        json={"message": "Something funny too.", "conversation": context},
    )

    assert response.status_code == 200
    assert agent.received[0] == "Something funny too."
    assert agent.received[1] == context
    assert agent.received[2].user_id == "11111111-1111-4111-8111-111111111111"
