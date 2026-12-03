import base64
import json

import pandas as pd

from app import _configured_origins, create_app
from config import resolve_supabase_public_key
from recommendation_service import RecommendationService
from request_rate_limiter import RequestRateLimiter


def test_configured_origins_reject_non_origins_and_credentials():
    assert _configured_origins(
        [
            "https://demoreco.example",
            "http://localhost:5173",
            "https://user:password@example.test",
            "https://demoreco.example/path",
            "file://demoreco.example",
        ]
    ) == {
        "https://demoreco.example",
        "http://localhost:5173",
    }


def test_rate_limiter_resets_windows_and_separates_endpoint_limits():
    now = [0.0]
    limiter = RequestRateLimiter(
        general_limit=1,
        agent_limit=2,
        window_seconds=60,
        max_clients=2,
        clock=lambda: now[0],
    )

    assert limiter.check("client-a", "api") == (True, 0)
    assert limiter.check("client-a", "api") == (False, 60)
    assert limiter.check("client-a", "agent") == (True, 0)
    assert limiter.check("client-a", "agent") == (True, 0)
    assert limiter.check("client-a", "agent") == (False, 60)
    now[0] = 60.0
    assert limiter.check("client-a", "api") == (True, 0)


def test_api_rate_limit_and_cors_headers():
    recommender = RecommendationService(pd.DataFrame([{"title": "Sample"}]))
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": "",
            "API_RATE_LIMIT_PER_MINUTE": 1,
            "CORS_ALLOWED_ORIGINS": "https://frontend.example",
        },
        recommender_service=recommender,
    )
    client = app.test_client()

    first = client.get(
        "/api/movies/genres",
        headers={"Origin": "https://frontend.example"},
    )
    second = client.get(
        "/api/movies/genres",
        headers={"Origin": "https://frontend.example"},
    )
    disallowed = client.get(
        "/api/config",
        headers={"Origin": "https://attacker.example"},
    )

    assert first.status_code == 200
    assert first.headers["Access-Control-Allow-Origin"] == "https://frontend.example"
    assert second.status_code == 429
    assert 1 <= int(second.headers["Retry-After"]) <= 60
    assert "Access-Control-Allow-Origin" not in disallowed.headers
    assert first.headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors 'none'" in first.headers["Content-Security-Policy"]


def test_readiness_requires_and_checks_database_connectivity():
    recommender = RecommendationService(pd.DataFrame([{"title": "Sample"}]))

    class ReadyRepository:
        def ping(self):
            return None

    class UnavailableRepository:
        def ping(self):
            from movie_repository import RepositoryError

            raise RepositoryError("connection details must stay private")

    missing_repository = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        recommender_service=recommender,
    ).test_client()
    ready_repository = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        recommender_service=recommender,
        movie_repository=ReadyRepository(),
    ).test_client()
    unavailable_repository = create_app(
        {"TESTING": True, "DATABASE_URL": ""},
        recommender_service=recommender,
        movie_repository=UnavailableRepository(),
    ).test_client()

    assert missing_repository.get("/health").status_code == 200
    assert missing_repository.get("/ready").status_code == 503
    assert ready_repository.get("/ready").get_json() == {"status": "ready"}
    unavailable = unavailable_repository.get("/ready")
    assert unavailable.status_code == 503
    assert b"connection details" not in unavailable.data


def test_supabase_public_key_resolution_prefers_publishable_and_rejects_secret():
    assert (
        resolve_supabase_public_key(
            "sb_publishable_public-value",
            "sb_secret_must-not-be-used",
        )
        == "sb_publishable_public-value"
    )
    assert (
        resolve_supabase_public_key(
            "sb_secret_must-not-be-used",
            "sb_secret_also-private",
        )
        is None
    )


def test_supabase_public_key_resolution_supports_only_legacy_anon_jwts():
    def token_for_role(role):
        payload = base64.urlsafe_b64encode(
            json.dumps({"role": role}).encode()
        ).decode().rstrip("=")
        return f"header.{payload}.signature"

    anon_token = token_for_role("anon")
    service_role_token = token_for_role("service_role")

    assert resolve_supabase_public_key(None, anon_token) == anon_token
    assert resolve_supabase_public_key(None, service_role_token) is None


def test_public_config_exposes_only_supabase_public_client_settings():
    recommender = RecommendationService(pd.DataFrame([{"title": "Sample"}]))
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": "",
            "SUPABASE_URL": "https://project.supabase.co",
            "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_public-value",
            "SUPABASE_ANON_KEY": "sb_secret_must-not-be-used",
            "SUPABASE_SECRET_KEY": "sb_secret_never-expose",
        },
        recommender_service=recommender,
    )

    response = app.test_client().get("/api/config")

    assert response.status_code == 200
    assert response.get_json() == {
        "supabase_url": "https://project.supabase.co",
        "supabase_publishable_key": "sb_publishable_public-value",
        "supabase_anon_key": "sb_publishable_public-value",
    }
    assert b"sb_secret_" not in response.data
    assert "https://project.supabase.co" in response.headers[
        "Content-Security-Policy"
    ]


def test_public_config_does_not_expose_secret_when_no_public_key_is_set():
    recommender = RecommendationService(pd.DataFrame([{"title": "Sample"}]))
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": "",
            "SUPABASE_URL": "https://project.supabase.co",
            "SUPABASE_PUBLISHABLE_KEY": "",
            "SUPABASE_ANON_KEY": "sb_secret_never-expose",
            "SUPABASE_SECRET_KEY": "sb_secret_never-expose",
        },
        recommender_service=recommender,
    )

    response = app.test_client().get("/api/config")

    assert response.status_code == 200
    assert response.get_json() == {
        "supabase_url": "",
        "supabase_publishable_key": "",
        "supabase_anon_key": "",
    }
    assert b"sb_secret_" not in response.data


def test_gunicorn_worker_warms_the_shared_embedding_service(monkeypatch):
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    warmups = []
    service = SimpleNamespace(
        embedding_service=SimpleNamespace(warmup=lambda: warmups.append(True))
    )
    app_module = SimpleNamespace(
        app=SimpleNamespace(extensions={"semantic_search_service": service})
    )
    monkeypatch.setitem(sys.modules, "app", app_module)
    worker = SimpleNamespace(
        log=SimpleNamespace(
            info=lambda _message: None,
            error=lambda *_args: None,
        )
    )
    config_path = Path(__file__).resolve().parents[1] / "gunicorn.conf.py"
    config = runpy.run_path(str(config_path))

    config["post_worker_init"](worker)

    assert warmups == [True]


def test_gunicorn_worker_keeps_service_up_when_model_warmup_fails(monkeypatch):
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from embedding_service import EmbeddingError

    errors = []

    def fail_warmup():
        raise EmbeddingError("model unavailable")

    app_module = SimpleNamespace(
        app=SimpleNamespace(
            extensions={
                "semantic_search_service": SimpleNamespace(
                    embedding_service=SimpleNamespace(warmup=fail_warmup)
                )
            }
        )
    )
    monkeypatch.setitem(sys.modules, "app", app_module)
    worker = SimpleNamespace(
        log=SimpleNamespace(
            info=lambda _message: None,
            error=lambda *args: errors.append(args),
        )
    )
    config_path = Path(__file__).resolve().parents[1] / "gunicorn.conf.py"
    config = runpy.run_path(str(config_path))

    config["post_worker_init"](worker)

    assert len(errors) == 1
    assert "model unavailable" in str(errors[0][1])
