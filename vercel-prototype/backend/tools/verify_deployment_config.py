import hashlib
import json
import sys
from pathlib import Path

from flask import Flask


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE_ROOT = BACKEND_ROOT.parent
FRONTEND_ROOT = PROTOTYPE_ROOT / "frontend"


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def env_names(path: Path) -> set[str]:
    return {
        line.split("=", 1)[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_configuration() -> None:
    backend_vercel = load_json(BACKEND_ROOT / "vercel.json")
    backend_function = backend_vercel["functions"]["app.py"]
    assert backend_vercel["fluid"] is True
    assert backend_function["maxDuration"] == 300
    for required in ("data/movies.csv", "templates/**", "static/**"):
        assert required in backend_function["includeFiles"]
    assert (BACKEND_ROOT / ".python-version").read_text().strip() == "3.12"
    assert (BACKEND_ROOT / "app.py").is_file()

    frontend_vercel = load_json(FRONTEND_ROOT / "vercel.json")
    assert frontend_vercel["buildCommand"] == "npm run build"
    assert frontend_vercel["outputDirectory"] == "dist"
    assert any(
        rewrite["destination"] == "/index.html"
        for rewrite in frontend_vercel["rewrites"]
    )
    csp = next(
        header["value"]
        for entry in frontend_vercel["headers"]
        for header in entry["headers"]
        if header["key"] == "Content-Security-Policy"
    )
    assert "https://*.supabase.co" in csp
    assert "https://*.vercel.app" in csp

    backend_variables = env_names(BACKEND_ROOT / ".env.example")
    assert {
        "DATABASE_URL",
        "GROQ_API_KEY",
        "SUPABASE_URL",
        "SUPABASE_PUBLISHABLE_KEY",
        "TMDB_API_KEY",
        "CORS_ALLOWED_ORIGINS",
        "VERCEL_SUPPORT_LARGE_FUNCTIONS",
    }.issubset(backend_variables)
    assert "VITE_API_BASE_URL" in env_names(
        FRONTEND_ROOT / ".env.example"
    )

    static_root = BACKEND_ROOT / "static"
    public_static_root = BACKEND_ROOT / "public" / "static"
    static_files = [path for path in static_root.rglob("*") if path.is_file()]
    assert static_files
    for path in static_files:
        public_path = public_static_root / path.relative_to(static_root)
        assert public_path.is_file()
        assert sha256(path) == sha256(public_path)

    print("Vercel Function config, Python 3.12 entrypoint, and SPA routing: passed")
    print("Backend/frontend environment variable names and CSP: passed")
    print(f"Public static asset mirror ({len(static_files)} files): passed")


def smoke_test_flask() -> None:
    from app import create_app

    test_app = create_app(
        test_config={
            "DATABASE_URL": None,
            "GROQ_API_KEY": None,
            "SUPABASE_URL": None,
            "SUPABASE_PUBLISHABLE_KEY": None,
            "SUPABASE_ANON_KEY": None,
            "TMDB_API_KEY": None,
            "TMDB_API_READ_ACCESS_TOKEN": None,
            "CORS_ALLOWED_ORIGINS": "https://frontend.example",
        }
    )
    assert isinstance(test_app, Flask)
    client = test_app.test_client()
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    search = client.post("/search", json={"query": "Toy Story"})
    assert search.status_code == 200
    assert search.json["movies"]
    cors = client.get(
        "/health", headers={"Origin": "https://frontend.example"}
    )
    assert cors.headers["Access-Control-Allow-Origin"] == (
        "https://frontend.example"
    )
    print(f"Flask health/home/static/search/CORS smoke tests: passed ({len(search.json['movies'])} search results)")


def main() -> None:
    sys.path.insert(0, str(BACKEND_ROOT))
    verify_configuration()
    smoke_test_flask()


if __name__ == "__main__":
    main()
