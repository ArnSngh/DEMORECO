from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from config import Config
from recommendation_service import RecommendationService


def _api_error(code: str, message: str, status: int):
    return jsonify({"error": {"code": code, "message": message}}), status


def create_app(test_config=None, recommender_service=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    service = recommender_service
    if service is None:
        service = RecommendationService.from_csv(app.config["MOVIES_CSV"])
    app.extensions["recommendation_service"] = service

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/search")
    def search():
        if not request.is_json:
            return _api_error(
                "invalid_content_type",
                "Content-Type must be application/json.",
                400,
            )

        payload = request.get_json(silent=True)
        if payload is None:
            return _api_error("invalid_json", "Request body must be valid JSON.", 400)
        if not isinstance(payload, dict):
            return _api_error("invalid_request", "JSON body must be an object.", 400)

        query = payload.get("query", "")
        if not isinstance(query, str):
            return _api_error("invalid_query", "Query must be a string.", 400)

        query = query.strip()
        if len(query) > app.config["MAX_QUERY_LENGTH"]:
            return _api_error(
                "query_too_long",
                f"Query must be at most {app.config['MAX_QUERY_LENGTH']} characters.",
                400,
            )

        if not query:
            return jsonify({"movies": []})

        movies = service.recommend_by_query(query)
        return jsonify({"movies": movies})

    @app.errorhandler(RequestEntityTooLarge)
    def handle_request_too_large(_error):
        return _api_error("request_too_large", "Request body is too large.", 413)

    return app


app = create_app()


def recommend_movies(query):
    """Keep the original app-level helper available to existing callers."""
    service = app.extensions["recommendation_service"]
    return service.recommend_by_query(query)


if __name__ == "__main__":
    app.run(
        host=app.config["HOST"],
        port=app.config["PORT"],
        debug=app.config["DEBUG"],
    )
