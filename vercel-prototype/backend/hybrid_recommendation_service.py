import math


class HybridRecommendationService:
    def __init__(
        self,
        tfidf_service,
        semantic_service,
        tfidf_weight: float = 0.5,
        semantic_weight: float = 0.5,
        rrf_k: int = 60,
        candidate_limit: int = 50,
    ):
        if (
            not math.isfinite(tfidf_weight)
            or not math.isfinite(semantic_weight)
            or tfidf_weight < 0
            or semantic_weight < 0
        ):
            raise ValueError("Hybrid ranking weights cannot be negative.")
        if tfidf_weight + semantic_weight <= 0:
            raise ValueError("At least one hybrid ranking weight must be positive.")
        if rrf_k <= 0 or candidate_limit <= 0:
            raise ValueError("RRF constant and candidate limit must be positive.")

        self.tfidf_service = tfidf_service
        self.semantic_service = semantic_service
        self.tfidf_weight = tfidf_weight
        self.semantic_weight = semantic_weight
        self.rrf_k = rrf_k
        self.candidate_limit = candidate_limit

    def recommend(self, query: str, limit: int = 10) -> list[dict]:
        if not isinstance(query, str) or not query.strip() or limit <= 0:
            return []

        candidate_limit = max(limit, self.candidate_limit)
        tfidf_results = (
            self.tfidf_service.search_by_query(query, candidate_limit)
            if self.tfidf_weight > 0
            else []
        )
        semantic_results = (
            self.semantic_service.search(query, candidate_limit)
            if self.semantic_weight > 0
            else []
        )

        fused = {}
        self._add_ranked_results(
            fused, tfidf_results, "tfidf", self.tfidf_weight
        )
        self._add_ranked_results(
            fused, semantic_results, "semantic", self.semantic_weight
        )

        ranked = sorted(
            fused.values(),
            key=lambda movie: (
                -movie["score"],
                movie["title"].casefold(),
                str(movie["tmdb_id"]),
            ),
        )
        return ranked[:limit]

    def _add_ranked_results(
        self, fused: dict, results: list[dict], source: str, weight: float
    ) -> None:
        if weight <= 0:
            return

        for rank, result in enumerate(results, start=1):
            movie_id = result.get("tmdb_id")
            key = (
                ("tmdb_id", str(movie_id))
                if movie_id is not None
                else ("title", result.get("title", "").strip().casefold())
            )
            movie = fused.setdefault(
                key,
                {
                    "tmdb_id": movie_id,
                    "title": result.get("title", ""),
                    "genres": result.get("genres", ""),
                    "overview": result.get("overview", ""),
                    "score": 0.0,
                    "tfidf_score": None,
                    "semantic_score": None,
                },
            )
            for field in ("title", "genres", "overview"):
                if not movie[field] and result.get(field):
                    movie[field] = result[field]

            movie["score"] += weight / (self.rrf_k + rank)
            component_score = result.get("score", result.get("similarity"))
            if component_score is not None:
                movie[f"{source}_score"] = float(component_score)
