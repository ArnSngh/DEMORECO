import math
from collections.abc import Callable


def _movie_id(movie: dict) -> str | None:
    value = movie.get("tmdb_id", movie.get("id"))
    return None if value is None else str(value)


def retrieval_metrics(
    results: list[dict], relevant_ids: list[int | str], k: int = 5
) -> dict[str, float]:
    if k <= 0:
        raise ValueError("Evaluation cutoff must be positive.")
    relevant = {str(movie_id) for movie_id in relevant_ids}
    ranked_ids = [_movie_id(movie) for movie in results[:k]]
    hits = [movie_id in relevant for movie_id in ranked_ids]
    relevant_hits = sum(hits)

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, movie in enumerate(results, start=1)
            if _movie_id(movie) in relevant
        ),
        0.0,
    )
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, is_relevant in enumerate(hits, start=1)
        if is_relevant
    )
    ideal_relevant = min(k, len(relevant))
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    return {
        f"precision_at_{k}": relevant_hits / k,
        f"recall_at_{k}": relevant_hits / len(relevant) if relevant else 0.0,
        "mrr": reciprocal_rank,
        f"ndcg_at_{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
    }


def evaluate_retrievers(
    benchmark: list[dict],
    retrievers: dict[str, Callable[[str, int], list[dict]]],
    k: int = 5,
    model_id: str | None = None,
    retrieval_limit: int = 50,
    ranking_config: dict | None = None,
) -> dict:
    from datetime import datetime, timezone
    from statistics import mean, median
    from time import perf_counter

    if k <= 0 or retrieval_limit < k:
        raise ValueError("Retrieval limit must be greater than or equal to k.")

    method_results = {}
    for method_name, retrieve in retrievers.items():
        per_query = []
        for item in benchmark:
            started_at = perf_counter()
            results = retrieve(item["query"], retrieval_limit)
            latency_ms = (perf_counter() - started_at) * 1000
            metrics = retrieval_metrics(results, item["relevant_tmdb_ids"], k)
            per_query.append(
                {
                    "query": item["query"],
                    "metrics": metrics,
                    "latency_ms": latency_ms,
                }
            )

        metric_names = (
            list(per_query[0]["metrics"])
            if per_query
            else [
                f"precision_at_{k}",
                f"recall_at_{k}",
                "mrr",
                f"ndcg_at_{k}",
            ]
        )
        method_results[method_name] = {
            "metrics": {
                name: mean(item["metrics"][name] for item in per_query)
                if per_query
                else 0.0
                for name in metric_names
            },
            "latency_ms": {
                "mean": mean(item["latency_ms"] for item in per_query)
                if per_query
                else 0.0,
                "p50": median(item["latency_ms"] for item in per_query)
                if per_query
                else 0.0,
            },
            "queries": per_query,
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "k": k,
        "retrieval_limit": retrieval_limit,
        "model_id": model_id,
        "ranking_config": ranking_config or {},
        "methods": method_results,
    }
