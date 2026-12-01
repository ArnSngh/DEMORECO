import json
from pathlib import Path


def test_benchmark_has_at_least_100_diverse_unique_queries():
    benchmark_path = (
        Path(__file__).resolve().parents[1] / "evaluation" / "benchmark.json"
    )
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    curated = benchmark[4:]

    assert len(benchmark) >= 100
    assert len({item["query"] for item in benchmark}) == len(benchmark)
    assert len({item["relevant_tmdb_ids"][0] for item in curated}) == len(curated)
    assert len({item["genre"] for item in curated}) >= 15
    assert all(item["relevant_tmdb_ids"] for item in benchmark)
