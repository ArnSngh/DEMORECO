import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from config import Config
from embedding_service import SentenceTransformerEmbeddingService
from evaluation.metrics import evaluate_retrievers
from hybrid_recommendation_service import HybridRecommendationService
from movie_repository import PostgresMovieEmbeddingRepository
from recommendation_service import RecommendationService
from semantic_search_service import SemanticSearchService


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate TF-IDF, semantic, and hybrid movie retrieval."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path(__file__).with_name("benchmark.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("results.jsonl"),
    )
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args(argv)
    if not Config.DATABASE_URL:
        parser.error("DATABASE_URL must be configured in the environment.")
    if args.k <= 0 or args.k > Config.MAX_SEARCH_LIMIT:
        parser.error(f"--k must be between 1 and {Config.MAX_SEARCH_LIMIT}.")
    if not args.benchmark.is_file():
        parser.error(f"Benchmark file does not exist: {args.benchmark}")

    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    tfidf_service = RecommendationService.from_csv(Config.MOVIES_CSV)
    embedding_service = SentenceTransformerEmbeddingService(
        Config.EMBEDDING_MODEL_NAME,
        Config.EMBEDDING_MODEL_REVISION,
        dimension=Config.EMBEDDING_DIMENSION,
        batch_size=Config.EMBEDDING_BATCH_SIZE,
    )
    model_warmup_started = perf_counter()
    embedding_service.warmup()
    model_warmup_ms = (perf_counter() - model_warmup_started) * 1000
    repository = PostgresMovieEmbeddingRepository(
        Config.DATABASE_URL,
        dimension=Config.EMBEDDING_DIMENSION,
    )
    semantic_service = SemanticSearchService(
        embedding_service,
        repository,
    )
    database_warmup_ms = 0.0
    if benchmark:
        warmup_embedding = embedding_service.embed_query(
            "semantic retrieval warmup"
        )
        database_warmup_started = perf_counter()
        repository.search(
            warmup_embedding,
            embedding_service.model_id,
            limit=1,
        )
        database_warmup_ms = (perf_counter() - database_warmup_started) * 1000
    query_embedding_cache = {}

    def cached_semantic_search(query, limit):
        if query not in query_embedding_cache:
            query_embedding_cache[query] = embedding_service.embed_query(query)
        return semantic_service.search_with_embedding(
            query_embedding_cache[query],
            limit,
        )

    evaluation_semantic_service = SimpleNamespace(
        search=cached_semantic_search
    )
    hybrid_service = HybridRecommendationService(
        tfidf_service,
        evaluation_semantic_service,
        tfidf_weight=Config.HYBRID_TFIDF_WEIGHT,
        semantic_weight=Config.HYBRID_SEMANTIC_WEIGHT,
        rrf_k=Config.HYBRID_RRF_K,
        candidate_limit=Config.SEMANTIC_CANDIDATE_LIMIT,
    )
    result = evaluate_retrievers(
        benchmark,
        {
            "tfidf": lambda query, limit: tfidf_service.search_by_query(
                query, limit
            ),
            "semantic": cached_semantic_search,
            "hybrid": hybrid_service.recommend,
        },
        k=args.k,
        model_id=embedding_service.model_id,
        retrieval_limit=max(args.k, 50),
        ranking_config={
            "tfidf_weight": Config.HYBRID_TFIDF_WEIGHT,
            "semantic_weight": Config.HYBRID_SEMANTIC_WEIGHT,
            "rrf_k": Config.HYBRID_RRF_K,
            "candidate_limit": Config.SEMANTIC_CANDIDATE_LIMIT,
        },
    )
    result["warmup_ms"] = {
        "model_initialization": model_warmup_ms,
        "database_pool": database_warmup_ms,
    }
    result["embedding_evaluation"] = {
        "unique_queries_encoded": len(query_embedding_cache),
        "hybrid_reuses_semantic_query_embeddings": True,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Evaluation results appended to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
