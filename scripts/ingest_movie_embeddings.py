import argparse
import hashlib
import logging
import math
from pathlib import Path

import pandas as pd

from config import Config
from embedding_service import SentenceTransformerEmbeddingService, build_movie_document
from movie_repository import PostgresMovieEmbeddingRepository


LOGGER = logging.getLogger("movie_embedding_ingestion")


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).split())


def normalize_movie_records(rows: list[dict]) -> list[dict]:
    records = []
    for row in rows:
        raw_id = row.get("id")
        if raw_id is None or pd.isna(raw_id):
            LOGGER.warning("Skipping a movie row without a TMDB identifier.")
            continue
        try:
            numeric_id = float(raw_id)
        except (TypeError, ValueError):
            LOGGER.warning("Skipping a movie row with an invalid TMDB identifier.")
            continue
        if not math.isfinite(numeric_id) or not numeric_id.is_integer():
            LOGGER.warning("Skipping a movie row with an invalid TMDB identifier.")
            continue
        if numeric_id <= 0:
            LOGGER.warning("Skipping a movie row with a non-positive TMDB identifier.")
            continue

        movie = {
            "tmdb_id": int(numeric_id),
            "title": _text(row.get("title")),
            "genres": _text(row.get("genres")),
            "overview": _text(row.get("overview")),
        }
        document = build_movie_document(movie)
        content_hash = hashlib.sha256(document.encode("utf-8")).hexdigest()
        movie["document"] = document
        movie["content_hash"] = content_hash
        records.append(movie)
    return records


def ingest_batch(
    rows: list[dict],
    repository: PostgresMovieEmbeddingRepository,
    embedding_service: SentenceTransformerEmbeddingService,
) -> tuple[int, int]:
    records = normalize_movie_records(rows)
    if not records:
        return 0, 0

    repository.upsert_movies(records)
    embeddable = [record for record in records if record["document"]]
    repository.delete_embeddings(
        [
            record["tmdb_id"]
            for record in records
            if not record["document"]
        ],
        embedding_service.model_id,
    )
    for record in records:
        if not record["document"]:
            LOGGER.warning(
                "Movie %s has no title, genres, or overview; metadata saved without an embedding.",
                record["tmdb_id"],
            )
    existing_hashes = repository.existing_embedding_hashes(
        [record["tmdb_id"] for record in embeddable],
        embedding_service.model_id,
    )
    changed_records = [
        record
        for record in embeddable
        if existing_hashes.get(record["tmdb_id"]) != record["content_hash"]
    ]
    vectors = (
        embedding_service.embed_documents(
            [record["document"] for record in changed_records]
        )
        if changed_records
        else []
    )
    repository.upsert_embeddings(
        [
            {
                "tmdb_id": record["tmdb_id"],
                "embedding": vector,
                "content_hash": record["content_hash"],
            }
            for record, vector in zip(changed_records, vectors)
        ],
        embedding_service.model_id,
    )
    return len(records), len(changed_records)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch-ingest movie metadata and versioned embeddings into Supabase PostgreSQL."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Config.MOVIES_CSV,
        help="Path to the movie CSV (defaults to MOVIES_CSV).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=Config.EMBEDDING_BATCH_SIZE,
        help="Rows per resumable database/model batch.",
    )
    args = parser.parse_args(argv)
    if not Config.DATABASE_URL:
        parser.error("DATABASE_URL must be configured in the environment.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if not args.csv.is_file():
        parser.error(f"Movie CSV does not exist: {args.csv}")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    repository = PostgresMovieEmbeddingRepository(
        Config.DATABASE_URL,
        dimension=Config.EMBEDDING_DIMENSION,
    )
    embedding_service = SentenceTransformerEmbeddingService(
        Config.EMBEDDING_MODEL_NAME,
        Config.EMBEDDING_MODEL_REVISION,
        dimension=Config.EMBEDDING_DIMENSION,
        batch_size=args.batch_size,
    )

    total_movies = 0
    total_embedded = 0
    for chunk in pd.read_csv(args.csv, chunksize=args.batch_size):
        movies, embedded = ingest_batch(
            chunk.to_dict(orient="records"),
            repository,
            embedding_service,
        )
        total_movies += movies
        total_embedded += embedded
        LOGGER.info(
            "Processed %s movie rows; generated %s new or changed embeddings.",
            total_movies,
            total_embedded,
        )

    LOGGER.info(
        "Ingestion complete: %s movie rows processed, %s embeddings generated.",
        total_movies,
        total_embedded,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
