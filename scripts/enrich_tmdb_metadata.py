import argparse
import logging
import time

from config import Config
from movie_repository import PostgresMovieEmbeddingRepository, RepositoryError
from tmdb_service import TmdbNotConfigured, TmdbUnavailable, TmdbService


LOGGER = logging.getLogger("demoreco.tmdb_enrichment")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Refresh stale movie metadata from TMDB."
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--stale-days", type=int, default=30)
    parser.add_argument("--delay-seconds", type=float, default=0.25)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be greater than zero.")
    if args.stale_days < 0:
        parser.error("--stale-days cannot be negative.")
    if args.delay_seconds < 0:
        parser.error("--delay-seconds cannot be negative.")
    return args


def enrich_movies(repository, tmdb_service, movie_ids, delay_seconds=0.25):
    updated = 0
    missing = 0
    failed = 0
    for index, movie_id in enumerate(movie_ids):
        try:
            metadata = tmdb_service.get_movie(movie_id)
            if metadata is None:
                missing += 1
            elif repository.update_tmdb_metadata(metadata):
                updated += 1
            else:
                missing += 1
        except TmdbNotConfigured:
            raise
        except TmdbUnavailable:
            failed += 1
            LOGGER.warning(
                "TMDB enrichment failed for movie ID %s.",
                movie_id,
            )
        if delay_seconds and index + 1 < len(movie_ids):
            time.sleep(delay_seconds)
    return {"updated": updated, "missing": missing, "failed": failed}


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    if not Config.DATABASE_URL:
        raise SystemExit("DATABASE_URL is required for TMDB enrichment.")
    if not (
        Config.TMDB_API_KEY
        or Config.TMDB_API_READ_ACCESS_TOKEN
    ):
        raise SystemExit("TMDB API credentials are required for enrichment.")
    repository = PostgresMovieEmbeddingRepository(
        Config.DATABASE_URL,
        dimension=Config.EMBEDDING_DIMENSION,
    )
    tmdb_service = TmdbService(
        Config.TMDB_API_KEY,
        read_access_token=Config.TMDB_API_READ_ACCESS_TOKEN,
        base_url=Config.TMDB_API_BASE_URL,
    )
    try:
        movie_ids = repository.list_tmdb_refresh_candidates(
            limit=args.limit,
            stale_days=args.stale_days,
        )
    except RepositoryError as error:
        raise SystemExit(str(error)) from None
    LOGGER.info("Refreshing metadata for %s movies.", len(movie_ids))
    try:
        result = enrich_movies(
            repository,
            tmdb_service,
            movie_ids,
            delay_seconds=args.delay_seconds,
        )
    except TmdbNotConfigured as error:
        raise SystemExit(str(error)) from None
    LOGGER.info(
        "TMDB enrichment finished: %s updated, %s not found, %s failed.",
        result["updated"],
        result["missing"],
        result["failed"],
    )


if __name__ == "__main__":
    main()
