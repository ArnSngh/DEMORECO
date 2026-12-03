import os


workers = int(os.getenv("WEB_CONCURRENCY", "1"))
worker_class = "gthread"
threads = int(os.getenv("GUNICORN_THREADS", "4"))
timeout = 120
graceful_timeout = 30
keepalive = 5
accesslog = None
errorlog = "-"
capture_output = True
preload_app = False
limit_request_line = 4094
limit_request_fields = 100
limit_request_field_size = 8190


def post_worker_init(worker):
    from app import app
    from embedding_service import EmbeddingError

    semantic_service = app.extensions.get("semantic_search_service")
    if semantic_service is None:
        return

    try:
        semantic_service.embedding_service.warmup()
    except EmbeddingError as error:
        worker.log.error(
            "Embedding model warmup failed; semantic search may be unavailable: %s",
            error,
        )
    else:
        worker.log.info("Embedding model warmed before serving requests.")
