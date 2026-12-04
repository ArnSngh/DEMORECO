# Phase 2: semantic and hybrid movie search

## Database schema and migrations

Apply the SQL files in `migrations/` to the Supabase PostgreSQL database, in numeric order:

1. `001_enable_pgvector.sql` enables the `vector` extension.
2. `002_create_movies_and_embeddings.sql` creates the movie catalog and versioned 384-dimensional embeddings.
3. `003_add_cosine_hnsw_index.sql` adds the HNSW cosine index.

`movies.tmdb_id` uses the `id` column from `data/movies.csv`. Each embedding is keyed by `(tmdb_id, model_id)` and records its input-content hash plus creation/update timestamps. The model identifier contains both the model name and immutable Hugging Face revision, so future model upgrades can coexist without confusing or overwriting old vectors.

The index uses `vector_cosine_ops`, matching the `<=>` cosine-distance operator used by search. HNSW is used for the current 4,803-row catalog and provides an indexed path as the catalog grows. Search SQL is parameterized; the database connection string is read only from server-side `DATABASE_URL`.

## Embedding pipeline

The encoder uses the pinned `sentence-transformers/all-MiniLM-L6-v2` ONNX model and tokenizer at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. ONNX Runtime executes on CPU with one intra-op and inter-op thread; attention-mask mean pooling reproduces the original Sentence Transformers output. A parity check across 100 original catalog documents measured minimum cosine similarity `0.999999881` and maximum absolute difference `1.80e-7` against the previous runtime. Documents are assembled in title, genres, overview order, skipping missing values and normalizing whitespace. Queries use the same encoder. Both are checked for a finite, non-zero vector of exactly 384 dimensions and L2-normalized before storage or retrieval.

The approximately 90.4 MB ONNX model is downloaded at worker startup and cached under `HF_HOME`, then loaded once per application worker with concurrent initialization protected by a lock. Existing vector rows keep the same model ID and do not require re-ingestion. The repository keeps a thread-safe psycopg connection pool per worker (one warm connection, up to two concurrent connections), reusing TLS/database sessions between searches.

Run the batch ingestion after applying migrations and setting `DATABASE_URL`:

```powershell
python -m scripts.ingest_movie_embeddings --batch-size 32
```

The command reads the source CSV in chunks. It upserts movie metadata, compares a SHA-256 hash of each normalized embedding document with the stored hash for that model revision, and generates vectors only for new or changed records. Each batch is committed independently, so rerunning the command resumes safely after interruption. Rows with invalid IDs are logged and skipped; rows with IDs but no usable metadata keep their catalog record and are explicitly skipped for embeddings.

`EMBEDDING_MODEL_REVISION` may override the default only with a 40-character immutable commit SHA. `EMBEDDING_BATCH_SIZE` controls the default batch size. No provider API key is needed for this phase.

## API routes

- `POST /search` remains the Phase 1 TF-IDF-only endpoint and returns title strings in the existing `{"movies": [...]}` shape.
- `POST /search/semantic` accepts `{"query": "...", "limit": 10}` and returns movie records with a cosine `similarity`/`score`.
- `POST /search/hybrid` uses both retrievers and returns movie records with `tfidf_score`, `semantic_score`, and fused `score`.

Semantic routes return an explicit `503` error if the database/model is unavailable or the database is not configured. They do not silently substitute TF-IDF results. The legacy endpoint remains usable without a database connection.

## Hybrid ranking

The hybrid service uses weighted Reciprocal Rank Fusion:

```text
fused_score(movie) =
    tfidf_weight / (rrf_k + tfidf_rank)
  + semantic_weight / (rrf_k + semantic_rank)
```

Ranks are one-based; movies absent from one result list contribute only the other list’s term. The default weights are `0.5` each and `rrf_k=60`. `HYBRID_TFIDF_WEIGHT`, `HYBRID_SEMANTIC_WEIGHT`, `HYBRID_RRF_K`, and `SEMANTIC_CANDIDATE_LIMIT` configure the blend on the backend. A zero weight disables that retriever. Results are deduplicated by TMDB ID and sorted deterministically on ties.

## Evaluation

`evaluation/benchmark.json` retains the original four queries and adds 100 manually authored plot-intent queries, each labeled to a distinct catalog movie across 19 genres. Run:

```powershell
python -m evaluation.evaluate_retrieval --k 5
```

The evaluator compares TF-IDF, semantic, and hybrid top-50 retrieval, reports Precision@5, Recall@5, MRR, NDCG@5, mean latency, and median latency, and appends each run to `evaluation/results.jsonl`. It records model initialization and connection-pool warm-up separately from query latency, then reuses each query embedding between semantic and hybrid evaluation. The results file is ignored by Git. Evaluation needs the migrations, populated embeddings, `DATABASE_URL`, and network access to download the pinned model on first use; subsequent runs use the configured cache.

The database integration test is separate and skipped unless explicitly enabled:

```powershell
$env:RUN_SUPABASE_INTEGRATION_TESTS = "1"
python -m pytest tests/integration/test_supabase_live.py
```
