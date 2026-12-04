# DEMORECO

DEMORECO is a movie-discovery application with a Flask API, the existing
TF-IDF recommender, semantic and hybrid retrieval, a Groq tool-calling agent,
Supabase Auth and user-scoped preferences, and TMDB movie metadata. The
cinematic background video and original CSV datasets are retained.

## Architecture

```text
Browser (Vercel static frontend or Flask-served frontend)
  ├─ Catalog/search APIs ──> Flask ──> TF-IDF / ONNX semantic / hybrid services
  │                                      └─> Supabase PostgreSQL + pgvector
  ├─ AI chat ──────────────> Flask ──> Groq tool calls ──> canonical DB records
  ├─ Sign-up/sign-in ──────────────────> Supabase Auth
  └─ Preferences/watchlist ─> Flask ──> Supabase PostgREST with user JWT + RLS

Flask ──> TMDB API for on-demand movie metadata
Offline scripts ──> CSV ingestion / TMDB metadata refresh
```

Recommendation logic lives outside the Flask routes. The Groq agent can only
return movies hydrated from the database. TMDB metadata is additive to the
existing movie records; the TF-IDF baseline and original `/` and `/search`
contracts remain available.

## Prerequisites

- Python 3.11
- Node.js 22 and npm
- Supabase project with PostgreSQL, `pgvector`, and Auth enabled
- Optional Groq API key and a Groq model that supports function calling
- Optional TMDB API key or TMDB read access token

No live external integration or deployment is performed by the automated test
suite.

## Local setup

From the project directory in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
npm.cmd install
```

Set the required values in `.env` locally. Never commit `.env`. Use the
Supabase **Session Pooler** PostgreSQL URI for `DATABASE_URL`; the backend
forces SSL. The service-role key is neither required nor accepted by the
frontend.

To run Flask and use the same-origin frontend:

```powershell
python app.py
```

Open `http://127.0.0.1:5001`. Flask debug mode is off by default. To work on the
Vite frontend separately, set `VITE_API_BASE_URL=http://127.0.0.1:5001` and
`CORS_ALLOWED_ORIGINS=http://localhost:5173` in the environment, then run in
separate terminals:

```powershell
python app.py
npm.cmd run dev
```

## Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Yes for catalog, semantic search, and agent | PostgreSQL Session Pooler URI; SSL is required by the repository |
| `SUPABASE_URL` | Yes for authentication and user data | Supabase project URL |
| `SUPABASE_PUBLISHABLE_KEY` | Yes for authentication and user data | Preferred public Supabase key; delivered by `/api/config`, never bundled |
| `SUPABASE_ANON_KEY` | Legacy fallback | Public anon JWT; used only when no valid publishable key is set |
| `GROQ_API_KEY` | Optional | Server-only Groq credential |
| `GROQ_MODEL` | Optional | Groq model identifier supporting tool calls |
| `TMDB_API_KEY` | Optional | Server-only TMDB API key |
| `TMDB_API_READ_ACCESS_TOKEN` | Optional | Server-only TMDB bearer token; preferred when supplied |
| `CORS_ALLOWED_ORIGINS` | Production required for a separate frontend | Comma-separated exact frontend origins, with no wildcard |
| `TRUST_PROXY_HEADERS` | Set `true` on Render | Trust one reverse-proxy hop for client IP and HTTPS detection |
| `API_RATE_LIMIT_PER_MINUTE` | No | Per-process API limit; defaults to 120 requests per minute and client |
| `AGENT_RATE_LIMIT_PER_MINUTE` | No | Per-process agent limit; defaults to 10 requests per minute and client |
| `VITE_API_BASE_URL` | Vercel required | Absolute Render API origin, without a trailing slash |
| `MOVIES_CSV` | No | CSV path; defaults to `data/movies.csv` |
| `EMBEDDING_MODEL_REVISION` | No | Immutable revision of the pinned ONNX embedding model |
| `EMBEDDING_BATCH_SIZE` | No | Documents per local embedding batch |
| `HF_HOME` | No | Hugging Face model cache directory; Render uses ephemeral `/tmp` |
| `HYBRID_TFIDF_WEIGHT` | No | TF-IDF Reciprocal Rank Fusion weight |
| `HYBRID_SEMANTIC_WEIGHT` | No | Semantic Reciprocal Rank Fusion weight |

The frontend retrieves the Supabase URL and public key from the backend's
`/api/config` endpoint. Do not put Supabase keys, `DATABASE_URL`,
`GROQ_API_KEY`, `TMDB_API_KEY`, or a TMDB read token in `VITE_*` variables.
`SUPABASE_SECRET_KEY` is not used by the application and must never be returned
by `/api/config` or sent to the browser. Set `SUPABASE_URL` to the exact HTTPS
Project URL shown in Supabase; its hostname must resolve in DNS.

See [.env.example](./.env.example) for names and non-secret defaults.
Semantic inference uses the same pinned `all-MiniLM-L6-v2` ONNX model,
tokenizer, 384-dimensional mean pooling, and normalized vectors as the previous
Sentence Transformers path. It downloads the model at process startup and
caches it under `HF_HOME`; existing pgvector rows retain the same model ID and
do not require re-ingestion.

## Database setup

Apply the versioned SQL migrations in order using the Supabase SQL editor or
your controlled migration workflow:

1. `migrations/001_enable_pgvector.sql`
2. `migrations/002_create_movies_and_embeddings.sql`
3. `migrations/003_add_cosine_hnsw_index.sql`
4. `migrations/004_user_preferences_rls.sql`
5. `migrations/005_tmdb_movie_metadata.sql`
6. `migrations/006_preference_updated_at.sql`
7. `migrations/007_harden_user_preferences_rls.sql`
8. `migrations/008_add_not_interested_movie_feedback.sql`

Migrations are **not** run automatically by the application or Render. Review
each SQL file and apply it to the intended project. Migration 004 enables
Row Level Security on movie preferences, genre preferences, and watchlists;
the backend uses the verified user's JWT and the anon key for PostgREST
requests, so those policies remain in force. Do not provide a service-role key.
Migration 007 grants genre-preference table access to `authenticated` and
restricts all user-data policies and the delete-preferences RPC to that role.
Migration 008 extends the movie-preference constraint for the `-2` Not
Interested feedback value; existing feedback rows and RLS policies are unchanged.
Read-only checks against the currently configured Supabase database confirmed
the effects of migrations 007 and 008. Verify the state of migrations 001–006
and any different target project before applying SQL; apply only migrations
that are missing.

Populate movie records and embeddings from the existing CSV:

```powershell
python scripts/ingest_movie_embeddings.py --batch-size 32
```

TMDB metadata can be populated incrementally. The script selects records
without recent metadata, so reruns resume without re-requesting fresh records:

```powershell
python scripts/enrich_tmdb_metadata.py --limit 100 --stale-days 30
```

Movie details also attempt an on-demand TMDB refresh when no metadata has been
stored. TMDB credentials are used only by the backend and enrichment script.
Neither script changes the source CSV.

## API

All JSON endpoints return structured errors as `{"error":{"code":"…","message":"…"}}`.

| Method and path | Purpose |
| --- | --- |
| `GET /` | Flask-served frontend |
| `GET /health` | Liveness health check |
| `GET /ready` | Readiness check; verifies PostgreSQL connectivity |
| `POST /search` | Backward-compatible TF-IDF title search; body: `{"query":"…"}` |
| `POST /search/semantic` | Semantic retrieval |
| `POST /search/hybrid` | TF-IDF + semantic retrieval |
| `GET /api/config` | Supabase URL and public publishable/anon key only |
| `GET /api/movies/genres` | Supported TMDB genre IDs and labels |
| `POST /api/movies/search` | Database-backed movie search and optional genre/year filters |
| `GET /api/movies/{movie_id}` | Database-backed details with optional TMDB metadata enrichment |
| `GET /api/movies/{movie_id}/similar` | Similar database movies |
| `POST /api/agent/chat` | Groq tool-based chat; accepts optional signed-in auth and up to eight prior user/assistant messages |
| `POST /api/recommendations/personalized` | Authenticated preference-aware recommendations, excluding watchlist movies |
| `GET/DELETE /api/me/preferences` | View or delete the signed-in user's preferences |
| `PUT/DELETE /api/me/preferences/movies/{movie_id}` | Like (`1`), dislike (`-1`), mark not interested (`-2`), or clear feedback |
| `PUT /api/me/preferences/genres` | Save a genre preference |
| `DELETE /api/me/preferences/genres` | Remove one genre preference |
| `GET/POST /api/me/watchlist` | View or add to the signed-in user's watchlist |
| `DELETE /api/me/watchlist/{movie_id}` | Remove a watchlist movie |

Catalog search accepts `query`, `method` (`tfidf`, `semantic`, `hybrid`),
`limit`, optional `genre_id`, and optional `year`. An empty query returns
popular movies from the database. Authenticated endpoints require
`Authorization: Bearer <Supabase access token>`. User identity is verified
against Supabase Auth; the API does not accept a client-supplied user ID.

The database stores canonical movie records in `movies`, versioned vectors in
`movie_embeddings`, and private user data in `user_movie_preferences`,
`user_genre_preferences`, and `user_watchlist`. The pgvector cosine HNSW
index and per-user RLS policies are defined by the migrations above.

## Tests and checks

```powershell
python -m pytest -q
python -m compileall -q app.py config.py movie_repository.py movie_catalog_service.py tmdb_service.py scripts tests
npm.cmd run build
python -m pip_audit -r requirements.txt
git diff --check
```

Tests mock Groq, Supabase Auth/PostgREST, and TMDB. They do not require live
credentials. The in-memory rate limiter is shared between threads in a single
Gunicorn worker; if the service is scaled across multiple instances, use an
edge or shared-store rate limiter for a global quota.

## Deployment

### Render backend

1. Review `render.yaml` and connect the repository as a Render Blueprint.
   `autoDeploy` is disabled to prevent deployment without an explicit action.
2. Supply `DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`
   (or the legacy `SUPABASE_ANON_KEY`),
   `GROQ_API_KEY`, `GROQ_MODEL`, one TMDB credential, and
   `CORS_ALLOWED_ORIGINS` in the Render dashboard. Configure exact Vercel
   production and preview origins only when needed.
3. Keep `TRUST_PROXY_HEADERS=true` for Render's reverse proxy. Gunicorn
   defaults to one worker and two threads, with a two-connection PostgreSQL
   pool. It warms the cached CPU ONNX model once before serving requests.
   Keep `WEB_CONCURRENCY=1`; each additional worker loads another model copy.
4. Confirm Render's `/ready` check succeeds. Verify the migration state of the
   target database and apply only missing SQL migrations; run
   ingestion/enrichment as controlled, one-time tasks.

Render Free is configured explicitly because it is a zero-cost prototype tier,
not a production-availability tier: it has 512 MiB RAM, 0.1 CPU, spins down
after inactivity, and uses an ephemeral filesystem. ONNX removes the large
PyTorch runtime and preserves the embedding space, but first-start model
download and limited CPU still affect cold starts and response latency.
Validate peak memory on the actual Render instance before relying on semantic
search. For production traffic, uptime, or predictable latency, the Free
service is a hard platform limitation rather than something application code
can eliminate.

### Vercel frontend

1. Import the repository into Vercel with the repository root as the project
   root. `vercel.json` builds the Vite site into `dist`.
2. Set `VITE_API_BASE_URL` for the deployment environment, then build. The
   frontend loads Supabase's public URL/key from the backend at runtime.
3. Add the deployed Vercel origin to Render's `CORS_ALLOWED_ORIGINS`.
4. The Vercel Content Security Policy permits `*.onrender.com` and
   `*.supabase.co`. If using a custom Render API hostname, update
   `connect-src` in `vercel.json` to that exact HTTPS origin before building.
5. In Supabase Auth settings, set the production Vercel site URL and allowed
   redirect URLs for account confirmation. Verify email delivery and password
   policies before enabling sign-ups.

No deployment or database migration has been performed as part of this code
work.

## Manual production verification checklist

- [ ] Verify migrations 001–008 on the intended Supabase project and apply
      only missing migrations. Migrations 007 and 008 are confirmed on the
      currently configured project; verify them again if using another project.
- [ ] Ingest the unchanged CSV and run a bounded TMDB metadata refresh.
- [ ] Check that catalog search, details, posters, filters, and similar results
      contain only records present in PostgreSQL.
- [ ] Use two separate Supabase users to verify preferences and watchlists are
      isolated; delete one user's preferences and verify the other is intact.
- [ ] Verify sign-up confirmation, sign-in, token refresh, and sign-out using
      production Supabase Auth settings.
- [ ] Configure Render and Vercel environment variables without placing
      server-only credentials in Vercel.
- [ ] Verify CORS rejects unlisted origins, HTTPS is enforced, health checks
      pass, and API/agent rate limits return `429`.
- [ ] Make an authorized live Groq request and TMDB request; check provider
      quotas and error handling. These integrations are mock-tested only here.
- [ ] Review logs and browser storage; confirm no API keys, passwords, database
      credentials, or service-role key are emitted or stored.
- [ ] Run the complete test/build/security checks after setting production
      configuration and before opening the deployment to users.

## Current verification boundary

Automated checks use mocks and local builds. Read-only database metadata checks
confirmed the effects of Supabase migrations 007 and 008 on the currently
configured project; Supabase Auth/PostgREST, Groq, and TMDB live integrations
and Vercel/Render deployments were not tested in this review. Production
credentials, project/domain settings, provider quotas, and remaining migration
state must be verified by the account owner before launch.
