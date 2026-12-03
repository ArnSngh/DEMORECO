# Phase 3: Groq movie agent

## Configuration

Install the pinned dependencies from `requirements.txt`, then configure these
server-side environment variables locally or in the Render service settings:

- `DATABASE_URL`: existing Supabase PostgreSQL connection string.
- `GROQ_API_KEY`: Groq API key. Keep it out of source control and frontend code.
- `GROQ_MODEL`: Groq model identifier enabled for tool calling.
- `GROQ_TIMEOUT_SECONDS`: optional request timeout in seconds (default `20`,
  allowed range `1`–`120`).
- `AGENT_MAX_TOOL_ITERATIONS`: optional maximum tool-call rounds per request
  (default `4`, allowed range `1`–`8`).

The agent is unavailable unless the database, Groq key, and model are
configured. Configuration errors are logged without logging secret values.
No live Groq request is needed to run the test suite.

## Tool-calling flow

`POST /api/agent/chat` accepts `{"message": "..."}`. The backend sends the
message and three function schemas to Groq with automatic tool selection. It
validates each tool call, executes the matching existing retrieval service or
parameterized repository lookup, then sends the actual result back to Groq
using the corresponding tool-call ID. Tool-call rounds are bounded.

- `search_movies(query, method, limit)` supports `tfidf`, `semantic`, and
  `hybrid`.
- `get_movie_details(movie_id)` reads a movie by TMDB ID.
- `recommend_similar_movies(movie_id, limit)` uses hybrid retrieval when
  available, otherwise semantic retrieval, and excludes the source movie.

TF-IDF and hybrid candidates are hydrated from `movies`; all returned movie
facts therefore come from database rows, not generated model text. The model
chooses tools, while the API response's `assistant_response` is composed from
the verified database results. The existing `/`, `/search`,
`/search/semantic`, and `/search/hybrid` routes are unchanged.

Successful responses contain `assistant_response`, canonical `movies`,
`tool_calls`, and `retrieval_method`. Tool-call records include the validated
arguments, status, and result count. Empty searches explicitly report that no
relevant database movies were found. Invalid requests use `400`; unavailable
configuration/database/model conditions and Groq failures return sanitized
error envelopes.

## Verification

Run the mocked agent and existing tests with:

```powershell
python -m pytest -q
```

The tests do not require a live Groq API key or Supabase connection.
