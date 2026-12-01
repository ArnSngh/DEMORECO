CREATE TABLE IF NOT EXISTS movies (
    tmdb_id BIGINT PRIMARY KEY CHECK (tmdb_id > 0),
    title TEXT NOT NULL DEFAULT '',
    genres TEXT NOT NULL DEFAULT '',
    overview TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS movie_embeddings (
    tmdb_id BIGINT NOT NULL REFERENCES movies (tmdb_id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tmdb_id, model_id)
);
