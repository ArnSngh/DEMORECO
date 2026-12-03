ALTER TABLE movies
    ADD COLUMN IF NOT EXISTS tmdb_title TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS tmdb_overview TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS tmdb_genres TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS genre_ids BIGINT[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS poster_path TEXT,
    ADD COLUMN IF NOT EXISTS backdrop_path TEXT,
    ADD COLUMN IF NOT EXISTS release_date DATE,
    ADD COLUMN IF NOT EXISTS vote_average NUMERIC(4, 1),
    ADD COLUMN IF NOT EXISTS vote_count BIGINT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS popularity DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS tmdb_metadata_updated_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS movies_release_date_idx
    ON movies (release_date DESC);

CREATE INDEX IF NOT EXISTS movies_vote_average_idx
    ON movies (vote_average DESC, vote_count DESC);

CREATE INDEX IF NOT EXISTS movies_genre_ids_gin_idx
    ON movies USING gin (genre_ids);
