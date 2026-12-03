CREATE TABLE IF NOT EXISTS user_movie_preferences (
    user_id UUID NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,
    tmdb_id BIGINT NOT NULL REFERENCES movies (tmdb_id) ON DELETE CASCADE,
    preference SMALLINT NOT NULL CHECK (preference IN (-1, 1)),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, tmdb_id)
);

CREATE INDEX IF NOT EXISTS user_movie_preferences_tmdb_idx
    ON user_movie_preferences (tmdb_id);

ALTER TABLE user_movie_preferences ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS user_movie_preferences_select_own
    ON user_movie_preferences;
CREATE POLICY user_movie_preferences_select_own
    ON user_movie_preferences FOR SELECT
    USING (auth.uid() = user_id);
DROP POLICY IF EXISTS user_movie_preferences_insert_own
    ON user_movie_preferences;
CREATE POLICY user_movie_preferences_insert_own
    ON user_movie_preferences FOR INSERT
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_movie_preferences_update_own
    ON user_movie_preferences;
CREATE POLICY user_movie_preferences_update_own
    ON user_movie_preferences FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_movie_preferences_delete_own
    ON user_movie_preferences;
CREATE POLICY user_movie_preferences_delete_own
    ON user_movie_preferences FOR DELETE
    USING (auth.uid() = user_id);

GRANT SELECT, INSERT, UPDATE, DELETE
    ON user_movie_preferences TO authenticated;

CREATE TABLE IF NOT EXISTS user_genre_preferences (
    user_id UUID NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,
    genre TEXT NOT NULL CHECK (length(trim(genre)) > 0),
    preference SMALLINT NOT NULL CHECK (preference IN (-1, 1)),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, genre)
);

ALTER TABLE user_genre_preferences ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS user_genre_preferences_select_own
    ON user_genre_preferences;
CREATE POLICY user_genre_preferences_select_own
    ON user_genre_preferences FOR SELECT
    USING (auth.uid() = user_id);
DROP POLICY IF EXISTS user_genre_preferences_insert_own
    ON user_genre_preferences;
CREATE POLICY user_genre_preferences_insert_own
    ON user_genre_preferences FOR INSERT
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_genre_preferences_update_own
    ON user_genre_preferences;
CREATE POLICY user_genre_preferences_update_own
    ON user_genre_preferences FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_genre_preferences_delete_own
    ON user_genre_preferences;
CREATE POLICY user_genre_preferences_delete_own
    ON user_genre_preferences FOR DELETE
    USING (auth.uid() = user_id);

CREATE TABLE IF NOT EXISTS user_watchlist (
    user_id UUID NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,
    tmdb_id BIGINT NOT NULL REFERENCES movies (tmdb_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, tmdb_id)
);

CREATE INDEX IF NOT EXISTS user_watchlist_created_at_idx
    ON user_watchlist (user_id, created_at DESC);

ALTER TABLE user_watchlist ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS user_watchlist_select_own ON user_watchlist;
CREATE POLICY user_watchlist_select_own
    ON user_watchlist FOR SELECT
    USING (auth.uid() = user_id);
DROP POLICY IF EXISTS user_watchlist_insert_own ON user_watchlist;
CREATE POLICY user_watchlist_insert_own
    ON user_watchlist FOR INSERT
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_watchlist_delete_own ON user_watchlist;
CREATE POLICY user_watchlist_delete_own
    ON user_watchlist FOR DELETE
    USING (auth.uid() = user_id);

GRANT SELECT, INSERT, DELETE ON user_watchlist TO authenticated;

CREATE OR REPLACE FUNCTION public.delete_my_preferences()
RETURNS void
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, pg_temp
AS $$
BEGIN
    DELETE FROM public.user_movie_preferences
    WHERE user_id = auth.uid();
    DELETE FROM public.user_genre_preferences
    WHERE user_id = auth.uid();
END;
$$;

GRANT EXECUTE ON FUNCTION public.delete_my_preferences() TO authenticated;
