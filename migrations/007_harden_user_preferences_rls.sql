BEGIN;

REVOKE ALL ON TABLE public.user_movie_preferences FROM anon, PUBLIC;
REVOKE ALL ON TABLE public.user_genre_preferences FROM anon, PUBLIC;
REVOKE ALL ON TABLE public.user_watchlist FROM anon, PUBLIC;

GRANT SELECT, INSERT, UPDATE, DELETE
    ON TABLE public.user_movie_preferences TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE
    ON TABLE public.user_genre_preferences TO authenticated;
GRANT SELECT, INSERT, DELETE
    ON TABLE public.user_watchlist TO authenticated;

DROP POLICY IF EXISTS user_movie_preferences_select_own
    ON public.user_movie_preferences;
CREATE POLICY user_movie_preferences_select_own
    ON public.user_movie_preferences FOR SELECT TO authenticated
    USING (auth.uid() = user_id);
DROP POLICY IF EXISTS user_movie_preferences_insert_own
    ON public.user_movie_preferences;
CREATE POLICY user_movie_preferences_insert_own
    ON public.user_movie_preferences FOR INSERT TO authenticated
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_movie_preferences_update_own
    ON public.user_movie_preferences;
CREATE POLICY user_movie_preferences_update_own
    ON public.user_movie_preferences FOR UPDATE TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_movie_preferences_delete_own
    ON public.user_movie_preferences;
CREATE POLICY user_movie_preferences_delete_own
    ON public.user_movie_preferences FOR DELETE TO authenticated
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS user_genre_preferences_select_own
    ON public.user_genre_preferences;
CREATE POLICY user_genre_preferences_select_own
    ON public.user_genre_preferences FOR SELECT TO authenticated
    USING (auth.uid() = user_id);
DROP POLICY IF EXISTS user_genre_preferences_insert_own
    ON public.user_genre_preferences;
CREATE POLICY user_genre_preferences_insert_own
    ON public.user_genre_preferences FOR INSERT TO authenticated
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_genre_preferences_update_own
    ON public.user_genre_preferences;
CREATE POLICY user_genre_preferences_update_own
    ON public.user_genre_preferences FOR UPDATE TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_genre_preferences_delete_own
    ON public.user_genre_preferences;
CREATE POLICY user_genre_preferences_delete_own
    ON public.user_genre_preferences FOR DELETE TO authenticated
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS user_watchlist_select_own
    ON public.user_watchlist;
CREATE POLICY user_watchlist_select_own
    ON public.user_watchlist FOR SELECT TO authenticated
    USING (auth.uid() = user_id);
DROP POLICY IF EXISTS user_watchlist_insert_own
    ON public.user_watchlist;
CREATE POLICY user_watchlist_insert_own
    ON public.user_watchlist FOR INSERT TO authenticated
    WITH CHECK (auth.uid() = user_id);
DROP POLICY IF EXISTS user_watchlist_delete_own
    ON public.user_watchlist;
CREATE POLICY user_watchlist_delete_own
    ON public.user_watchlist FOR DELETE TO authenticated
    USING (auth.uid() = user_id);

REVOKE ALL ON FUNCTION public.delete_my_preferences() FROM anon, PUBLIC;
GRANT EXECUTE ON FUNCTION public.delete_my_preferences() TO authenticated;

COMMIT;
