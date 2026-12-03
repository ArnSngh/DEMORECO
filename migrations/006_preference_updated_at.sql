CREATE OR REPLACE FUNCTION public.set_user_preference_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
SET search_path = public, pg_temp
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS user_movie_preferences_updated_at
    ON public.user_movie_preferences;
CREATE TRIGGER user_movie_preferences_updated_at
    BEFORE UPDATE ON public.user_movie_preferences
    FOR EACH ROW
    EXECUTE FUNCTION public.set_user_preference_updated_at();

DROP TRIGGER IF EXISTS user_genre_preferences_updated_at
    ON public.user_genre_preferences;
CREATE TRIGGER user_genre_preferences_updated_at
    BEFORE UPDATE ON public.user_genre_preferences
    FOR EACH ROW
    EXECUTE FUNCTION public.set_user_preference_updated_at();
