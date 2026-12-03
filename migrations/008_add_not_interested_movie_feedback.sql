BEGIN;

ALTER TABLE public.user_movie_preferences
    DROP CONSTRAINT IF EXISTS user_movie_preferences_preference_check;

ALTER TABLE public.user_movie_preferences
    ADD CONSTRAINT user_movie_preferences_preference_check
    CHECK (preference IN (-2, -1, 1));

COMMIT;
