from config import Config
from recommendation_service import RecommendationService


_service = None


def _get_service():
    global _service
    if _service is None:
        _service = RecommendationService.from_csv(Config.MOVIES_CSV)
    return _service


def recommend_movies(movie_title):
    """Return content-similar movies, preserving the original function contract."""
    service = _get_service()
    if not service.contains_title(movie_title):
        return ["Movie not found. Please try again."]
    return service.recommend_similar_by_title(movie_title)
