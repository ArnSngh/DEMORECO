from pathlib import Path
from numbers import Integral

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RecommendationService:
    CONTENT_COLUMNS = ("genres", "keywords", "tagline", "overview")

    def __init__(self, movies: pd.DataFrame):
        if "title" not in movies.columns:
            raise ValueError("Movie data must contain a 'title' column.")

        self.movies = movies.copy()
        self.movies["title"] = self.movies["title"].fillna("").astype(str)

        self._title_vectorizer = None
        self._title_matrix = None
        valid_title_indices = [
            index
            for index, title in enumerate(self.movies["title"])
            if title.strip()
        ]
        if valid_title_indices:
            self._title_vectorizer = TfidfVectorizer(stop_words="english")
            self._title_matrix = self._title_vectorizer.fit_transform(
                self.movies["title"].iloc[valid_title_indices]
            )
            self._title_indices = valid_title_indices
        else:
            self._title_indices = []

        content = pd.DataFrame(index=self.movies.index)
        for column in self.CONTENT_COLUMNS:
            if column in self.movies.columns:
                content[column] = self.movies[column].fillna("").astype(str)
            else:
                content[column] = ""
        combined_features = content.agg(" ".join, axis=1)

        self._content_vectorizer = None
        self._content_matrix = None
        if combined_features.str.strip().any():
            try:
                self._content_vectorizer = CountVectorizer(stop_words="english")
                self._content_matrix = self._content_vectorizer.fit_transform(
                    combined_features
                )
            except ValueError as error:
                if "empty vocabulary" not in str(error):
                    raise

    @classmethod
    def from_csv(cls, csv_path: str | Path) -> "RecommendationService":
        movies = pd.read_csv(csv_path)
        return cls(movies)

    def recommend_by_query(self, query: str, limit: int = 10) -> list[str]:
        return [
            movie["title"] for movie in self.search_by_query(query, limit=limit)
        ]

    def search_by_query(self, query: str, limit: int = 10) -> list[dict]:
        normalized_query = query.strip()
        if not normalized_query or limit <= 0 or self._title_matrix is None:
            return []

        query_vector = self._title_vectorizer.transform([normalized_query])
        scores = cosine_similarity(query_vector, self._title_matrix).ravel()
        ranked_positions = [
            position
            for position in scores.argsort()[-limit:][::-1]
            if scores[position] > 0
        ]
        movie_indices = [self._title_indices[position] for position in ranked_positions]
        return [
            self._movie_record(index, float(scores[position]))
            for position, index in zip(ranked_positions, movie_indices)
        ]

    def _movie_record(self, index: int, score: float) -> dict:
        row = self.movies.iloc[index]
        movie_id = row.get("id")
        if pd.isna(movie_id):
            movie_id = None
        elif isinstance(movie_id, Integral):
            movie_id = int(movie_id)
        elif isinstance(movie_id, float) and movie_id.is_integer():
            movie_id = int(movie_id)
        return {
            "tmdb_id": movie_id,
            "title": row["title"],
            "genres": self._metadata_text(row.get("genres", "")),
            "overview": self._metadata_text(row.get("overview", "")),
            "score": score,
        }

    @staticmethod
    def _metadata_text(value) -> str:
        if value is None or pd.isna(value):
            return ""
        return str(value)

    def contains_title(self, movie_title: str) -> bool:
        return bool(self._matching_title_indices(movie_title))

    def recommend_similar_by_title(
        self, movie_title: str, limit: int = 10
    ) -> list[str]:
        if not isinstance(movie_title, str) or not movie_title.strip() or limit <= 0:
            return []
        if self._content_matrix is None:
            return []

        matching_indices = self._matching_title_indices(movie_title)
        if not matching_indices:
            return []

        movie_index = matching_indices[0]
        scores = cosine_similarity(
            self._content_matrix[movie_index], self._content_matrix
        ).ravel()
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )
        recommended_indices = [
            index for index in ranked_indices if index != movie_index
        ][:limit]
        return self.movies["title"].iloc[recommended_indices].tolist()

    def _matching_title_indices(self, movie_title: str) -> list[int]:
        if not isinstance(movie_title, str) or not movie_title.strip():
            return []
        normalized_title = movie_title.strip().casefold()
        return [
            index
            for index, title in enumerate(self.movies["title"])
            if title.casefold() == normalized_title
        ]
