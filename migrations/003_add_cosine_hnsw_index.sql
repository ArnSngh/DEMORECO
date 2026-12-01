CREATE INDEX IF NOT EXISTS movie_embeddings_cosine_hnsw_idx
    ON movie_embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
