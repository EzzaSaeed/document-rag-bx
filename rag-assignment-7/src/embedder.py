from functools import lru_cache
from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(MODEL_NAME)

def embed_chunks(chunks):
    if not chunks:
        raise ValueError("No chunks available to embed")
    return get_embedding_model().encode(
        [c["text"] for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

def embed_query(query):
    return get_embedding_model().encode(
        query, convert_to_numpy=True, normalize_embeddings=True
    )
