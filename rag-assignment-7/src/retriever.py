import numpy as np
from embedder import embed_query

def retrieve_chunks(query, chunks, embeddings, top_k=5):
    if not query or not query.strip():
        raise ValueError("Query cannot be empty")
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must match")
    if not chunks:
        return []
    scores = np.asarray(embeddings) @ embed_query(query)
    indices = np.argsort(scores)[::-1][:max(1, top_k)]
    return [
        {**chunks[int(i)], "score": float(scores[int(i)])}
        for i in indices
    ]
