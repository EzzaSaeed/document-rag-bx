import re
from rank_bm25 import BM25Okapi
from retriever import retrieve_chunks

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

def create_bm25_index(chunks):
    return BM25Okapi([tokenize(c["text"]) for c in chunks])

def hybrid_retrieve(query, chunks, embeddings, bm25, top_k=5, rrf_k=60):
    if not query or not query.strip():
        raise ValueError("Query cannot be empty")
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must match")
    vector_all = retrieve_chunks(query, chunks, embeddings, top_k=len(chunks))
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_order = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)
    scores = {}
    for rank, item in enumerate(vector_all, 1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_order, 1):
        cid = chunks[idx]["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1 / (rrf_k + rank)
    lookup = {c["chunk_id"]: c for c in chunks}
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))[:max(1, top_k)]
    return [{**lookup[cid], "score": float(scores[cid])} for cid in ordered]
