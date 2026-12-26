import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retriever import retrieve_chunks

def test_retrieval_order_and_validation(monkeypatch):
    import retriever
    monkeypatch.setattr(retriever, "embed_query", lambda q: np.array([1.0, 0.0]))
    chunks = [{"chunk_id":"a","source":"a.md","text":"A"},{"chunk_id":"b","source":"b.md","text":"B"}]
    results = retrieve_chunks("query", chunks, np.array([[1.0,0.0],[0.0,1.0]]), 1)
    assert results[0]["chunk_id"] == "a"
    assert results[0]["score"] == 1.0
