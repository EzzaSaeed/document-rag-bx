import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybrid_retriever import create_bm25_index, hybrid_retrieve

def test_hybrid_returns_unique_chunks(monkeypatch):
    import hybrid_retriever
    monkeypatch.setattr(hybrid_retriever, "retrieve_chunks", lambda q,c,e,top_k: [{**x,"score":1.0} for x in c])
    chunks = [{"chunk_id":"a","source":"a.md","text":"search engine optimization"},{"chunk_id":"b","source":"b.md","text":"email newsletter"}]
    bm25 = create_bm25_index(chunks)
    got = hybrid_retrieve("search engine", chunks, np.zeros((2,2)), bm25, top_k=2)
    assert len(got) == 2
    assert len({x["chunk_id"] for x in got}) == 2
