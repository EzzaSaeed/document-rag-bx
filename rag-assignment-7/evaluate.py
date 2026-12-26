import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from loader import load_documents
from chunker import chunk_documents
from embedder import embed_chunks
from retriever import retrieve_chunks
from hybrid_retriever import create_bm25_index, hybrid_retrieve

def evaluate():
    docs = load_documents(ROOT / "documents")
    chunks = chunk_documents(docs)
    embeddings = embed_chunks(chunks)
    bm25 = create_bm25_index(chunks)
    dataset = json.loads((ROOT / "data/golden_dataset.json").read_text(encoding="utf-8"))
    available = {c["chunk_id"] for c in chunks}
    results = []
    for item in dataset["questions"]:
        expected = set(item["relevant_chunk_ids"])
        missing = expected - available
        if missing:
            raise ValueError(f"Golden question {item['id']} references missing chunks: {sorted(missing)}")
        vector = retrieve_chunks(item["question"], chunks, embeddings, top_k=5)
        hybrid = hybrid_retrieve(item["question"], chunks, embeddings, bm25, top_k=5)
        row = {"id": item["id"], "question": item["question"],
               "relevant_chunk_ids": sorted(expected),
               "vector_retrieved": [c["chunk_id"] for c in vector],
               "hybrid_retrieved": [c["chunk_id"] for c in hybrid],
               "vector_recall_at_5": len(expected & {c["chunk_id"] for c in vector}) / len(expected),
               "hybrid_recall_at_5": len(expected & {c["chunk_id"] for c in hybrid}) / len(expected)}
        results.append(row)
        print(f"Q{item['id']:02d} | vector={row['vector_recall_at_5']:.2f} | hybrid={row['hybrid_recall_at_5']:.2f}")
    summary = {
        "documents": len(docs), "chunks": len(chunks), "questions": len(results),
        "vector_average_recall_at_5": float(np.mean([r["vector_recall_at_5"] for r in results])),
        "hybrid_average_recall_at_5": float(np.mean([r["hybrid_recall_at_5"] for r in results])),
        "results": results,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nVector Recall@5:", f"{summary['vector_average_recall_at_5']:.2%}")
    print("Hybrid Recall@5:", f"{summary['hybrid_average_recall_at_5']:.2%}")
    print("Saved results/evaluation_results.json")
    return summary

if __name__ == "__main__":
    evaluate()
