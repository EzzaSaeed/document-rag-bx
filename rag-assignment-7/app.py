import sys
from pathlib import Path
import streamlit as st
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from loader import load_documents
from chunker import chunk_documents
from embedder import embed_chunks
from retriever import retrieve_chunks
from hybrid_retriever import create_bm25_index, hybrid_retrieve
from generator import generate_answer, REFUSAL

st.set_page_config(page_title="MarketMind AI | Document RAG", page_icon="📚", layout="wide")

@st.cache_resource(show_spinner="Reading documents and building the search index...")
def build_index():
    docs = load_documents(ROOT / "documents")
    chunks = chunk_documents(docs)
    vectors = embed_chunks(chunks)
    return docs, chunks, vectors, create_bm25_index(chunks)

st.title("MarketMind AI")
st.caption("Document-grounded answers with exact chunk citations")
with st.sidebar:
    st.header("About this project")
    st.write("A custom RAG pipeline using vector search, BM25 keyword search and Reciprocal Rank Fusion.")
    st.markdown("**Knowledge base formats:** Markdown, TXT and PDF")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

try:
    docs, chunks, vectors, bm25 = build_index()
except Exception as exc:
    st.error(f"Could not build the document index: {exc}")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Documents", len(docs))
m2.metric("Indexed chunks", len(chunks))
m3.metric("Retrieval", "Hybrid top 5")

with st.expander("Browse documents"):
    for d in docs:
        st.write(f"📄 {d['source']}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("Exact supporting chunks"):
                for c in msg["citations"]:
                    st.markdown(f"**{c['chunk_id']}** — `{c['source']}`")
                    if c.get("page"):
                        st.caption(f"PDF page {c['page']}")
                    st.write(c["text"])

question = st.chat_input("Ask a question about the documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and checking evidence..."):
            try:
                vector = retrieve_chunks(question, chunks, vectors, top_k=5)
                hybrid = hybrid_retrieve(question, chunks, vectors, bm25, top_k=5)
                # Carry vector similarity into the hybrid results for the evidence threshold.
                vector_scores = {c["chunk_id"]: c["score"] for c in vector}
                for item in hybrid:
                    item["vector_score"] = vector_scores.get(item["chunk_id"], 0.0)
                result = generate_answer(question, hybrid)
                st.markdown(result["answer"])
                cited = [c for c in hybrid if c["chunk_id"] in result["citations"]]
                if cited:
                    with st.expander("Exact supporting chunks"):
                        for c in cited:
                            st.markdown(f"**{c['chunk_id']}** — `{c['source']}`")
                            if c.get("page"):
                                st.caption(f"PDF page {c['page']}")
                            st.write(c["text"])
                if result["usage"]["prompt_tokens"] or result["usage"]["completion_tokens"]:
                    st.caption(f"Token usage: {result['usage']['prompt_tokens']} input · {result['usage']['completion_tokens']} output")
                    usage_path = ROOT / "results/answer_usage.json"
                    usage_path.parent.mkdir(exist_ok=True)
                    import json
                    rows = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else []
                    rows.append(result["usage"])
                    usage_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                st.session_state.messages.append({"role": "assistant", "content": result["answer"], "citations": cited})
            except Exception as exc:
                st.error(f"Unable to answer this question: {exc}")

st.divider()
st.caption("Answers are limited to retrieved document evidence. Unsupported questions receive a clear refusal.")
