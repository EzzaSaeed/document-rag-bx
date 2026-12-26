import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chunker import chunk_documents

def test_chunk_ids_and_overlap():
    docs = [{"source": "sample.md", "text": "abcdefghij" * 20}]
    chunks = chunk_documents(docs, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert chunks[0]["chunk_id"] == "sample.md_chunk_0"
    assert chunks[0]["text"][-10:] == chunks[1]["text"][:10]

def test_invalid_overlap():
    try:
        chunk_documents([], chunk_size=10, overlap=10)
    except ValueError:
        assert True
    else:
        assert False
