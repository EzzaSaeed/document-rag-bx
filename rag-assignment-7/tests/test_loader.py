import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loader import load_documents

def test_load_markdown_and_pdf():
    root = Path(__file__).resolve().parents[1]
    docs = load_documents(root / "documents", use_ocr=False)
    assert any(d["source"].endswith(".md") for d in docs)
    assert any(d["source"].endswith(".pdf") for d in docs)
    pdf = next(d for d in docs if d["source"].endswith(".pdf"))
    assert "campaign" in pdf["text"].lower()
