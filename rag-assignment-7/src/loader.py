from pathlib import Path
from typing import Iterable

SUPPORTED_TEXT = {".md", ".txt"}
SUPPORTED_PDF = {".pdf"}

def _read_pdf(path: Path, use_ocr: bool = True) -> str:
    """Extract text from a PDF. For image-only pages, try optional Tesseract OCR."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Install pypdf to read PDF documents: uv add pypdf") from exc

    reader = PdfReader(str(path))
    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text and use_ocr:
            try:
                import pytesseract
                from pdf2image import convert_from_path
                images = convert_from_path(str(path), first_page=page_no, last_page=page_no)
                if images:
                    text = pytesseract.image_to_string(images[0]).strip()
            except (ImportError, OSError, RuntimeError):
                # Keep text-PDF support available even when optional OCR tools are absent.
                pass
        if text:
            pages.append(f"[Page {page_no}]\n{text}")
    return "\n\n".join(pages)

def load_documents(folder_path="documents", use_ocr=True):
    """Load Markdown, TXT and PDF files with source metadata."""
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Documents folder not found: {folder.resolve()}")
    documents = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in SUPPORTED_TEXT:
            content = path.read_text(encoding="utf-8", errors="replace").strip()
        elif suffix in SUPPORTED_PDF:
            content = _read_pdf(path, use_ocr=use_ocr).strip()
        else:
            continue
        if content:
            documents.append({"source": path.name, "text": content, "path": str(path)})
    if not documents:
        raise ValueError(f"No readable .md, .txt or .pdf documents found in {folder.resolve()}")
    return documents
