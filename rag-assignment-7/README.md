# MarketMind AI — Assignment 7, Project 2

A document-grounded question-answering system built with a custom retrieval pipeline. It answers from a local document set, shows the exact supporting chunk IDs, and refuses when the retrieved evidence is insufficient.

## What is included

- Custom overlapping text chunker (no RAG framework).
- Sentence Transformers embeddings (`all-MiniLM-L6-v2`).
- Vector retrieval, BM25 keyword retrieval and Reciprocal Rank Fusion.
- Streamlit interface.
- Markdown, TXT and text-PDF ingestion.
- Optional OCR path for image-only PDFs (requires Tesseract, `pytesseract` and `pdf2image` installed separately).
- Validated chunk citations; only IDs actually retrieved can be cited.
- Evidence threshold and explicit unsupported-question refusal.
- 20-question golden set and Recall@5 evaluation.
- Token-usage collection and configurable cost calculation.
- Unit tests.

## Architecture

```mermaid
flowchart TD
    A[Markdown / TXT / PDF] --> B[Document Loader]
    B --> C[Custom Chunker]
    C --> D[Sentence Transformer Embeddings]
    C --> E[BM25 Index]
    F[User Question] --> G[Query Embedding]
    G --> H[Vector Search]
    F --> I[BM25 Search]
    H --> J[Reciprocal Rank Fusion]
    I --> J
    J --> K[Top 5 Evidence Chunks]
    K --> L{Evidence sufficient?}
    L -- No --> M[Clear refusal]
    L -- Yes --> N[LLM grounded answer]
    N --> O[Validate chunk IDs]
    O --> P[Answer + exact citations]
```

## Setup (Windows / VS Code)

1. Install Python 3.11+ and `uv`.
2. Open this folder in VS Code.
3. In the terminal:

```powershell
uv sync
```

4. Copy `.env.example` to `.env` and add your API key and model:

```env
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=...
```

Never commit `.env`.

## Run

```powershell
uv run streamlit run app.py
```

The first run downloads the embedding model and indexes documents. This may take a few minutes.

## Evaluate Recall@5

```powershell
uv run python evaluate.py
```

The script rebuilds embeddings for the current document set and evaluates all 20 golden questions. It writes `results/evaluation_results.json`. Recall@5 is the fraction of relevant expected chunks present in the top five retrieved chunks, averaged across questions.

**Do not copy old evaluation numbers into the final report.** Use the values printed by your final run and include the generated results file.

## Tests

```powershell
uv run pytest -q
```

## Cost per answer

The app records prompt and completion token counts in `results/answer_usage.json`. After at least 10 answers, set the exact selected model's provider prices (USD per million tokens) in your `.env`:

```env
INPUT_PRICE_PER_1M=...
OUTPUT_PRICE_PER_1M=...
```

Then run:

```powershell
uv run python cost_analysis.py
```

Report the model, price source/date, number of measured answers and calculated average. A zero price is only a placeholder, not a real cost.

## PDF and scanned documents

A sample text-based PDF is included in `documents/`. `pypdf` extracts its page text and the chunk metadata retains page labels. For scanned/image-only PDFs, install Tesseract OCR on the computer and then:

```powershell
uv add pytesseract pdf2image
```

Install Poppler as required by `pdf2image`, ensure Tesseract is on PATH, then add the scanned PDF to `documents/`. The loader attempts OCR on pages where text extraction returns empty; otherwise it continues without crashing.

## Submission checklist

- [ ] Run the app and test two supported questions.
- [ ] Test an unrelated question and capture the refusal.
- [ ] Run `uv run python evaluate.py` and retain actual Recall@5.
- [ ] Collect 10 real answers and calculate cost.
- [ ] Run `uv run pytest -q`.
- [ ] Add final metrics and screenshots to this README.
- [ ] Push the repository without `.env`, API keys or private documents.
- [ ] Record a two-minute demo: two cited answers and one refusal.

## Results

Fill this section only after running the final evaluation and cost scripts.

| Measure | Final measured value |
|---|---|
| Documents | Pending local run |
| Chunks | Pending local run |
| Golden questions | 20 |
| Vector Recall@5 | Pending local run |
| Hybrid Recall@5 | Pending local run |
| Average cost / answer | Pending 10-answer sample |

## Limitations and decisions

- The golden set is the same 20-question digital-marketing set carried forward from the earlier project.
- The supplied PDF is text-based; OCR support is optional and requires local OCR dependencies.
- Retrieval scores are not calibrated probabilities. The evidence threshold is configurable and should be tested against both answerable and unanswerable questions.
- The language model can still make mistakes; citations and the refusal rule make its evidence traceable but do not guarantee factual correctness.
