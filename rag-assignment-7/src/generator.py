import json
import os
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
REFUSAL = "I don't know based on the available documents."

def _client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your local .env file.")
    return OpenAI(api_key=key, base_url=os.getenv("OPENAI_BASE_URL") or None)

def generate_answer(question, retrieved_chunks, min_vector_score=0.22):
    """Return an answer plus validated citations and token usage."""
    if not retrieved_chunks:
        return {"answer": REFUSAL, "citations": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    # Hybrid scores are rank-fusion values; use the best vector score for a conservative gate.
    vector_results = retrieved_chunks
    best_score = max((float(c.get("vector_score", c.get("score", 0))) for c in vector_results), default=0)
    if best_score < min_vector_score:
        return {"answer": REFUSAL, "citations": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}

    model = os.getenv("LLM_MODEL")
    if not model:
        raise ValueError("LLM_MODEL is missing from .env")
    context = "\n\n".join(
        f"[{c['chunk_id']}] Source: {c['source']}\n{c['text']}"
        for c in retrieved_chunks
    )
    allowed_ids = [c["chunk_id"] for c in retrieved_chunks]
    prompt = f"""
Answer the question using only the supplied document excerpts.
If the excerpts do not support an answer, return exactly this refusal:
{REFUSAL}
Return valid JSON with keys "answer" (string) and "citations" (array of exact chunk IDs).
Only cite IDs from this list: {json.dumps(allowed_ids)}.
Cite every factual claim. Never invent a citation or use outside knowledge.

DOCUMENT EXCERPTS:
{context}

QUESTION:
{question}
"""
    response = _client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a careful document-grounded question answering system."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
        answer = str(parsed.get("answer", REFUSAL)).strip()
        citations = parsed.get("citations", [])
    except (json.JSONDecodeError, TypeError):
        answer, citations = raw.strip(), []
    allowed = set(allowed_ids)
    citations = [c for c in citations if isinstance(c, str) and c in allowed]
    if REFUSAL.lower() in answer.lower():
        return {"answer": REFUSAL, "citations": [], "usage": _usage(response)}
    # No citations means the response cannot be presented as a grounded answer.
    if not citations:
        return {"answer": REFUSAL, "citations": [], "usage": _usage(response)}
    return {"answer": answer, "citations": citations, "usage": _usage(response)}

def _usage(response):
    usage = getattr(response, "usage", None)
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
    }
