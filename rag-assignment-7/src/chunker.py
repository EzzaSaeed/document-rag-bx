import re

def chunk_documents(documents, chunk_size=800, overlap=150):
    """Split text into overlapping chunks while preserving source and page labels."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    chunks = []
    step = chunk_size - overlap
    for document in documents:
        text = document["text"]
        source = document["source"]
        # Preserve PDF page labels in chunk text and use deterministic IDs.
        starts = list(range(0, len(text), step))
        for number, start in enumerate(starts):
            body = text[start:start + chunk_size].strip()
            if not body:
                continue
            page_match = re.search(r"\[Page\s+(\d+)\]", body)
            page = int(page_match.group(1)) if page_match else None
            item = {
                "chunk_id": f"{source}_chunk_{number}",
                "source": source,
                "text": body,
            }
            if page is not None:
                item["page"] = page
            chunks.append(item)
            if start + chunk_size >= len(text):
                break
    return chunks
