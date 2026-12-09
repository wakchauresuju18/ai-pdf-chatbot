"""Minimal RAG pipeline: PDF -> chunks -> embeddings -> FAISS -> Claude answer."""
import os
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import anthropic

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

_embedder = None


def embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def load_pdf(file) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...]."""
    reader = PdfReader(file)
    return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]


def chunk_pages(pages, size=800, overlap=150):
    chunks = []
    for page_no, text in pages:
        text = " ".join(text.split())
        start = 0
        while start < len(text):
            piece = text[start:start + size]
            if piece.strip():
                chunks.append({"page": page_no, "text": piece})
            start += size - overlap
    return chunks


class VectorStore:
    def __init__(self, chunks):
        self.chunks = chunks
        vecs = embedder().encode([c["text"] for c in chunks], normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(np.asarray(vecs, dtype="float32"))

    def search(self, query, k=4):
        q = embedder().encode([query], normalize_embeddings=True)
        _, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [self.chunks[i] for i in ids[0] if i != -1]


def answer(store: VectorStore, question: str, history=None):
    hits = store.search(question)
    context = "\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
    system = (
        "You answer questions using ONLY the PDF context provided. "
        "Cite page numbers like (p. 3). If the answer is not in the context, say you don't know."
    )
    messages = (history or []) + [
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ]
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    resp = client.messages.create(
        model=LLM_MODEL, max_tokens=1000, system=system, messages=messages
    )
    return resp.content[0].text, hits
