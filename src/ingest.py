"""
Load documents (.txt and .pdf) from a folder and split them into overlapping chunks.
"""
import os
from dataclasses import dataclass
from pypdf import PdfReader


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    source: str


def load_documents(folder: str) -> dict[str, str]:
    """Returns {filename: full_text}"""
    docs = {}
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        if fname.lower().endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                docs[fname] = f.read()
        elif fname.lower().endswith(".pdf"):
            reader = PdfReader(path)
            docs[fname] = "\n".join(page.extract_text() or "" for page in reader.pages)
    return docs


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Word-based sliding window chunking. chunk_size and overlap are in words.
    Simple and dependency-free; swap for a token-based splitter if you need
    exact token budgets for your LLM's context window.
    """
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if len(chunk_words) < 20 and chunks:
            # merge tiny trailing chunk into the previous one instead of
            # keeping a near-empty, low-signal chunk
            chunks[-1] = chunks[-1] + " " + " ".join(chunk_words)
            break
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(folder: str, chunk_size: int = 300, overlap: int = 50) -> list[Chunk]:
    docs = load_documents(folder)
    all_chunks = []
    for doc_id, text in docs.items():
        for i, c in enumerate(chunk_text(text, chunk_size, overlap)):
            all_chunks.append(Chunk(doc_id=doc_id, chunk_id=i, text=c, source=doc_id))
    return all_chunks


if __name__ == "__main__":
    default_folder = os.path.join(os.path.dirname(__file__), "..", "corpus")
    chunks = build_chunks(default_folder)
    print(f"Loaded {len(chunks)} chunks from corpus/")
    for c in chunks[:2]:
        print(f"--- {c.source} #{c.chunk_id} ({len(c.text.split())} words) ---")
        print(c.text[:200], "...\n")
