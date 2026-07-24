"""
Embed chunks with sentence-transformers and build a FAISS index.
Persists the index + chunk metadata to disk so it's built once, queried many times.
"""
import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import build_chunks, Chunk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
EMBED_MODEL = "all-MiniLM-L6-v2"  # small, fast, good enough for a demo-quality RAG
INDEX_PATH = os.path.join(ROOT, "index.faiss")
META_PATH = os.path.join(ROOT, "chunks.pkl")


def build_and_save_index(docs_folder: str = None):
    if docs_folder is None:
        docs_folder = os.path.join(ROOT, "corpus")
    chunks = build_chunks(docs_folder)
    if not chunks:
        raise ValueError(f"No chunks found in {docs_folder} — add .txt or .pdf files.")

    model = SentenceTransformer(EMBED_MODEL)
    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    # Inner product on normalized vectors == cosine similarity
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print(f"Indexed {len(chunks)} chunks from {docs_folder} -> {INDEX_PATH}")
    return index, chunks


def load_index() -> tuple[faiss.Index, list[Chunk]]:
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


if __name__ == "__main__":
    build_and_save_index()
