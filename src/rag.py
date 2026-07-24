"""
Core RAG pipeline: embed the query, retrieve top-k chunks, generate a cited answer.
"""
import os
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

from index import load_index, EMBED_MODEL

# Which LLM provider to use for generation: "anthropic" or "groq"
PROVIDER = os.environ.get("RAG_PROVIDER", "groq")

# Set RAG_RERANK=0 to disable the reranking stage and go straight from FAISS to the LLM.
USE_RERANK = os.environ.get("RAG_RERANK", "1") != "0"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_POOL = 20  # how many chunks FAISS retrieves before reranking down to k

_embed_model = None
_reranker = None


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def retrieve(query: str, k: int = 4):
    """
    Two-stage retrieval:
    1. FAISS does a fast approximate pass over ALL chunks, pulling a wider
       candidate pool (CANDIDATE_POOL) using the bi-encoder (fast, less precise).
    2. A cross-encoder reranker scores each (query, chunk) pair jointly — slower,
       but far more accurate, since it actually reads the query and chunk together
       rather than comparing two independently-computed vectors.
    This two-stage design is standard in production RAG: cheap+wide, then
    expensive+narrow. Set RAG_RERANK=0 to skip stage 2 and compare quality yourself.
    """
    index, chunks = load_index()
    model = get_embed_model()

    pool_size = CANDIDATE_POOL if USE_RERANK else k
    q_vec = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_vec, pool_size)

    candidates = [
        {"chunk": chunks[i], "score": float(score)}
        for score, i in zip(scores[0], idxs[0])
        if i != -1
    ]

    if not USE_RERANK:
        return candidates[:k]

    reranker = get_reranker()
    pairs = [[query, c["chunk"].text] for c in candidates]
    rerank_scores = reranker.predict(pairs)
    for c, rs in zip(candidates, rerank_scores):
        c["score"] = float(rs)  # replace bi-encoder similarity with cross-encoder relevance
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:k]


SYSTEM_PROMPT = """You are a precise research assistant. Answer the user's question \
using ONLY the provided context passages. Every claim in your answer must be \
supported by the context. Cite sources inline using [source_name] after the \
relevant sentence. If the context does not contain enough information to answer, \
say so explicitly instead of guessing."""


def _build_user_msg(query: str, retrieved: list) -> str:
    context_block = "\n\n".join(
        f"[{r['chunk'].source} #{r['chunk'].chunk_id}]\n{r['chunk'].text}"
        for r in retrieved
    )
    return f"""Context passages:
{context_block}

Question: {query}

Answer the question using only the context above, citing sources like [filename]."""


def generate_answer(query: str, retrieved: list, client=None) -> str:
    user_msg = _build_user_msg(query, retrieved)

    if PROVIDER == "groq":
        from groq import Groq
        if client is None:
            client = Groq()  # reads GROQ_API_KEY from env
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",  # fast + strong; swap for another Groq-hosted model if you like
            max_tokens=600,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        return response.choices[0].message.content

    else:  # anthropic
        import anthropic
        if client is None:
            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        return response.content[0].text


def answer_question(query: str, k: int = 4) -> dict:
    retrieved = retrieve(query, k=k)
    answer = generate_answer(query, retrieved)
    return {
        "query": query,
        "answer": answer,
        "sources": [
            {"source": r["chunk"].source, "chunk_id": r["chunk"].chunk_id, "score": round(r["score"], 3)}
            for r in retrieved
        ],
    }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Who is Irene Adler and why does Holmes respect her?"
    result = answer_question(q)
    print("Q:", result["query"])
    print("\nA:", result["answer"])
    print("\nSources:", result["sources"])
