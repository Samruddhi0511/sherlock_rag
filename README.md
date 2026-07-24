# RAG Q&A over the Sherlock Holmes canon

A complete RAG pipeline over the full public-domain Sherlock Holmes corpus —
4 novels + 47 short stories (~600,000 words, sourced from Project Gutenberg) —
with local embeddings, FAISS retrieval, cross-encoder reranking, cited answers,
and a retrieval quality eval harness.

## Why this project is more than a tutorial clone
Most quick RAG demos use 2-3 tiny text files, where anything retrieves fine and
nothing differentiates a good pipeline from a bad one. This one uses a real corpus
(2,400+ chunks across 51 documents) at a scale where retrieval quality actually
matters, and adds the pieces most demos skip:
1. **Two-stage retrieval** — FAISS pulls a wide candidate pool (top-20) with a fast
   bi-encoder, then a cross-encoder reranker rescoring the pair (query, chunk)
   jointly narrows it to the best top-k. This is the standard production pattern:
   cheap+wide, then expensive+narrow.
2. **Cited answers** — the generator is prompted to cite `[source_file]` per claim,
   and refuses to answer when context is insufficient (reduces hallucination).
3. **A retrieval eval (`src/eval.py`)** — Recall@k and MRR on 12 hand-labeled
   questions spanning the whole canon (novels + stories from every collection),
   because retrieval quality and generation quality are separate failure modes and
   need to be measured separately.

## Architecture
```
corpus/*.txt  (51 files: 4 novels + 47 stories)
        │
        ▼
  ingest.py  (load + chunk, 300 words/chunk, 50-word overlap → 2,407 chunks)
        │
        ▼
  index.py   (embed with all-MiniLM-L6-v2, store in FAISS IndexFlatIP)
        │
        ▼
  rag.py     (embed query → FAISS top-20 → cross-encoder rerank to top-k
              → LLM generates cited answer, via Groq or Anthropic)
        │
        ▼
  app.py     (Streamlit chat UI)   |   eval.py (Recall@k, MRR)
```

## Setup (5 min)
```bash
pip install -r requirements.txt

# Choose a generation backend (default: groq)
export RAG_PROVIDER=groq          # or: anthropic
export GROQ_API_KEY=your-key-here      # if using groq
# export ANTHROPIC_API_KEY=your-key-here  # if using anthropic instead
```

## Run it (in order)
```bash
cd src
python index.py          # builds index.faiss + chunks.pkl from corpus/ (~2,400 chunks; takes a minute or two on CPU)
python rag.py "Who is Irene Adler?"    # CLI sanity check
python eval.py            # retrieval quality report (Recall@k, MRR)
streamlit run app.py      # chat UI
```

First run also downloads the reranker model (`cross-encoder/ms-marco-MiniLM-L-6-v2`,
~90MB) the first time `rag.py` is used, same as the embedding model.

## Toggling the reranker
Set `RAG_RERANK=0` before running `rag.py` or `app.py` to skip the cross-encoder
stage and go straight from FAISS to the LLM. Run `eval.py` both ways and compare
Recall@k/MRR — that comparison is a great interview talking point ("reranking
improved Recall@4 from X% to Y%").

## Use your own documents
Drop `.txt` or `.pdf` files into `corpus/` (or point `index.py` at another folder)
and re-run `python index.py`. If you swap in your own docs, also update `EVAL_SET`
in `eval.py` with a handful of (question, expected_source) pairs relevant to your
new content — that's what makes the eval meaningful rather than decorative.

## Design choices worth knowing for an interview
- **Chunking**: word-based sliding window (300 words, 50-word overlap). Simple,
  dependency-free. For production you'd chunk by tokens to respect the LLM's exact
  context budget, and likely chunk semantically (by section/heading) instead of
  fixed-size windows.
- **Embeddings**: `all-MiniLM-L6-v2` — 384-dim, runs on CPU in milliseconds, no API
  cost. Swap for `text-embedding-3-small` or Voyage embeddings if you want higher
  retrieval quality at the cost of an API call per chunk/query.
- **Vector store**: FAISS `IndexFlatIP` (exact search via cosine similarity on
  normalized vectors). Exact search is fine up to ~100k vectors; beyond that you'd
  move to an approximate index (HNSW, IVF) and accept a small recall tradeoff for
  speed.
- **Reranking**: at 2,400+ chunks, the bi-encoder alone starts pulling in
  semantically-similar-but-wrong chunks (e.g. two different stories that both
  mention "a letter arrived"). The cross-encoder reranker reads the query and each
  candidate chunk together instead of comparing two independently-computed vectors,
  which is slower per-pair but much more precise — hence retrieve wide (20), rerank
  narrow (4).
- **Citations as a hallucination guard**: the system prompt forces the model to cite
  per claim and to say "not enough information" rather than guess — this is a cheap,
  effective way to make failure visible instead of silent.

## Extending it further (if you have more time before the interview)
- Log every query + retrieved chunks + answer for a lightweight "failure analysis"
  notebook — great interview talking point.
- Add conversation memory (multi-turn RAG) by including recent turns in the query
  used for retrieval.
- Move from `IndexFlatIP` to an approximate index (HNSW) and measure the
  speed/recall tradeoff — meaningful once a corpus grows past ~100k chunks.
