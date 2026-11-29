"""
RAG step 2: turn every label chunk into an embedding vector and save the index.

Run from the repo root (after rag_fetch.py):
    python src/rag_index.py
Creates:
    data/processed/label_index.npz   (normalised embedding matrix)
    data/processed/label_meta.jsonl  (the chunk each row belongs to)

Embeddings come from a LOCAL model by default (sentence-transformers all-MiniLM-L6-v2:
free, no daily limit, ~90 MB, runs on CPU). First run downloads it once.
    pip install sentence-transformers
Optional: EMBED_BACKEND=gemini in .env uses Gemini's embedding API instead
(free tier allows only 1,000 embeddings per day, which is less than our ~2,000 chunks).
The index is a plain NumPy matrix: with a few thousand chunks, a dot product is instant,
so a vector database would add complexity without benefit. Say this in interviews; it's a
deliberate design choice, and you can name when you WOULD switch (FAISS / pgvector at ~1M chunks).
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

P = "data/processed"
CHUNKS = f"{P}/label_chunks.jsonl"
INDEX = f"{P}/label_index.npz"
META = f"{P}/label_meta.jsonl"
BATCH = 50

_EMBED_MODEL = None


def embed_model():
    """Pick an embedding model your key can use (EMBED_MODEL in .env overrides)."""
    global _EMBED_MODEL
    if _EMBED_MODEL:
        return _EMBED_MODEL
    from reader import _client, _dotenv
    forced = os.environ.get("EMBED_MODEL") or _dotenv().get("EMBED_MODEL")
    if forced:
        _EMBED_MODEL = forced
        return forced
    names = [m.name.replace("models/", "") for m in _client().models.list() if "embed" in m.name]
    if not names:
        raise RuntimeError("No embedding model found for this key. Run: python src/reader.py --models")
    names.sort(key=lambda n: ("gemini" not in n, n))  # prefer gemini-embedding-*
    _EMBED_MODEL = names[0]
    print(f"[rag] using embedding model {_EMBED_MODEL}")
    return _EMBED_MODEL


LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_LOCAL = None


def backend():
    from reader import _dotenv
    return (os.environ.get("EMBED_BACKEND") or _dotenv().get("EMBED_BACKEND") or "local").lower()


def embed(texts, which=None):
    """Return an (n, d) float32 matrix of L2-normalised embeddings."""
    which = which or backend()
    if which == "local":
        return embed_local(texts)
    return embed_gemini(texts)


def embed_local(texts):
    global _LOCAL
    if _LOCAL is None:
        from sentence_transformers import SentenceTransformer
        print(f"[rag] loading local embedding model {LOCAL_MODEL} (first time downloads ~90 MB)")
        _LOCAL = SentenceTransformer(LOCAL_MODEL)
    return _LOCAL.encode(texts, batch_size=64, normalize_embeddings=True,
                         show_progress_bar=len(texts) > 100).astype(np.float32)


def embed_gemini(texts):
    from reader import _client
    out = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        for attempt in range(4):
            try:
                res = _client().models.embed_content(model=embed_model(), contents=batch)
                out.extend(e.values for e in res.embeddings)
                break
            except Exception as e:
                if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) and attempt < 3:
                    print("[rag] quota hit, waiting 30 s")
                    time.sleep(30)
                    continue
                raise
    m = np.array(out, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-9)


def main():
    with open(CHUNKS, encoding="utf-8") as f:
        meta = [json.loads(line) for line in f]
    # Put the drug and section in the embedded text so "warfarin bleeding" finds warfarin's warnings
    texts = [f"{m['drug']} - {m['section']}: {m['text']}" for m in meta]
    which = backend()
    print(f"Embedding {len(texts)} chunks with the {which} backend...")
    t = time.time()
    vecs = embed(texts, which)
    np.savez_compressed(INDEX, vecs=vecs, backend=np.array(which))  # queries must use the same model
    with open(META, "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"Saved index {vecs.shape} to {INDEX} in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
