"""Local RAG: chunk -> embed (Ollama) -> Chroma (storage). Retrieval runs in memory over all chunk embeddings,
so dense (cosine), BM25 and hybrid (reciprocal rank fusion) are scored on exactly the same chunks."""
import math
import re
from collections import Counter

import chromadb
import numpy as np
import ollama
from pypdf import PdfReader

import config

COLLECTION = "docs"
_client = ollama.Client(host=config.OLLAMA_HOST)
_db = None
_idx = None


def _collection(reset=False):
    global _db
    if _db is None:
        _db = chromadb.PersistentClient(path=str(config.DB_DIR))
    if reset:
        try:
            _db.delete_collection(COLLECTION)
        except Exception:
            pass
    return _db.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def chunk_text(text, size=None, overlap=None):
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(text.split())
    chunks = []
    for i in range(0, len(text), size - overlap):
        piece = text[i:i + size]
        if piece.strip():
            chunks.append(piece)
        if i + size >= len(text):
            break
    return chunks


def embed(texts):
    return _client.embed(model=config.EMBED_MODEL, input=texts).embeddings


def _pages(path):
    if path.suffix.lower() == ".pdf":
        for n, page in enumerate(PdfReader(str(path)).pages, 1):
            yield n, page.extract_text() or ""
    else:
        yield 1, path.read_text(errors="ignore")


def ingest():
    """Rebuild the index from DOCS_DIR. Returns {"files", "chunks", "empty_pages"}."""
    global _idx
    config.DOCS_DIR.mkdir(exist_ok=True)
    col = _collection(reset=True)
    _idx = None
    ids, docs, metas = [], [], []
    files = empty = 0
    for path in sorted(config.DOCS_DIR.rglob("*")):
        if path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        files += 1
        rel = path.relative_to(config.DOCS_DIR).as_posix()
        for page, text in _pages(path):
            chunks = chunk_text(text)
            if not chunks:
                empty += 1  # scanned PDF page: no text layer (needs OCR)
            for i, ch in enumerate(chunks):
                ids.append(f"{rel}|{page}|{i}")
                docs.append(ch)
                metas.append({"source": rel, "page": page})
    for i in range(0, len(docs), config.EMBED_BATCH):
        j = i + config.EMBED_BATCH
        col.add(ids=ids[i:j], documents=docs[i:j], metadatas=metas[i:j], embeddings=embed(docs[i:j]))
    return {"files": files, "chunks": len(docs), "empty_pages": empty}


def count():
    return _collection().count()


# ---------- retrieval ----------

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75). Fine for a few thousand chunks."""

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in docs_tokens]
        self.len = np.array([len(t) for t in docs_tokens], dtype=float)
        self.avg = float(self.len.mean()) if len(self.len) else 1.0
        df = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(docs_tokens)
        self.idf = {t: math.log((n - d + 0.5) / (d + 0.5) + 1.0) for t, d in df.items()}

    def scores(self, q_tokens):
        out = np.zeros(len(self.tf))
        for t in set(q_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


class _Index:
    def __init__(self, docs, metas, emb):
        self.docs, self.metas = docs, metas
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self.emb = emb / np.where(norms == 0, 1.0, norms)
        self.bm25 = BM25([tokenize(d) for d in docs])


def _index():
    global _idx
    if _idx is None:
        got = _collection().get(include=["documents", "metadatas", "embeddings"])
        docs = got["documents"] or []
        emb = np.asarray(got["embeddings"], dtype=float) if len(docs) else np.zeros((0, 1))
        _idx = _Index(docs, got["metadatas"] or [], emb)
    return _idx


def scores(q):
    """(cosine distance, BM25 score) of the question against EVERY chunk."""
    idx = _index()
    qv = np.asarray(embed([q])[0], dtype=float)
    qv = qv / (np.linalg.norm(qv) or 1.0)
    return 1.0 - idx.emb @ qv, idx.bm25.scores(tokenize(q))


def ranking(dist, bm, mode):
    """Chunk indices, best first. hybrid = reciprocal rank fusion of the dense and BM25 rankings."""
    if mode == "dense":
        return np.argsort(dist, kind="stable")
    if mode == "bm25":
        return np.argsort(-bm, kind="stable")
    if mode == "hybrid":
        rd = np.empty(len(dist), dtype=int)
        rd[np.argsort(dist, kind="stable")] = np.arange(1, len(dist) + 1)
        rb = np.empty(len(bm), dtype=int)
        rb[np.argsort(-bm, kind="stable")] = np.arange(1, len(bm) + 1)
        fused = 1.0 / (config.RRF_K + rd) + np.where(bm > 0, 1.0 / (config.RRF_K + rb), 0.0)
        return np.argsort(-fused, kind="stable")
    raise ValueError(f"unknown retrieval mode: {mode}")


def query(q, k=None, mode=None):
    k = k or config.TOP_K
    idx = _index()
    if not idx.docs:
        return []
    dist, bm = scores(q)
    order = ranking(dist, bm, mode or config.RETRIEVAL_MODE)[:k]
    return [{"text": idx.docs[i], "source": idx.metas[i]["source"], "page": idx.metas[i]["page"],
             "distance": float(dist[i]), "bm25": float(bm[i])} for i in order]
