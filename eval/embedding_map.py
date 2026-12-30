"""2-D t-SNE map of the document chunks with the eval questions on top (needs Ollama for question embeddings).

  python eval/embedding_map.py      -> eval/results/embedding_map.png

PDF questions that the documents can answer should land inside the clusters; web questions should land away from them.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import rag  # noqa: E402


def make_map(chunk_emb, chunk_src, q_emb, q_ids, q_types, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    X = np.vstack([chunk_emb, q_emb])
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    perplexity = float(min(30, max(2, (len(X) - 1) // 3)))
    Y = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=0, metric="cosine").fit_transform(X)
    yc, yq = Y[:len(chunk_emb)], Y[len(chunk_emb):]

    fig, ax = plt.subplots(figsize=(10, 7.5))
    for k, src in enumerate(sorted(set(chunk_src))):
        m = np.array([s == src for s in chunk_src])
        ax.scatter(yc[m, 0], yc[m, 1], s=34, alpha=0.75, label=f"chunks: {src}", color=f"C{k}")
    for kind, marker, color, label in (("rag", "*", "black", "PDF questions"), ("web", "^", "crimson", "web questions")):
        m = np.array([t == kind for t in q_types])
        if m.any():
            ax.scatter(yq[m, 0], yq[m, 1], s=200 if kind == "rag" else 90, marker=marker, color=color, label=label, zorder=3)
    for (x, y), qid in zip(yq, q_ids):
        ax.annotate(qid, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_title("Chunk embeddings and eval questions (t-SNE, cosine)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    qs = [json.loads(line) for line in (config.EVAL_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    idx = rag._index()
    if not idx.docs:
        sys.exit("Index is empty: run python ingest.py")
    q_emb = np.asarray(rag.embed([q["question"] for q in qs]), dtype=float)
    out = config.EVAL_DIR / "results"
    out.mkdir(exist_ok=True)
    make_map(idx.emb, [m["source"] for m in idx.metas], q_emb, [q["id"] for q in qs], [q["type"] for q in qs],
             out / "embedding_map.png")
    print(f"saved: {out / 'embedding_map.png'}")


if __name__ == "__main__":
    main()
