"""Retrieval benchmark + relevance-gate analysis (needs Ollama for the question embeddings, about 1 minute).

  python eval/retrieval_eval.py

1. For every RAG question, ranks ALL indexed chunks with dense (cosine), BM25 and hybrid (reciprocal rank
   fusion) retrieval and reports where the gold page lands: Recall@k and MRR (page-level, k=4 is what the agent sees).
2. Treats the relevance gate as a binary classifier, "can the PDFs answer this question?" (RAG questions =
   positive, web questions = negative), and reports ROC-AUC and the threshold that best separates them.
Writes eval/results/retrieval.md.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import rag  # noqa: E402

MODES = ("dense", "bm25", "hybrid")
KS = (1, 4, 10)  # 4 = TOP_K, what the agent actually sees


def parse_gold(src):
    """'PDC.pdf p.11' -> ('PDC.pdf', 11)"""
    name, page = src.rsplit(" p.", 1)
    return name, int(page)


def gold_rank(order, metas, gold):
    """1-based rank of the best-ranked chunk on the gold page, or None."""
    for r, i in enumerate(order, 1):
        if (metas[i]["source"], metas[i]["page"]) == gold:
            return r
    return None


def summarize_ranks(ranks):
    n = len(ranks)
    out = {f"R@{k}": sum(r is not None and r <= k for r in ranks) / n for k in KS}
    out["MRR"] = sum(1 / r for r in ranks if r) / n
    return out


def auc(pos, neg):
    """P(score_pos > score_neg), ties count half (Mann-Whitney). Higher score = more relevant."""
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def best_threshold(pos, neg):
    """Accept if score >= t. Returns (t, TPR, FPR) maximising TPR - FPR (Youden's J)."""
    best = None
    for t in sorted(set(pos) | set(neg)):
        tpr = sum(p >= t for p in pos) / len(pos)
        fpr = sum(n >= t for n in neg) / len(neg)
        if best is None or tpr - fpr > best[1] - best[2] + 1e-12:
            best = (t, tpr, fpr)
    return best


def rates(pos, neg, t):
    return sum(p >= t for p in pos) / len(pos), sum(n >= t for n in neg) / len(neg)


def main():
    qs = [json.loads(line) for line in (config.EVAL_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rag_qs = [q for q in qs if q["type"] == "rag" and "src" in q]
    web_qs = [q for q in qs if q["type"] == "web"]
    idx = rag._index()
    if not idx.docs:
        sys.exit("Index is empty: run python ingest.py")
    cache = {q["id"]: rag.scores(q["question"]) for q in rag_qs + web_qs}  # embeds each question once
    n_chunks = len(idx.docs)

    ranks = {m: [gold_rank(rag.ranking(*cache[q["id"]], m), idx.metas, parse_gold(q["src"])) for q in rag_qs] for m in MODES}
    L = [f"## Retrieval benchmark ({len(rag_qs)} PDF questions, {n_chunks} chunks, page-level gold)", "",
         "| retrieval | " + " | ".join(f"R@{k}" for k in KS) + " | MRR |", "|---|" + "---|" * (len(KS) + 1)]
    for m in MODES:
        s = summarize_ranks(ranks[m])
        L.append(f"| {m} | " + " | ".join(f"{s[f'R@{k}']:.2f}" for k in KS) + f" | {s['MRR']:.2f} |")
    L += ["", "Rank of the gold page among all chunks (1 = best, - = never):", "",
          "| question | gold page | " + " | ".join(MODES) + " |", "|---|---|" + "---|" * len(MODES)]
    for j, q in enumerate(rag_qs):
        L.append(f"| {q['id']} | {q['src']} | " + " | ".join(str(ranks[m][j] or "-") for m in MODES) + " |")

    L += ["", f"## Relevance gate as a classifier ({len(rag_qs)} answerable vs {len(web_qs)} web questions)", ""]
    pos = [-float(cache[q["id"]][0].min()) for q in rag_qs]  # score = -(top-1 cosine distance)
    neg = [-float(cache[q["id"]][0].min()) for q in web_qs]
    t, tpr, fpr = best_threshold(pos, neg)
    cur_tpr, cur_fpr = rates(pos, neg, -config.MAX_DISTANCE)
    L += [f"Dense gate (top-1 cosine distance): ROC-AUC {auc(pos, neg):.2f}",
          f"- current MAX_DISTANCE={config.MAX_DISTANCE}: accepts {cur_tpr:.0%} of PDF questions, {cur_fpr:.0%} of web questions",
          f"- best threshold (Youden J): {-t:.2f}: accepts {tpr:.0%} of PDF questions, {fpr:.0%} of web questions", ""]
    pos = [float(cache[q["id"]][1].max()) for q in rag_qs]  # score = top-1 BM25
    neg = [float(cache[q["id"]][1].max()) for q in web_qs]
    t, tpr, fpr = best_threshold(pos, neg)
    cur_tpr, cur_fpr = rates(pos, neg, config.BM25_MIN_SCORE)
    L += [f"BM25 gate (top-1 BM25 score): ROC-AUC {auc(pos, neg):.2f}",
          f"- current BM25_MIN_SCORE={config.BM25_MIN_SCORE}: accepts {cur_tpr:.0%} of PDF questions, {cur_fpr:.0%} of web questions",
          f"- suggested BM25_MIN_SCORE (Youden J): {t:.1f}: accepts {tpr:.0%} of PDF questions, {fpr:.0%} of web questions"]
    text = "\n".join(L)
    print(text)
    out = config.EVAL_DIR / "results"
    out.mkdir(exist_ok=True)
    (out / "retrieval.md").write_text(text + "\n", encoding="utf-8")
    print(f"\nsaved: {out / 'retrieval.md'}")


if __name__ == "__main__":
    main()
