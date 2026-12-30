"""Run the eval set in one or both modes and print a comparison.

  python eval/run_eval.py                          # agent + plain, default model
  python eval/run_eval.py --modes agent --model qwen3:8b
  python eval/run_eval.py --modes agent --rag-first off   # ablation: model decides when to search docs
  python eval/run_eval.py --types rag             # only one question type
  python eval/run_eval.py --limit 3                # smoke test

questions.jsonl: one JSON object per line:
  {"id", "type": "rag"|"web", "question", "must_contain": [strings that must ALL appear]}
Rows containing "REPLACE" are skipped. `auto_correct` is a keyword proxy only: spot-check the CSV and
fill `manual_correct` for the report. Then run eval/summarize.py for the combined table.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent  # noqa: E402
import config  # noqa: E402


def load(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        if "REPLACE" in q["question"] or any("REPLACE" in t for t in q["must_contain"]):
            print(f"skipping placeholder: {q['id']}")
            continue
        rows.append(q)
    return rows


def auto_correct(answer, must):
    a = answer.lower()
    return all(t.lower() in a for t in must)


def summarize(rows):
    n = len(rows)
    if not n:
        return {}
    calls = sum(r["tool_calls"] for r in rows)
    agent_rows = [r for r in rows if r["mode"] == "agent"]
    cite_ok = sum(1 for r in agent_rows if r["cited"] and not r["invalid_cited"])
    return {
        "n": n,
        "auto_acc": round(sum(r["auto_correct"] for r in rows) / n, 2),
        "cite_ok": round(cite_ok / len(agent_rows), 2) if agent_rows else None,
        "tool_fail_rate": round(sum(r["tool_failures"] for r in rows) / calls, 2) if calls else None,
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 1),
        "avg_tool_calls": round(calls / n, 1),
        "nudged": sum(1 for r in agent_rows if r["nudged"]),
        "errors": sum(1 for r in rows if r["error"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["agent", "plain"], choices=["agent", "plain"])
    ap.add_argument("--model", default=config.MODEL)
    ap.add_argument("--rag-first", choices=["on", "off"], default=None)
    ap.add_argument("--types", nargs="+", default=["rag", "web"], choices=["rag", "web"])
    ap.add_argument("--retrieval", choices=["dense", "bm25", "hybrid"], default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--file", default=str(config.EVAL_DIR / "questions.jsonl"))
    args = ap.parse_args()
    if args.rag_first:
        config.RAG_FIRST = args.rag_first == "on"
    if args.retrieval:
        config.RETRIEVAL_MODE = args.retrieval

    questions = [q for q in load(Path(args.file)) if q["type"] in args.types]
    if args.limit:
        questions = questions[:args.limit]
    out_dir = config.EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    slug = args.model.replace(":", "_").replace("/", "_")
    tag = "" if set(args.types) == {"rag", "web"} else "_" + "+".join(sorted(args.types))

    for mode in args.modes:
        label_mode = mode if mode == "plain" else f"agent(rag_first={'on' if config.RAG_FIRST else 'off'}, retrieval={config.RETRIEVAL_MODE})"
        rows = []
        for i, q in enumerate(questions, 1):
            print(f"[{label_mode}] {i}/{len(questions)} {q['id']}", flush=True)
            res = agent.run(q["question"], use_tools=(mode == "agent"), model=args.model)
            row = {"id": q["id"], "type": q["type"], **vars(res)}
            row["auto_correct"] = auto_correct(res.answer, q["must_contain"])
            rows.append(row)
        # NOTE: never use Path.with_suffix here: model names contain dots (qwen3.5) and it would cut them
        rf = f"_ragfirst{int(config.RAG_FIRST)}" + ("" if config.RETRIEVAL_MODE == "dense" else f"_{config.RETRIEVAL_MODE}")
        stem = f"{slug}_{mode}" + (rf if mode == "agent" else "") + tag
        base = out_dir / stem
        Path(f"{base}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        with Path(f"{base}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "type", "mode", "question", "answer", "auto_correct", "manual_correct"])
            for r in rows:
                w.writerow([r["id"], r["type"], r["mode"], r["question"], r["answer"], r["auto_correct"], ""])
        print(f"\n== {args.model} / {label_mode} ==")
        for label, subset in [("all", rows)] + [(t, [r for r in rows if r["type"] == t]) for t in ("rag", "web")]:
            if subset:
                s = summarize(subset)
                print(f"{label:>4}: {s}")
        print(f"saved: {base}.jsonl / .csv\n")

    print("next: python eval/summarize.py   (combined table + failure reasons)")


if __name__ == "__main__":
    main()
