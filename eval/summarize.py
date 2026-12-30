"""Combine every eval/results/*.jsonl into one markdown table and list the agent's auto-check failures.
  python eval/summarize.py      (writes eval/results/ALL_summary.md)"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_eval  # noqa: E402

RES = HERE / "results"
YES = {"1", "y", "yes", "true", "correct", "c"}
KEYS = ["n", "auto_acc", "cite_ok", "tool_fail_rate", "avg_latency_s", "avg_tool_calls", "nudged", "errors"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def manual_acc(stem):
    p = RES / f"{stem}.csv"
    if not p.exists():
        return "-"
    with p.open(encoding="utf-8") as f:
        vals = [r["manual_correct"].strip().lower() for r in csv.DictReader(f)]
    graded = [v for v in vals if v]
    return f"{sum(v in YES for v in graded) / len(graded):.2f} ({len(graded)}/{len(vals)} graded)" if graded else "-"


lines = ["| run | subset | " + " | ".join(KEYS) + " | manual_acc |", "|" + "---|" * (len(KEYS) + 3)]
for f in sorted(RES.glob("*.jsonl")):
    rows = read_jsonl(f)
    for label, subset in [("all", rows)] + [(t, [r for r in rows if r["type"] == t]) for t in ("rag", "web")]:
        if subset:
            s = run_eval.summarize(subset)
            cells = " | ".join("-" if s[k] is None else str(s[k]) for k in KEYS)
            lines.append(f"| {f.stem} | {label} | {cells} | {manual_acc(f.stem) if label == 'all' else '-'} |")
RES.mkdir(exist_ok=True)
(RES / "ALL_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

qs = {q["id"]: q for q in read_jsonl(HERE / "questions.jsonl")}
print("\nAuto-check failures (agent, rag_first=on):")
for f in sorted(RES.glob("*_agent_ragfirst1*.jsonl")):
    for r in read_jsonl(f):
        if not r["auto_correct"]:
            ans = r["answer"][:160].replace("\n", " ")
            print(f"- {r['id']} want {qs[r['id']]['must_contain']} | tools={r['tool_calls']} err={r['error'] or '-'} | {ans}")

LOG = HERE.parent / "logs" / "runs.jsonl"
if LOG.exists():
    reasons = Counter()
    for r in read_jsonl(LOG):
        for s in r.get("steps", []):
            if not s.get("ok", True):
                reasons[(s["tool"], s.get("error", "")[:110].replace("\n", " "))] += 1
    print("\nTool failures by reason (all runs in logs/runs.jsonl):")
    for (tool, err), n in reasons.most_common(12):
        print(f"{n:>4}  {tool}: {err}")
