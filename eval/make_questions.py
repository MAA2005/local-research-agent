"""Build eval/questions.jsonl = RAG questions generated from YOUR indexed PDFs + a fixed set of web questions.

  python eval/make_questions.py [--n 15] [--seed 1]

Needs the index (python ingest.py) and Ollama running. Skim the output file and delete bad questions
(vague, answerable from general knowledge, or wrong keywords) before running run_eval.py.
Each RAG row has "src" (file + page) so you can verify the answer on the slide.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

MIN_CHUNK_CHARS = 300

WEB = [
    {"id": "web-1", "type": "web", "question": "Who created the Python programming language, and in what year was its first public release (0.9.0)?", "must_contain": ["Guido", "1991"]},
    {"id": "web-2", "type": "web", "question": "In what year was the paper 'Attention Is All You Need' published, and at which company did most of its authors work?", "must_contain": ["2017", "Google"]},
    {"id": "web-3", "type": "web", "question": "What is the default port that the Ollama server listens on?", "must_contain": ["11434"]},
    {"id": "web-4", "type": "web", "question": "What is the default port that Streamlit apps run on?", "must_contain": ["8501"]},
    {"id": "web-5", "type": "web", "question": "Who is the first author of the paper 'Attention Is All You Need'?", "must_contain": ["Vaswani"]},
    {"id": "web-6", "type": "web", "question": "Who is the first author of the paper 'Deep Residual Learning for Image Recognition' (ResNet)?", "must_contain": ["Kaiming"]},
    {"id": "web-7", "type": "web", "question": "Which organization maintains the MPI (Message Passing Interface) standard?", "must_contain": ["MPI Forum"]},
    # web-8/9 are about events after the model's training cutoff: the plain model cannot know them
    {"id": "web-8", "type": "web", "question": "Which country won the 2026 FIFA World Cup, and which player scored the winning goal in the final?", "must_contain": ["Spain", "Torres"]},
    {"id": "web-9", "type": "web", "question": "Which team won Super Bowl LX in February 2026, and who was named Super Bowl MVP?", "must_contain": ["Seahawks", "Walker"]},
]

PROMPT = """Passage from a course document:
---
{chunk}
---
Write ONE question that can only be answered from this passage (not from general knowledge). Name the topic in the question so it makes sense on its own. Then list 1-3 short keywords or numbers, copied exactly from the passage, that a correct answer must contain.
Reply as JSON: {{"question": "...", "must_contain": ["..."]}}"""


def load_chunks():
    import rag
    got = rag._collection().get(include=["documents", "metadatas"])
    return [(d, f"{m['source']} p.{m['page']}") for d, m in zip(got["documents"], got["metadatas"])]


def llm_chat(prompt):
    import agent
    import ollama
    kwargs = {"model": config.MODEL, "messages": [{"role": "user", "content": prompt}], "format": "json",
              "options": {"temperature": 0.3, "num_ctx": 4096}}
    try:
        r = agent._client.chat(think=False, **kwargs)
    except ollama.ResponseError as e:
        if "think" not in str(e).lower():
            raise
        r = agent._client.chat(**kwargs)
    return r.message.content


def _validate(raw, chunk, seen):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    q, kw = obj.get("question"), obj.get("must_contain")
    if not isinstance(q, str) or not 15 <= len(q.strip()) <= 300 or not isinstance(kw, list):
        return None
    kw = [k.strip() for k in kw if isinstance(k, str) and 2 <= len(k.strip()) <= 60][:3]
    if not kw or any(k.lower() not in chunk.lower() for k in kw):  # keywords must come from the passage
        return None
    if q.strip().lower() in seen:
        return None
    return q.strip(), kw


def build_rag_questions(chunks, n, seed, chat):
    chunks = [c for c in chunks if len(c[0]) >= MIN_CHUNK_CHARS]
    random.Random(seed).shuffle(chunks)
    out, seen = [], set()
    for text, src in chunks:
        if len(out) >= n:
            break
        got = _validate(chat(PROMPT.format(chunk=text)), text, seen)
        if got:
            q, kw = got
            seen.add(q.lower())
            out.append({"id": f"rag-{len(out) + 1}", "type": "rag", "question": q, "must_contain": kw, "src": src})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(config.EVAL_DIR / "questions.jsonl"))
    args = ap.parse_args()
    chunks = load_chunks()
    if not chunks:
        sys.exit("Index is empty. Put PDFs in docs/ and run: python ingest.py")
    rows = build_rag_questions(chunks, args.n, args.seed, llm_chat)
    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows + WEB) + "\n", encoding="utf-8")
    for r in rows:
        print(f"{r['id']} [{r['src']}] {r['question']}  -> {r['must_contain']}")
    print(f"\nWrote {len(rows)} RAG + {len(WEB)} web questions to {args.out}")
    if len(rows) < args.n:
        print(f"Only {len(rows)}/{args.n} valid questions came out; re-run with a different --seed to add more.")
    print("Skim the file and delete any bad question before running run_eval.py.")


if __name__ == "__main__":
    main()
