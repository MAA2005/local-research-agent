"""Offline tests (no Ollama needed):  python tests/test_agent.py"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import agent  # noqa: E402
import config  # noqa: E402
import tools  # noqa: E402

config.LOG_PATH = Path(tempfile.mkdtemp()) / "runs.jsonl"
config.RAG_FIRST = False  # individual tests switch it on when needed


def reply(content="", calls=()):
    tcs = [NS(function=NS(name=n, arguments=a)) for n, a in calls]
    return NS(message=NS(content=content, tool_calls=tcs or None), eval_count=1, prompt_eval_count=1)


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, **kwargs):
        return self.replies.pop(0)


def set_web(label="http://a.example"):
    tools.TOOLS["web_search"]["fn"] = lambda args, reg: f"[{reg.add(label)}] hit"


def test_bm25_prefers_rare_matching_terms():
    import rag
    docs = ["the heat pump uses refrigerant r32", "the pump and the heat and the cold", "bananas are yellow"]
    bm = rag.BM25([rag.tokenize(d) for d in docs])
    s = bm.scores(rag.tokenize("refrigerant R32"))
    assert s.argmax() == 0 and s[1] == 0 and s[2] == 0
    assert bm.idf["refrigerant"] > bm.idf["the"]
    assert rag.tokenize("MPI_Comm_size") == ["mpi", "comm", "size"]


def test_hybrid_ranking_fuses_dense_and_bm25():
    import numpy as np
    import rag
    dist = np.array([0.1, 0.2, 0.3, 0.4])  # dense: chunk 0 best, chunk 3 worst
    bm = np.array([0.0, 0.0, 0.0, 9.0])    # BM25 only finds chunk 3
    assert rag.ranking(dist, bm, "dense")[0] == 0
    assert rag.ranking(dist, bm, "bm25")[0] == 3
    assert rag.ranking(dist, bm, "hybrid")[0] == 3
    assert list(rag.ranking(dist, np.zeros(4), "hybrid")) == [0, 1, 2, 3]  # no lexical match: dense order


def test_rag_gate_uses_bm25_only_outside_dense_mode():
    import rag
    strong = config.BM25_MIN_SCORE + 1.0
    hit = {"text": "t", "source": "a.pdf", "page": 1, "distance": 0.5, "bm25": strong}
    real_query, real_mode = rag.query, config.RETRIEVAL_MODE
    rag.query = lambda q, k=None: [hit]
    try:
        config.RETRIEVAL_MODE = "dense"
        assert tools.rag_search({"query": "q"}, tools.SourceRegistry()).startswith("No relevant passages")
        config.RETRIEVAL_MODE = "hybrid"
        out = tools.rag_search({"query": "q"}, tools.SourceRegistry())
        assert "a.pdf p.1" in out and f"bm25 {strong:.1f}" in out
    finally:
        rag.query, config.RETRIEVAL_MODE = real_query, real_mode


def test_retrieval_eval_helpers():
    import retrieval_eval as ev
    assert ev.parse_gold("PDC.pdf p.11") == ("PDC.pdf", 11)
    metas = [{"source": "a.pdf", "page": 1}, {"source": "a.pdf", "page": 2}, {"source": "b.pdf", "page": 2}]
    assert ev.gold_rank([2, 0, 1], metas, ("a.pdf", 2)) == 3 and ev.gold_rank([0], metas, ("b.pdf", 2)) is None
    s = ev.summarize_ranks([1, 3, None, 12])
    assert (s["R@1"], s["R@4"], s["R@10"]) == (0.25, 0.5, 0.5) and abs(s["MRR"] - (1 + 1 / 3 + 1 / 12) / 4) < 1e-9
    assert ev.auc([3, 4], [1, 2]) == 1.0 and ev.auc([1, 2], [3, 4]) == 0.0 and ev.auc([1], [1]) == 0.5
    assert ev.best_threshold([0.8, 0.9, 0.3], [0.1, 0.2, 0.25]) == (0.3, 1.0, 0.0)  # perfectly separable
    t, tpr, fpr = ev.best_threshold([0.8, 0.9, 0.3], [0.1, 0.2, 0.35])  # tie: the lower threshold wins
    assert (t, tpr) == (0.3, 1.0) and abs(fpr - 1 / 3) < 1e-9


def test_tool_validation():
    reg = tools.SourceRegistry()
    assert tools.call("nope", {}, reg)[1] is False
    assert tools.call("web_search", {}, reg)[1] is False
    assert tools.call("fetch_page", {"url": "ftp://x"}, reg)[1] is False
    assert tools.call("web_search", {"query": "x", "extra": 1}, reg)[1] is False


def test_registry_dedup():
    reg = tools.SourceRegistry()
    assert reg.add("a") == 1 and reg.add("b") == 2 and reg.add("a") == 1
    assert reg.as_dict() == {1: "a", 2: "b"}


def test_chunking():
    import rag
    chunks = rag.chunk_text("x" * 2000, size=800, overlap=100)
    assert chunks[0] == "x" * 800 and len(chunks) == 3 and all(len(c) <= 800 for c in chunks)
    assert rag.chunk_text("short", size=800, overlap=100) == ["short"]


def test_happy_path():
    set_web()
    agent._client = FakeClient([reply(calls=[("web_search", {"query": "q"})]), reply("Answer [1].")])
    res = agent.run("q")
    assert res.answer == "Answer [1]." and res.cited == [1] and res.invalid_cited == []
    assert res.tool_calls == 1 and res.tool_failures == 0 and res.sources == {1: "http://a.example"}


def test_invalid_citation_flagged():
    agent._client = FakeClient([reply("Made up [7]."), reply("Still made up [7].")])
    res = agent.run("q")
    assert res.invalid_cited == [7] and res.nudged is True


def test_nudge_forces_retrieval():
    tools.TOOLS["rag_search"]["fn"] = lambda args, reg: f"[{reg.add('a.pdf p.1')}] text"
    agent._client = FakeClient([reply("From memory [1]."),
                                reply(calls=[("rag_search", {"query": "q"})]),
                                reply("Per the doc [1].")])
    res = agent.run("q")
    assert res.nudged and res.tool_calls == 1 and res.answer == "Per the doc [1]." and res.invalid_cited == []


def test_code_indices_are_not_citations():
    set_web()
    text = "Use `x[0]`:\n```python\nv = a[1] + b[2]\n```\nPer the source [1]."
    agent._client = FakeClient([reply(calls=[("web_search", {"query": "q"})]), reply(text)])
    res = agent.run("q")
    assert res.cited == [1] and res.invalid_cited == []
    assert "secs" in res.steps[0] and res.steps[0]["error"] == ""


def test_text_fallback_call():
    set_web("u")
    text_call = '{"name": "web_search", "arguments": {"query": "q"}}'
    agent._client = FakeClient([reply(text_call), reply("Done [1].")])
    res = agent.run("q")
    assert res.tool_calls == 1 and res.cited == [1]


def test_forced_answer_after_failures():
    bad = reply(calls=[("fetch_page", {"url": "not-a-url"})])
    agent._client = FakeClient([bad, bad, bad, reply("I could not find it.")])
    res = agent.run("q")
    assert res.tool_failures == config.MAX_TOOL_FAILURES and res.answer == "I could not find it."
    assert "invalid arguments" in res.steps[0]["error"]


def test_plain_mode_and_think_strip():
    agent._client = FakeClient([reply("<think>hmm</think>Paris.")])
    res = agent.run("capital of France?", use_tools=False)
    assert res.answer == "Paris." and res.mode == "plain" and res.tool_calls == 0


def test_rag_first_with_hit():
    tools.TOOLS["rag_search"]["fn"] = lambda args, reg: f"[{reg.add('a.pdf p.1')}] text"
    config.RAG_FIRST = True
    try:
        agent._client = FakeClient([reply("Per the doc [1].")])
        res = agent.run("q")
    finally:
        config.RAG_FIRST = False
    assert res.tool_calls == 1 and res.steps[0]["auto"] and not res.nudged and res.invalid_cited == []


def test_rag_first_empty_then_web():
    tools.TOOLS["rag_search"]["fn"] = lambda args, reg: "No relevant passages in the user's documents for this query."
    set_web()
    config.RAG_FIRST = True
    try:
        agent._client = FakeClient([reply("From memory."),
                                    reply(calls=[("web_search", {"query": "q"})]),
                                    reply("From the web [1].")])
        res = agent.run("q")
    finally:
        config.RAG_FIRST = False
    assert res.nudged and res.tool_calls == 2 and res.cited == [1] and res.invalid_cited == []


def test_web_search_backend_fallback_and_link_filter():
    tried = []

    class FakeDDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, q, max_results, backend):
            tried.append(backend)
            if len(tried) == 1:
                raise RuntimeError("backend down")
            if len(tried) == 2:  # only redirect paths: unusable
                return [{"title": "bad", "body": "x", "href": "/go/v1/abc"}]
            return [{"title": "bad", "body": "x", "href": "/go/v1/abc"},
                    {"title": "good", "body": "y", "href": "https://ok.example/page"}]

    tools.DDGS = FakeDDGS
    reg = tools.SourceRegistry()
    out = tools.web_search({"query": "q"}, reg)
    assert tried == list(config.SEARCH_BACKENDS[:3]) and "https://ok.example/page" in out and "/go/v1" not in out
    assert reg.as_dict() == {1: "https://ok.example/page"}

    class AlwaysDown(FakeDDGS):
        def text(self, q, max_results, backend):
            raise RuntimeError("down")

    tools.DDGS = AlwaysDown
    real_flag = config.WIKI_FALLBACK
    config.WIKI_FALLBACK = False
    try:
        out = tools.web_search({"query": "q"}, tools.SourceRegistry())
    finally:
        config.WIKI_FALLBACK = real_flag
    assert out.startswith("ERROR") and all(b in out for b in config.SEARCH_BACKENDS)


def test_web_search_wikipedia_fallback():
    class Down:
        def __init__(self, timeout=None):
            pass

        def text(self, q, max_results, backend):
            raise RuntimeError("down")

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"query": {"search": [{"title": "Python (programming language)",
                                          "snippet": 'created by <span class="searchmatch">Guido</span>'}]}}

    tools.DDGS = Down
    real_get, real_flag = tools.httpx.get, config.WIKI_FALLBACK
    tools.httpx.get, config.WIKI_FALLBACK = (lambda *a, **k: FakeResp()), True
    try:
        reg = tools.SourceRegistry()
        out = tools.web_search({"query": "q"}, reg)
    finally:
        tools.httpx.get, config.WIKI_FALLBACK = real_get, real_flag
    assert "created by Guido" in out and "<span" not in out
    assert reg.as_dict() == {1: "https://en.wikipedia.org/wiki/Python_(programming_language)"}


def test_rag_roundtrip():
    import rag
    tmp = Path(tempfile.mkdtemp())
    (tmp / "docs").mkdir()
    (tmp / "docs" / "a.txt").write_text("The heat pump uses refrigerant R32 and runs at 3 kW.")
    (tmp / "docs" / "b.txt").write_text("Bananas are yellow and grow in tropical climates.")
    config.DOCS_DIR, config.DB_DIR, rag._db = tmp / "docs", tmp / "db", None
    rag.embed = lambda texts: [[t.lower().count(c) / (len(t) or 1) for c in "abcdefghijklmnopqrstuvwxyz"]
                               for t in texts]  # deterministic stand-in for Ollama embeddings
    info = rag.ingest()
    assert info["files"] == 2 and info["chunks"] == 2 and rag.count() == 2
    hits = rag.query("heat pump refrigerant", k=1)
    assert hits and hits[0]["source"] == "a.txt"
    for mode in ("dense", "bm25", "hybrid"):
        top = rag.query("refrigerant R32", k=1, mode=mode)[0]
        assert top["source"] == "a.txt" and 0.0 <= top["distance"] <= 2.0, mode
    assert rag.query("refrigerant R32", k=1, mode="bm25")[0]["bm25"] > 0


def test_rag_search_relevance_cutoff():
    import rag
    near = {"text": "t", "source": "a.pdf", "page": 1, "distance": 0.2}
    far = {"text": "t", "source": "a.pdf", "page": 2, "distance": 0.5}
    rag.query = lambda q, k=None: [near, far]
    out = tools.rag_search({"query": "q"}, tools.SourceRegistry())
    assert "a.pdf p.1" in out and "a.pdf p.2" not in out
    rag.query = lambda q, k=None: [far]
    assert tools.rag_search({"query": "q"}, tools.SourceRegistry()).startswith("No relevant passages")


def test_question_generation_validation():
    import make_questions as mq
    chunk = "The blocking send MPI_SEND takes six arguments: start, count, datatype, dest, tag, comm. " * 5
    good = json.dumps({"question": "How many arguments does the blocking MPI_SEND take?", "must_contain": ["six"]})
    wrong_kw = json.dumps({"question": "What city is described in this passage?", "must_contain": ["Paris"]})
    replies = iter([good, wrong_kw, "not json"])
    qs = mq.build_rag_questions([(chunk, "a.pdf p.1")] * 3, n=3, seed=1, chat=lambda prompt: next(replies))
    assert len(qs) == 1 and qs[0]["must_contain"] == ["six"] and qs[0]["src"] == "a.pdf p.1" and qs[0]["id"] == "rag-1"


def test_eval_output_files_use_full_model_name_and_types_filter():
    import run_eval
    out = Path(tempfile.mkdtemp())
    rows = [{"id": "rag-1", "type": "rag", "question": "q1", "must_contain": ["x"]},
            {"id": "web-1", "type": "web", "question": "q2", "must_contain": ["y"]}]
    (out / "q.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    config.EVAL_DIR = out
    real_run, real_argv = agent.run, sys.argv
    agent.run = lambda q, use_tools=True, model=None, on_step=None: agent.Result(
        question=q, mode="agent" if use_tools else "plain", model=model, answer="x")
    sys.argv = ["run_eval.py", "--model", "qwen3.5:9b", "--file", str(out / "q.jsonl"), "--types", "rag"]
    try:
        run_eval.main()
    finally:
        agent.run, sys.argv = real_run, real_argv
    rf = int(config.RAG_FIRST)
    for name in (f"qwen3.5_9b_agent_ragfirst{rf}_rag", "qwen3.5_9b_plain_rag"):
        data = (out / "results" / f"{name}.jsonl").read_text().splitlines()
        assert len(data) == 1 and json.loads(data[0])["id"] == "rag-1", name
        assert (out / "results" / f"{name}.csv").exists()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok  ", fn.__name__)
    print(f"{len(fns)} passed")
