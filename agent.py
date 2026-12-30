"""Tool-calling agent: bounded steps, schema-validated calls, numbered citations, JSONL run log."""
import json
import re
import time
from dataclasses import asdict, dataclass, field

import ollama

import config
import tools

_client = ollama.Client(host=config.OLLAMA_HOST)

SYSTEM_AGENT = """You are a research assistant running locally. Tools:
- rag_search: the user's own documents (PDFs, notes).
- web_search: find web pages. Snippets are short, so fetch_page the best result before relying on it.
- fetch_page: read one web page.
Rules:
0. Check the user's documents with rag_search first (this may already be done for you). Use web_search only if they have nothing relevant. Never answer from memory.
1. Cite every factual claim with its source number in brackets, like [2]. Use only numbers that appear in tool results.
2. Never invent a source or a number. If the tools do not give the answer, say you could not find it.
3. Use few tool calls. Stop searching once you can answer.
4. Be concise: a short answer with citations, nothing else."""

SYSTEM_PLAIN = "You are a concise research assistant. Answer directly. If you are not sure, say so."

NUDGE = ("You have no retrieved sources yet. Do not answer from memory. If the user's documents had nothing "
         "relevant, call web_search now (or rag_search with different words), then answer using only what "
         "the tools return, citing sources as [n].")

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_CITE_RE = re.compile(r"\[(\d+)\]")
_CODE_RE = re.compile(r"```.*?```|`[^`\n]+`", re.S)  # code like x[0] is not a citation


@dataclass
class Result:
    question: str
    mode: str
    model: str
    answer: str = ""
    sources: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    tool_calls: int = 0
    tool_failures: int = 0
    cited: list = field(default_factory=list)
    invalid_cited: list = field(default_factory=list)
    latency_s: float = 0.0
    tokens: int = 0
    error: str = ""
    nudged: bool = False  # True if the model first tried to answer with zero retrieved sources


def _chat(model, messages, tool_specs=None):
    kwargs = {"model": model, "messages": messages,
              "options": {"temperature": config.TEMPERATURE, "num_ctx": config.NUM_CTX}}
    if tool_specs:
        kwargs["tools"] = tool_specs
    try:
        return _client.chat(think=config.THINK, **kwargs)
    except ollama.ResponseError as e:
        if "think" in str(e).lower():  # model has no thinking mode
            return _client.chat(**kwargs)
        raise


def _tokens(resp):
    return (getattr(resp, "prompt_eval_count", 0) or 0) + (getattr(resp, "eval_count", 0) or 0)


def _text_tool_call(content):
    """Some small models print the call as JSON text instead of using tool_calls."""
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters"))
    if name in tools.TOOLS and isinstance(args, dict):
        return name, args
    return None


def _calls(msg):
    calls = [(tc.function.name, dict(tc.function.arguments or {}))
             for tc in (getattr(msg, "tool_calls", None) or [])]
    if not calls:
        fallback = _text_tool_call(getattr(msg, "content", ""))
        if fallback:
            calls = [fallback]
    return calls


def _exec(name, args, reg, res, emit, step, auto=False):
    emit("tool_call", {"name": name, "args": args})
    t1 = time.time()
    out, ok = tools.call(name, args, reg)
    res.tool_calls += 1
    res.tool_failures += 0 if ok else 1
    row = {"step": step, "tool": name, "args": args, "ok": ok,
           "secs": round(time.time() - t1, 1), "error": "" if ok else out[:400], "preview": out[:300]}
    if auto:
        row["auto"] = True
    res.steps.append(row)
    emit("tool_result", {"name": name, "ok": ok, "preview": out[:300]})
    return out


def _log(res):
    config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **asdict(res)}
    with config.LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(question, use_tools=True, model=None, on_step=None):
    model = model or config.MODEL
    emit = on_step or (lambda *_: None)
    res = Result(question=question, mode="agent" if use_tools else "plain", model=model)
    reg = tools.SourceRegistry()
    messages = [{"role": "system", "content": SYSTEM_AGENT if use_tools else SYSTEM_PLAIN},
                {"role": "user", "content": question}]
    t0 = time.time()
    try:
        answer = None
        if use_tools and config.RAG_FIRST:
            args = {"query": question}
            out = _exec("rag_search", args, reg, res, emit, 0, auto=True)
            messages.append({"role": "assistant", "content": "",
                             "tool_calls": [{"function": {"name": "rag_search", "arguments": args}}]})
            messages.append({"role": "tool", "tool_name": "rag_search", "content": out})
        if use_tools:
            for step in range(1, config.MAX_STEPS + 1):
                resp = _chat(model, messages, tools.specs())
                res.tokens += _tokens(resp)
                msg = resp.message
                calls = _calls(msg)
                if not calls:
                    if config.REQUIRE_SOURCES and not reg.as_dict() and not res.nudged:
                        res.nudged = True
                        messages.append(msg)
                        messages.append({"role": "user", "content": NUDGE})
                        emit("nudge", {})
                        continue
                    answer = msg.content
                    break
                messages.append(msg)
                for name, args in calls:
                    out = _exec(name, args, reg, res, emit, step)
                    messages.append({"role": "tool", "tool_name": name, "content": out})
                if res.tool_failures >= config.MAX_TOOL_FAILURES:
                    break
            if answer is None:  # step cap or too many failures: answer from what was gathered
                messages.append({"role": "user", "content":
                                 "Stop using tools. Answer now using only the information gathered above, "
                                 "citing sources as [n]. If it is not enough, say so."})
                resp = _chat(model, messages)
                res.tokens += _tokens(resp)
                answer = resp.message.content
        else:
            resp = _chat(model, messages)
            res.tokens += _tokens(resp)
            answer = resp.message.content
        res.answer = _THINK_RE.sub("", answer or "").strip()
    except Exception as e:
        res.error = f"{type(e).__name__}: {e}"
    res.latency_s = round(time.time() - t0, 2)
    res.sources = reg.as_dict()
    if use_tools:
        res.cited = sorted({int(x) for x in _CITE_RE.findall(_CODE_RE.sub("", res.answer))})
        res.invalid_cited = [i for i in res.cited if i not in res.sources]
    _log(res)
    return res
