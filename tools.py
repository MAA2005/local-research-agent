"""Tools + JSON schemas. Each tool: fn(args: dict, reg: SourceRegistry) -> str.
Results are tagged [n]; the model cites with those numbers and the agent verifies them."""
import re
from urllib.parse import quote

import httpx
import trafilatura
from ddgs import DDGS
from jsonschema import ValidationError, validate

import config

UA = "Mozilla/5.0 (X11; Linux x86_64) LocalResearchAgent/0.1"


class SourceRegistry:
    def __init__(self):
        self._ids = {}

    def add(self, label):
        return self._ids.setdefault(label, len(self._ids) + 1)

    def as_dict(self):
        return {i: label for label, i in self._ids.items()}


def _usable(hit):
    # drop redirect/tracking paths: a citation must be a real, checkable URL
    return str(hit.get("href", "")).startswith(("http://", "https://"))


def _wikipedia(query, reg):
    """Keyless fallback: MediaWiki search API."""
    r = httpx.get("https://en.wikipedia.org/w/api.php", timeout=config.SEARCH_TIMEOUT, headers={"User-Agent": UA},
                  params={"action": "query", "list": "search", "srsearch": query, "format": "json",
                          "srlimit": config.SEARCH_RESULTS})
    r.raise_for_status()
    out = []
    for it in r.json()["query"]["search"]:
        url = "https://en.wikipedia.org/wiki/" + quote(it["title"].replace(" ", "_"), safe="()_,'!*-.")
        snippet = re.sub(r"<[^>]+>", "", it["snippet"])
        out.append(f"[{reg.add(url)}] {it['title']} (Wikipedia)\n{snippet}\n{url}")
    return "\n\n".join(out)


def web_search(args, reg):
    reasons = []
    for backend in config.SEARCH_BACKENDS:
        try:
            hits = DDGS(timeout=config.SEARCH_TIMEOUT).text(
                args["query"], max_results=config.SEARCH_RESULTS, backend=backend)
        except Exception as e:
            reasons.append(f"{backend}: {str(e)[:60]}")
            continue
        hits = [h for h in (hits or []) if _usable(h)]
        if hits:
            return "\n\n".join(
                f"[{reg.add(h['href'])}] {h['title']}\n{h['body']}\n{h['href']}" for h in hits
            )
        reasons.append(f"{backend}: no usable links")
    if config.WIKI_FALLBACK:
        try:
            out = _wikipedia(args["query"], reg)
            if out:
                return out
            reasons.append("wikipedia: no results")
        except Exception as e:
            reasons.append(f"wikipedia: {str(e)[:60]}")
    return "ERROR: search failed on all backends: " + "; ".join(reasons)


def fetch_page(args, reg):
    url = args["url"]
    try:
        r = httpx.get(url, timeout=config.HTTP_TIMEOUT, follow_redirects=True, headers={"User-Agent": UA})
        r.raise_for_status()
    except Exception as e:
        return f"ERROR: could not fetch {url}: {e}"
    text = trafilatura.extract(r.text) or ""
    if not text.strip():
        return f"ERROR: no readable text at {url}"
    return f"[{reg.add(url)}] {url}\n{text[:config.FETCH_MAX_CHARS]}"


def _relevant(hit):
    if hit["distance"] <= config.MAX_DISTANCE:
        return True
    return config.RETRIEVAL_MODE != "dense" and hit.get("bm25", 0.0) >= config.BM25_MIN_SCORE


def rag_search(args, reg):
    import rag  # lazy: web-only use does not need chromadb loaded
    try:
        hits = rag.query(args["query"], config.TOP_K)
    except Exception as e:
        return f"ERROR: document search failed: {e}"
    if not hits:
        return "No matching documents (index empty? run ingest.py)."
    hits = [h for h in hits if _relevant(h)]
    if not hits:
        return "No relevant passages in the user's documents for this query."
    return "\n\n".join(
        f"[{reg.add(h['source'] + ' p.' + str(h['page']))}] {h['source']} p.{h['page']} "
        f"(dist {h['distance']:.2f}, bm25 {h.get('bm25', 0.0):.1f})\n{h['text']}"
        for h in hits
    )


def _schema(prop, desc, extra=None):
    p = {"type": "string", "description": desc, **(extra or {})}
    return {"type": "object", "properties": {prop: p}, "required": [prop], "additionalProperties": False}


TOOLS = {
    "rag_search": {
        "fn": rag_search,
        "description": "Search the user's own documents (PDFs, notes). Returns numbered excerpts.",
        "parameters": _schema("query", "What to look for, as a short search phrase."),
    },
    "web_search": {
        "fn": web_search,
        "description": "Search the web. Returns numbered titles, snippets and URLs.",
        "parameters": _schema("query", "Search query, 2-8 words."),
    },
    "fetch_page": {
        "fn": fetch_page,
        "description": "Download a web page and return its main text. Use on a URL from web_search.",
        "parameters": _schema("url", "Full http(s) URL.", {"pattern": "^https?://"}),
    },
}


def specs():
    return [{"type": "function",
             "function": {"name": n, "description": t["description"], "parameters": t["parameters"]}}
            for n, t in TOOLS.items()]


def call(name, args, reg):
    """Validate and run a tool. Returns (output, ok)."""
    if name not in TOOLS:
        return f"ERROR: unknown tool '{name}'. Available: {', '.join(TOOLS)}.", False
    try:
        validate(args, TOOLS[name]["parameters"])
    except ValidationError as e:
        return f"ERROR: invalid arguments for {name}: {e.message}. Call it again with valid arguments.", False
    out = TOOLS[name]["fn"](args, reg)
    return out, not out.startswith("ERROR")
