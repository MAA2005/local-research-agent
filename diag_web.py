"""Why does web search fail?  python diag_web.py   (no model needed, takes about a minute)"""
import time

from ddgs import DDGS

import config
import tools

QUERIES = ["Guido van Rossum Python first release", "Ollama default port"]

print("backend      secs  result")
for backend in config.SEARCH_BACKENDS:
    for q in QUERIES:
        t = time.time()
        try:
            hits = DDGS(timeout=config.SEARCH_TIMEOUT).text(q, max_results=5, backend=backend)
            res = f"{len(hits)} hits, {sum(map(tools._usable, hits))} usable links"
        except Exception as e:
            res = f"{type(e).__name__}: {str(e)[:100]}"
        print(f"{backend:<12} {time.time() - t:5.1f}  {res}  | {q}")

print("\nWikipedia fallback:")
try:
    print(tools._wikipedia(QUERIES[0], tools.SourceRegistry())[:200].replace("\n", " "))
except Exception as e:
    print(f"{type(e).__name__}: {str(e)[:150]}")

print("\nfetch_page:")
for url in ("https://en.wikipedia.org/wiki/Python_(programming_language)", "https://www.python.org/"):
    print(url, "->", tools.fetch_page({"url": url}, tools.SourceRegistry())[:80].replace("\n", " "))
