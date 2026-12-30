"""All tunables live here.

TUNING ORDER (change one thing at a time; note which symptom appears first):
 1. Tool calls malformed / ignored  -> TEMPERATURE 0.2 -> 0.0, then MODEL="qwen3:8b".
 2. Answer ignores retrieved text or gets cut off -> raise NUM_CTX (8192 -> 12288) only while
    `ollama ps` still shows 100% GPU; otherwise lower FETCH_MAX_CHARS, then TOP_K.
 3. Slow (>60 s per answer) -> lower FETCH_MAX_CHARS, then MAX_STEPS, then SEARCH_TIMEOUT.
 4. Irrelevant RAG hits -> CHUNK_SIZE 800 -> 500, then TOP_K up; re-run ingest.py after any chunk change.
 5. Weak reasoning but tools fine -> THINK = True (slower).
 6. rag_search says "no relevant passages" for something your PDFs DO cover -> raise MAX_DISTANCE toward 0.45.
    Off-topic questions still get citations from your PDFs -> lower it toward 0.35.
 8. RETRIEVAL_MODE: keep "dense" unless eval/retrieval_eval.py shows hybrid has higher R@4 and MRR on your
    questions; then set "hybrid", copy the suggested BM25_MIN_SCORE, and re-run run_eval.py --types rag.
 7. Report ablation: RAG_FIRST False = the model decides when to search your documents (it often skips
    them); True = guaranteed. Compare with: python eval/run_eval.py --modes agent --rag-first off
"""
import os
from pathlib import Path

ROOT = Path(__file__).parent

# --- Models ---
MODEL = os.getenv("AGENT_MODEL", "qwen3.5:9b")  # fallback: "qwen3:8b"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
THINK = False

# --- Agent loop ---
TEMPERATURE = 0.2
NUM_CTX = 8192
MAX_STEPS = 6              # max model calls that may request tools
MAX_TOOL_FAILURES = 3      # after this many failed tool calls, force a final answer
RAG_FIRST = True           # agent runs rag_search on the question before the model's first turn
REQUIRE_SOURCES = True     # correctness guard: an answer with zero retrieved sources is ungrounded,
                           # so the model is told once to retrieve something first

# --- Tools ---
SEARCH_RESULTS = 5
SEARCH_BACKENDS = ("auto", "duckduckgo", "brave", "startpage")  # tried in order until one gives usable links
WIKI_FALLBACK = True       # last resort when every backend fails: Wikipedia search API (no key needed)
SEARCH_TIMEOUT = 8         # seconds per backend; worst case = (len(SEARCH_BACKENDS) + 1) * SEARCH_TIMEOUT
FETCH_MAX_CHARS = 6000
HTTP_TIMEOUT = 20

# --- RAG ---
CHUNK_SIZE = 800           # characters
CHUNK_OVERLAP = 120
TOP_K = 4
MAX_DISTANCE = 0.40        # cosine-distance cutoff for rag_search hits (nomic-embed-text). Measured on the
                           # 2-PDF corpus: relevant 0.19-0.29, off-topic 0.50-0.58. Re-measure if docs change.
EMBED_BATCH = 32
RETRIEVAL_MODE = "dense"   # "dense" (cosine), "bm25" (keywords) or "hybrid" (reciprocal rank fusion of both)
RRF_K = 60                 # standard RRF constant; rarely worth changing
BM25_MIN_SCORE = 20.0      # in bm25/hybrid mode a hit also passes the gate if its BM25 score is at least this.
                           # Chosen with eval/retrieval_eval.py (Youden J; 13 PDF vs 9 web questions; ROC-AUC 0.94):
                           # 8.0 let 89% of web questions through, 20.0 lets 0% through and keeps 77% of PDF questions.
                           # Tuned on the eval questions themselves, so optimistic; re-run after changing docs.

# --- Paths ---
DOCS_DIR = ROOT / "docs"
DB_DIR = ROOT / "chroma_db"
LOG_PATH = ROOT / "logs" / "runs.jsonl"
EVAL_DIR = ROOT / "eval"
