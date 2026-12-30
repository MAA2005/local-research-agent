# Local Research Agent

Local LLM (Ollama) with three tools: `rag_search` (your PDFs), `web_search`, `fetch_page`.
Answers carry `[n]` citations that the agent checks against what was actually retrieved.
Your documents are searched first on every question; the web is used only if they have nothing relevant.

## Setup (Ubuntu)
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:9b          # ~6.6 GB: start this first
ollama pull nomic-embed-text    # embeddings
nvidia-smi                      # must work, or Ollama falls back to CPU

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_agent.py      # offline sanity check
```

## Run
```bash
cp ~/your-pdfs/*.pdf docs/      # text PDFs only; scans have no text layer
python ingest.py                # rebuild the index after any docs change
streamlit run app.py --server.headless true
ollama ps                       # while answering: PROCESSOR should say 100% GPU
```
Every answer has a "Tool trace" (tool, args, seconds, error). All runs are logged to `logs/runs.jsonl`.

Web search failing? `python diag_web.py` tests every backend and the fallback one by one.

## Evaluate
```bash
python eval/make_questions.py              # 15 RAG questions generated from your PDFs + 7 web questions
# skim eval/questions.jsonl, delete bad questions (each RAG row has "src" = file + page to verify)
python eval/run_eval.py --limit 3          # smoke test
python eval/run_eval.py                    # agent vs plain, same questions (~15-30 min)
python eval/run_eval.py --modes agent --rag-first off   # ablation for the report
```
Outputs in `eval/results/`: `.jsonl` (full data), `.csv` (fill `manual_correct`), `*_summary.md` (table for the report).
`auto_correct` is a keyword proxy: hand-check the CSV before quoting accuracy numbers.

## ML extras
```bash
python eval/retrieval_eval.py    # Recall@k / MRR for dense vs BM25 vs hybrid, plus ROC-AUC of the relevance gate
python eval/embedding_map.py     # t-SNE map of chunks and questions -> eval/results/embedding_map.png
python eval/run_eval.py --types rag --modes agent --retrieval hybrid   # end-to-end with hybrid retrieval
```
In the app, the sidebar "Retrieval" switch changes the mode live, and the tool trace shows each hit's distance and BM25 score.

## Files
`config.py` all tunables + tuning order | `agent.py` loop | `tools.py` tools + schemas |
`rag.py`/`ingest.py` index | `app.py` UI | `eval/` | `tests/`

Notes: each question is independent (no chat memory).
