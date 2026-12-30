## Retrieval benchmark (13 PDF questions, 125 chunks, page-level gold)

| retrieval | R@1 | R@4 | R@10 | MRR |
|---|---|---|---|---|
| dense | 0.77 | 0.85 | 0.92 | 0.82 |
| bm25 | 0.92 | 1.00 | 1.00 | 0.96 |
| hybrid | 0.85 | 0.92 | 1.00 | 0.89 |

Rank of the gold page among all chunks (1 = best, - = never):

| question | gold page | dense | bm25 | hybrid |
|---|---|---|---|---|
| rag-2 | PDC.pdf p.11 | 24 | 1 | 8 |
| rag-4 | MPIIntro.pdf p.16 | 1 | 1 | 1 |
| rag-5 | PDC.pdf p.13 | 1 | 1 | 1 |
| rag-6 | MPIIntro.pdf p.15 | 1 | 1 | 1 |
| rag-7 | PDC.pdf p.10 | 1 | 2 | 1 |
| rag-8 | PDC.pdf p.12 | 1 | 1 | 1 |
| rag-9 | MPIIntro.pdf p.8 | 1 | 1 | 1 |
| rag-10 | PDC.pdf p.9 | 2 | 1 | 1 |
| rag-11 | PDC.pdf p.2 | 1 | 1 | 1 |
| rag-12 | PDC.pdf p.12 | 1 | 1 | 1 |
| rag-13 | PDC.pdf p.4 | 1 | 1 | 1 |
| rag-14 | PDC.pdf p.2 | 1 | 1 | 1 |
| rag-15 | PDC.pdf p.3 | 9 | 1 | 2 |

## Relevance gate as a classifier (13 answerable vs 9 web questions)

Dense gate (top-1 cosine distance): ROC-AUC 0.88
- current MAX_DISTANCE=0.4: accepts 92% of PDF questions, 22% of web questions
- best threshold (Youden J): 0.36: accepts 92% of PDF questions, 11% of web questions

BM25 gate (top-1 BM25 score): ROC-AUC 0.94
- current BM25_MIN_SCORE=8.0: accepts 100% of PDF questions, 89% of web questions
- suggested BM25_MIN_SCORE (Youden J): 20.1: accepts 77% of PDF questions, 0% of web questions
