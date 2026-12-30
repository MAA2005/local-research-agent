# Data Dictionary

## Dataset Overview

The project evaluates a local research agent using
22 questions and 125 indexed document chunks.

The evaluation consists of 13 PDF questions and
9 web questions.

## Document Data

| Field | Type | Description |
|---|---|---|
| source | String | Source document filename |
| page | Integer | Page number in the document |
| text | String | Extracted document passage |
| embedding | Vector | Numerical representation of text |
| distance | Float | Cosine distance from the query |
| bm25 | Float | Keyword-based relevance score |

## Evaluation Data

| Field | Type | Description |
|---|---|---|
| src | String | Expected source document and page |
| auto_correct | Boolean | Automatic keyword-based correctness |
| manual_correct | Boolean | Manual correctness override |

## Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Proportion of correct answers |
| Recall@4 | Retrieval success within the top four results |
| MRR | Mean reciprocal rank |
| ROC-AUC | Ability to distinguish relevant from irrelevant queries |
| Latency | Time required to produce an answer |
| Citation validity | Proportion of answers with valid citation identifiers |
| Tool failure rate | Failed tool calls divided by total tool calls |

## Preprocessing

- PDF text extraction
- Whitespace normalization
- 800-character chunks
- 120-character overlap
- Embedding generation using nomic-embed-text
- Keyword tokenization for BM25

## Privacy

Original private documents, credentials, local databases
and runtime logs are excluded from version control.

