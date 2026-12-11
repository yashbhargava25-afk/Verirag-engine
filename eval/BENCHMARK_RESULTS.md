# TraceRAG Retrieval & Generation Benchmark Results

- **Evaluated**: 2026-12-11 15:44 UTC
- **Dataset**: `eval/golden_dataset.json` (18 technical & cybersecurity Q&A pairs across 3 PDFs)
- **Evaluator Mode**: `local` | **Reranker**: `lexical` | **Chunking**: `size=450, overlap=80`

## Baseline Vector Search vs. Hybrid Search + Reranking

| Pipeline | Context Precision | Context Recall | Faithfulness | Answer Relevance | Latency p50 (ms) | Latency p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Vector Search** | 0.519 | 0.569 | 1.000 | 0.499 | 2.41 | 7.61 |
| **Hybrid Search + Reranking** | 0.931 | 0.944 | 1.000 | 0.707 | 8.42 | 9.75 |

### Relative Delta (Hybrid + Reranking vs. Baseline Vector Search)

- **Context Precision**: `+0.412`
- **Context Recall**: `+0.375`
- **Faithfulness**: `+0.000`
- **Answer Relevance**: `+0.209`

## Breakdown by Question Category

| Pipeline | Category | Count | Context Precision | Context Recall | Faithfulness | Answer Relevance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Vector Search | `architecture` | 5 | 0.300 | 0.350 | 1.000 | 0.325 |
| Baseline Vector Search | `exact_identifier` | 4 | 0.708 | 0.812 | 1.000 | 0.785 |
| Baseline Vector Search | `pii_compliance` | 2 | 0.875 | 1.000 | 1.000 | 0.918 |
| Baseline Vector Search | `security_governance` | 7 | 0.464 | 0.464 | 1.000 | 0.340 |
| Hybrid Search + Reranking | `architecture` | 5 | 0.850 | 1.000 | 1.000 | 0.836 |
| Hybrid Search + Reranking | `exact_identifier` | 4 | 1.000 | 1.000 | 1.000 | 0.729 |
| Hybrid Search + Reranking | `pii_compliance` | 2 | 1.000 | 1.000 | 1.000 | 0.803 |
| Hybrid Search + Reranking | `security_governance` | 7 | 0.929 | 0.857 | 1.000 | 0.576 |
