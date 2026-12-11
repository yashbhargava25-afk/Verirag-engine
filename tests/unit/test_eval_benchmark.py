"""Unit tests for the automated RAG evaluation suite and golden dataset."""

import json
from pathlib import Path

from langchain_core.documents import Document

from eval.run_benchmark import (
    compute_context_precision,
    compute_context_recall,
    compute_local_answer_relevance,
    compute_local_faithfulness,
    percentile,
    run_benchmark,
)


def test_golden_dataset_has_at_least_15_valid_entries():
    dataset_path = Path("eval/golden_dataset.json")
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(data) >= 15
    for item in data:
        assert item["id"]
        assert item["question"]
        assert item["ground_truth"]
        assert item["expected_doc"].endswith(".pdf")
        assert item["expected_page"] >= 1
        assert len(item["required_facts"]) >= 1


def test_rag_evaluation_metrics_and_percentiles():
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == 38.5

    item = {
        "expected_doc": "doc.pdf",
        "expected_page": 1,
        "required_facts": ["TR-101", "SHA-256"],
    }
    relevant = Document(
        page_content="Code TR-101 indicates SHA-256 duplicate skipped.",
        metadata={"filename": "doc.pdf", "page_number": 1},
    )
    irrelevant = Document(
        page_content="Unrelated paragraph about UI theming.",
        metadata={"filename": "other.pdf", "page_number": 2},
    )

    # Relevant chunk ranked 2nd -> AP = 1/2 = 0.5; ranked 1st -> AP = 1.0
    assert compute_context_precision([irrelevant, relevant], item) == 0.5
    assert compute_context_precision([relevant, irrelevant], item) == 1.0
    assert compute_context_recall([relevant, irrelevant], item) == 1.0

    answer = "Code TR-101 indicates SHA-256 duplicate skipped."
    assert compute_local_faithfulness(answer, [relevant]) == 1.0
    assert (
        compute_local_answer_relevance(
            "What does TR-101 mean?",
            answer,
            "TR-101 means SHA-256 duplicate skipped.",
            item["required_facts"],
        )
        > 0.85
    )


def test_run_benchmark_compare_writes_markdown_report(tmp_path: Path):
    output_md = tmp_path / "BENCHMARK_RESULTS.md"
    summaries = run_benchmark(
        dataset_path=Path("eval/golden_dataset.json"),
        docs_dir=Path("eval/sample_docs"),
        output_path=output_md,
        judge_mode="local",
        reranker_mode="lexical",
        compare=True,
    )
    assert len(summaries) == 2
    baseline, hybrid = summaries[0], summaries[1]
    assert hybrid.context_precision >= baseline.context_precision
    assert hybrid.context_recall >= baseline.context_recall
    assert output_md.exists()
    content = output_md.read_text(encoding="utf-8")
    assert "Baseline Vector Search" in content
    assert "Hybrid Search + Reranking" in content
