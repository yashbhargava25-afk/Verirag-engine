"""Automated RAG benchmark suite comparing Baseline Vector Search vs Hybrid + Reranking.

Computes RAGAS-aligned metrics:
  - Context Precision (Average Precision@K over retrieved chunks)
  - Context Recall (ground-truth fact coverage in retrieved context)
  - Faithfulness (answer claims grounded in retrieved context)
  - Answer Relevance (alignment with user question & ground truth)
  - End-to-End Retrieval Latency (p50 and p95 in milliseconds)

Supports two evaluation modes:
  1. `--judge llm`: Uses the configured LLMFactory chat model + embeddings from `.env`
     (LLM-as-a-judge structured JSON scoring).
  2. `--judge local`: Deterministic, zero-network benchmark using 384-dim hashed n-gram
     embeddings, grounded extractive synthesis, and claim-level scoring for CI/offline runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.core.config import Settings, get_settings
from app.core.llm import LLMFactory
from app.services.loader import DocumentProcessor
from app.services.reranker import RerankerService
from app.services.retriever import HybridRetrieverService, tokenize_for_bm25
from app.services.vectorstore import VectorStoreService
from app.utils.hashing import compute_sha256_file
from eval.build_sample_docs import build_sample_docs

_WORD_RE = re.compile(r"[a-zA-Z0-9._-]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class HashNgramEmbeddings(Embeddings):
    """Offline 384-dim signed random-projection n-gram embeddings for local benchmarking."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            return vec

        # Unigrams + word bigrams (deliberately coarse on rare exact codes to mirror dense search)
        features = list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@dataclass
class QueryEvalResult:
    """Per-question evaluation scores and latency."""

    eval_id: str
    category: str
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    latency_ms: float


@dataclass
class PipelineSummary:
    """Aggregated benchmark scores across the golden dataset."""

    name: str
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    p50_latency_ms: float
    p95_latency_ms: float
    per_category: dict[str, dict[str, float]]


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) on a non-empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _chunk_is_relevant(doc: Document, item: dict[str, Any]) -> bool:
    """Check whether a retrieved chunk matches the expected document/page or required facts."""
    meta = doc.metadata or {}
    filename = meta.get("filename")
    page_num = meta.get("page_number")
    content_lower = doc.page_content.lower()

    fact_hits = sum(
        1 for fact in item.get("required_facts", []) if fact.lower() in content_lower
    )
    if filename == item.get("expected_doc") and page_num == item.get("expected_page"):
        return fact_hits >= 1
    return fact_hits >= max(1, math.ceil(len(item.get("required_facts", [])) * 0.5))


def compute_context_precision(retrieved_docs: list[Document], item: dict[str, Any]) -> float:
    """Compute Average Precision@K over the retrieved chunks."""
    if not retrieved_docs:
        return 0.0
    relevant_flags = [_chunk_is_relevant(doc, item) for doc in retrieved_docs]
    precisions: list[float] = []
    hits = 0
    for rank_idx, is_rel in enumerate(relevant_flags, start=1):
        if is_rel:
            hits += 1
            precisions.append(hits / rank_idx)
    return sum(precisions) / len(precisions) if precisions else 0.0


def compute_context_recall(retrieved_docs: list[Document], item: dict[str, Any]) -> float:
    """Compute fraction of required ground-truth facts covered by the retrieved chunks."""
    facts = item.get("required_facts", [])
    if not facts:
        return 1.0
    combined = "\n".join(doc.page_content for doc in retrieved_docs).lower()
    found = sum(1 for fact in facts if fact.lower() in combined)
    return found / len(facts)


def synthesize_extractive_answer(question: str, retrieved_docs: list[Document]) -> str:
    """Synthesize a grounded extractive answer from retrieved chunks for offline evaluation."""
    if not retrieved_docs:
        return "No relevant context was retrieved."
    query_tokens = set(tokenize_for_bm25(question))
    scored_sentences: list[tuple[int, int, str]] = []

    for idx, doc in enumerate(retrieved_docs, start=1):
        for sent in _SENTENCE_SPLIT_RE.split(doc.page_content.strip()):
            clean = sent.strip().replace("\n", " ")
            if not clean:
                continue
            sent_tokens = set(tokenize_for_bm25(clean))
            overlap = len(query_tokens & sent_tokens)
            scored_sentences.append((overlap, -idx, f"{clean} [{idx}]"))

    scored_sentences.sort(key=lambda t: (t[0], t[1]), reverse=True)
    selected = [text for _, _, text in scored_sentences[:3]]
    return " ".join(selected) if selected else retrieved_docs[0].page_content[:300]


def compute_local_faithfulness(answer: str, retrieved_docs: list[Document]) -> float:
    """Measure fraction of non-trivial answer tokens grounded in the retrieved context."""
    context_tokens = set(tokenize_for_bm25(" ".join(d.page_content for d in retrieved_docs)))
    answer_tokens = [t for t in tokenize_for_bm25(answer) if len(t) > 2]
    if not answer_tokens or not context_tokens:
        return 0.0
    grounded = sum(1 for tok in answer_tokens if tok in context_tokens)
    return grounded / len(answer_tokens)


def compute_local_answer_relevance(
    question: str,
    answer: str,
    ground_truth: str,
    required_facts: list[str],
) -> float:
    """Measure answer relevance via required-fact coverage + question/ground-truth overlap."""
    answer_lower = answer.lower()
    fact_score = (
        sum(1 for f in required_facts if f.lower() in answer_lower) / len(required_facts)
        if required_facts
        else 1.0
    )
    ref_tokens = set(tokenize_for_bm25(f"{question} {ground_truth}"))
    ans_tokens = set(tokenize_for_bm25(answer))
    token_recall = len(ref_tokens & ans_tokens) / max(len(ref_tokens), 1)
    return 0.7 * fact_score + 0.3 * token_recall


async def _llm_judge_scores(
    judge_llm: BaseChatModel,
    *,
    question: str,
    ground_truth: str,
    answer: str,
    retrieved_docs: list[Document],
) -> dict[str, float]:
    """Ask an LLM judge for 0..1 RAGAS-aligned scores in strict JSON."""
    context_text = "\n\n".join(
        f"[{idx}] {d.page_content}" for idx, d in enumerate(retrieved_docs, start=1)
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an impartial RAG evaluator. Score the system output from 0.0 to 1.0 "
                "for four metrics and return ONLY valid JSON with keys: "
                "context_precision, context_recall, faithfulness, answer_relevance.",
            ),
            (
                "human",
                "Question: {question}\n"
                "Ground Truth: {ground_truth}\n"
                "Retrieved Context:\n{context}\n\n"
                "Generated Answer: {answer}",
            ),
        ]
    )
    chain = prompt | judge_llm | StrOutputParser()
    raw = await chain.ainvoke(
        {
            "question": question,
            "ground_truth": ground_truth,
            "context": context_text,
            "answer": answer,
        }
    )
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"Judge did not return JSON: {raw}")
    parsed = json.loads(match.group(0))
    return {
        key: max(0.0, min(1.0, float(parsed[key])))
        for key in ("context_precision", "context_recall", "faithfulness", "answer_relevance")
    }


def _generate_with_llm(llm: BaseChatModel, question: str, docs: list[Document]) -> str:
    context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, start=1))
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer concisely using ONLY the numbered sources and cite inline as [1], [2].",
            ),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question, "context": context})


def _summarize(name: str, results: list[QueryEvalResult]) -> PipelineSummary:
    n = max(len(results), 1)
    latencies = [r.latency_ms for r in results]

    categories: dict[str, list[QueryEvalResult]] = {}
    for res in results:
        categories.setdefault(res.category, []).append(res)

    per_category = {
        cat: {
            "count": float(len(items)),
            "context_precision": sum(i.context_precision for i in items) / len(items),
            "context_recall": sum(i.context_recall for i in items) / len(items),
            "faithfulness": sum(i.faithfulness for i in items) / len(items),
            "answer_relevance": sum(i.answer_relevance for i in items) / len(items),
        }
        for cat, items in sorted(categories.items())
    }

    return PipelineSummary(
        name=name,
        context_precision=sum(r.context_precision for r in results) / n,
        context_recall=sum(r.context_recall for r in results) / n,
        faithfulness=sum(r.faithfulness for r in results) / n,
        answer_relevance=sum(r.answer_relevance for r in results) / n,
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        per_category=per_category,
    )


def format_markdown_report(
    summaries: list[PipelineSummary],
    *,
    dataset_size: int,
    judge_mode: str,
    reranker_mode: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Render a clean, README-ready Markdown benchmark report."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# TraceRAG Retrieval & Generation Benchmark Results",
        "",
        f"- **Evaluated**: {timestamp}",
        f"- **Dataset**: `eval/golden_dataset.json` ({dataset_size} technical & cybersecurity Q&A pairs across 3 PDFs)",
        f"- **Evaluator Mode**: `{judge_mode}` | **Reranker**: `{reranker_mode}` | **Chunking**: `size={chunk_size}, overlap={chunk_overlap}`",
        "",
        "## Baseline Vector Search vs. Hybrid Search + Reranking",
        "",
        "| Pipeline | Context Precision | Context Recall | Faithfulness | Answer Relevance | Latency p50 (ms) | Latency p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in summaries:
        lines.append(
            f"| **{s.name}** | {s.context_precision:.3f} | {s.context_recall:.3f} | "
            f"{s.faithfulness:.3f} | {s.answer_relevance:.3f} | "
            f"{s.p50_latency_ms:.2f} | {s.p95_latency_ms:.2f} |"
        )

    if len(summaries) == 2:
        base, hybrid = summaries[0], summaries[1]
        lines.extend(
            [
                "",
                "### Relative Delta (Hybrid + Reranking vs. Baseline Vector Search)",
                "",
                f"- **Context Precision**: `{hybrid.context_precision - base.context_precision:+.3f}`",
                f"- **Context Recall**: `{hybrid.context_recall - base.context_recall:+.3f}`",
                f"- **Faithfulness**: `{hybrid.faithfulness - base.faithfulness:+.3f}`",
                f"- **Answer Relevance**: `{hybrid.answer_relevance - base.answer_relevance:+.3f}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Breakdown by Question Category",
            "",
            "| Pipeline | Category | Count | Context Precision | Context Recall | Faithfulness | Answer Relevance |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in summaries:
        for cat, stats in s.per_category.items():
            lines.append(
                f"| {s.name} | `{cat}` | {int(stats['count'])} | "
                f"{stats['context_precision']:.3f} | {stats['context_recall']:.3f} | "
                f"{stats['faithfulness']:.3f} | {stats['answer_relevance']:.3f} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    dataset_path: Path,
    docs_dir: Path,
    output_path: Path,
    judge_mode: Literal["local", "llm"] = "local",
    reranker_mode: Literal["flashrank", "lexical"] = "lexical",
    compare: bool = True,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
    settings: Optional[Settings] = None,
) -> list[PipelineSummary]:
    """Index the sample PDFs, evaluate pipelines, and write `BENCHMARK_RESULTS.md`."""
    active_settings = settings or get_settings()
    if not docs_dir.exists() or not list(docs_dir.glob("*.pdf")):
        build_sample_docs(docs_dir)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    temp_dir = Path(tempfile.mkdtemp(prefix="tracerag_eval_"))

    try:
        if judge_mode == "llm":
            embeddings = LLMFactory.create_embeddings(active_settings)
            llm = LLMFactory.create_llm(active_settings)
        else:
            embeddings = HashNgramEmbeddings()
            llm = None

        client = chromadb.PersistentClient(
            path=str(temp_dir / "chroma_db"),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        vector_store = VectorStoreService(
            embeddings=embeddings,
            persist_directory=temp_dir / "chroma_db",
            default_k=active_settings.retriever_k,
            client=client,
        )
        processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        workspace = "benchmark"

        for pdf_path in sorted(docs_dir.glob("*.pdf")):
            file_hash = compute_sha256_file(pdf_path)
            processed = processor.load_and_split_pdf(
                pdf_path,
                pdf_path.name,
                file_hash,
                owner_id="eval_runner",
                access_level="public",
            )
            vector_store.add_documents(workspace, processed.chunks, file_hash)

        hybrid_retriever = HybridRetrieverService(
            vector_store=vector_store,
            dense_weight=active_settings.hybrid_dense_weight,
            sparse_weight=active_settings.hybrid_sparse_weight,
            candidate_k=active_settings.retriever_k,
        )
        reranker = RerankerService(
            enabled=True,
            provider=reranker_mode,
            flashrank_model=active_settings.flashrank_model,
            top_n=active_settings.rerank_top_n,
        )

        def eval_pipeline(name: str, use_hybrid: bool) -> PipelineSummary:
            results: list[QueryEvalResult] = []
            baseline_retriever = vector_store.get_retriever(
                workspace=workspace, top_k=active_settings.rerank_top_n
            )

            for item in dataset:
                question = item["question"]
                t0 = time.perf_counter()
                if use_hybrid:
                    candidates = hybrid_retriever.retrieve(question, workspace=workspace)
                    docs = reranker.rerank(question, candidates)
                else:
                    docs = baseline_retriever.invoke(question)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                if llm is not None:
                    import asyncio

                    answer = _generate_with_llm(llm, question, docs)
                    scores = asyncio.run(
                        _llm_judge_scores(
                            llm,
                            question=question,
                            ground_truth=item["ground_truth"],
                            answer=answer,
                            retrieved_docs=docs,
                        )
                    )
                    ctx_prec = scores["context_precision"]
                    ctx_rec = scores["context_recall"]
                    faith = scores["faithfulness"]
                    rel = scores["answer_relevance"]
                else:
                    answer = synthesize_extractive_answer(question, docs)
                    ctx_prec = compute_context_precision(docs, item)
                    ctx_rec = compute_context_recall(docs, item)
                    faith = compute_local_faithfulness(answer, docs)
                    rel = compute_local_answer_relevance(
                        question,
                        answer,
                        item["ground_truth"],
                        item.get("required_facts", []),
                    )

                results.append(
                    QueryEvalResult(
                        eval_id=item["id"],
                        category=item["category"],
                        context_precision=ctx_prec,
                        context_recall=ctx_rec,
                        faithfulness=faith,
                        answer_relevance=rel,
                        latency_ms=latency_ms,
                    )
                )

            return _summarize(name, results)

        summaries: list[PipelineSummary] = []
        if compare:
            summaries.append(eval_pipeline("Baseline Vector Search", use_hybrid=False))
        summaries.append(eval_pipeline("Hybrid Search + Reranking", use_hybrid=True))

        report = format_markdown_report(
            summaries,
            dataset_size=len(dataset),
            judge_mode=judge_mode,
            reranker_mode=reranker_mode,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
        return summaries
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> None:
    eval_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run TraceRAG quantitative evaluation benchmark.")
    parser.add_argument("--dataset", type=Path, default=eval_dir / "golden_dataset.json")
    parser.add_argument("--docs-dir", type=Path, default=eval_dir / "sample_docs")
    parser.add_argument("--output", type=Path, default=eval_dir / "BENCHMARK_RESULTS.md")
    parser.add_argument("--judge", choices=["local", "llm"], default="local")
    parser.add_argument("--reranker", choices=["flashrank", "lexical"], default="lexical")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    args = parser.parse_args()

    summaries = run_benchmark(
        dataset_path=args.dataset,
        docs_dir=args.docs_dir,
        output_path=args.output,
        judge_mode=args.judge,
        reranker_mode=args.reranker,
        compare=not args.no_compare,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    for summary in summaries:
        print(
            f"{summary.name}: P={summary.context_precision:.3f} R={summary.context_recall:.3f} "
            f"Faith={summary.faithfulness:.3f} Rel={summary.answer_relevance:.3f} "
            f"p50={summary.p50_latency_ms:.2f}ms p95={summary.p95_latency_ms:.2f}ms"
        )
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
