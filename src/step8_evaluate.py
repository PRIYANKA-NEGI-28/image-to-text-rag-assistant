"""Step 8: Evaluate — Compare Naive RAG (A) vs Required Pipeline (B).

Computes and reports:
  - Hit Rate @ 3
  - MRR (Mean Reciprocal Rank)
  - Answer Correctness
  - Faithfulness
  - Refusal Rate

Reads `golden_test_set.csv` and writes per-question & summary results to `results.csv`.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import GOLDEN_TEST_SET_PATH, RESULTS_CSV_PATH, TOP_K
from src.step4_embed import EmbeddingModel
from src.step6_retrieve import (
    DenseOnlyRetriever,
    HybridRetriever,
    RetrievedChunk,
    tokenize_for_bm25,
)
from src.step7_generate import GroundedLLMGenerator


@dataclass
class GoldenItem:
    item_id: str
    question: str
    reference_answer: str
    expected_page: int | None
    should_refuse: bool


@dataclass
class SystemSummary:
    system_name: str
    hit_rate_at_3: float
    mrr: float
    answer_correctness: float
    faithfulness: float
    refusal_rate: float


def load_golden_test_set(csv_path: Path = GOLDEN_TEST_SET_PATH) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            should_refuse = str(row.get("should_refuse", "")).strip().lower() in {
                "true", "1", "yes"
            }
            page_raw = str(row.get("expected_page", "")).strip()
            expected_page = int(page_raw) if page_raw.isdigit() else None
            items.append(
                GoldenItem(
                    item_id=str(row["id"]).strip(),
                    question=str(row["question"]).strip(),
                    reference_answer=str(row["reference_answer"]).strip(),
                    expected_page=expected_page,
                    should_refuse=should_refuse,
                )
            )
    return items


def _strip_citations(text: str) -> str:
    return re.sub(r"\s*\[Page\s+\d+\]", "", text, flags=re.IGNORECASE).strip()


def _token_f1(pred: str, ref: str) -> float:
    p_toks = tokenize_for_bm25(_strip_citations(pred))
    r_toks = tokenize_for_bm25(ref)
    if not p_toks or not r_toks:
        return 0.0
    p_set, r_set = set(p_toks), set(r_toks)
    common = len(p_set & r_set)
    if common == 0:
        return 0.0
    prec = common / len(p_set)
    rec = common / len(r_set)
    return 2.0 * prec * rec / (prec + rec)


def _compute_answer_correctness(
    pred: str,
    ref: str,
    refused: bool,
    embedder: EmbeddingModel,
) -> float:
    if refused:
        return 0.0
    clean_pred = _strip_citations(pred)
    if not clean_pred:
        return 0.0
    vecs = embedder.embed_texts([clean_pred, ref])
    cos_sim = max(0.0, float(np.dot(vecs[0], vecs[1])))
    f1 = _token_f1(clean_pred, ref)
    return round(0.6 * cos_sim + 0.4 * f1, 4)


def _compute_faithfulness(
    pred: str,
    chunks: list[RetrievedChunk],
    refused: bool,
    should_refuse: bool,
    embedder: EmbeddingModel,
) -> float:
    if should_refuse:
        # Refusing an unsupported question is faithful; hallucinating is unfaithful
        return 1.0 if refused else 0.0
    if refused:
        return 1.0

    clean_pred = _strip_citations(pred)
    if not clean_pred or not chunks:
        return 0.0

    context_text = " ".join(c.text for c in chunks)
    pred_tokens = set(tokenize_for_bm25(clean_pred))
    ctx_tokens = set(tokenize_for_bm25(context_text))
    if not pred_tokens:
        return 0.0

    token_grounding = len(pred_tokens & ctx_tokens) / len(pred_tokens)
    vecs = embedder.embed_texts([clean_pred] + [c.text for c in chunks])
    max_cos = max(0.0, max(float(np.dot(vecs[0], vecs[i])) for i in range(1, len(vecs))))
    return round(0.5 * token_grounding + 0.5 * max_cos, 4)


def _evaluate_single_system(
    system_name: str,
    retriever: DenseOnlyRetriever | HybridRetriever,
    generator: GroundedLLMGenerator,
    embedder: EmbeddingModel,
    golden_items: list[GoldenItem],
    strict_grounding: bool,
) -> tuple[SystemSummary, list[dict]]:
    rows: list[dict] = []

    hits: list[float] = []
    mrrs: list[float] = []
    correctness_scores: list[float] = []
    faithfulness_scores: list[float] = []
    refusal_hits: list[float] = []

    for item in golden_items:
        retrieved = retriever.retrieve(item.question, top_k=TOP_K)
        retrieved_pages = [c.page_number for c in retrieved]

        gen = generator.generate(
            question=item.question,
            retrieved_chunks=retrieved,
            strict_grounding=strict_grounding,
        )

        # Retrieval metrics (evaluated on answerable questions with expected_page)
        hit = ""
        rr = ""
        if not item.should_refuse and item.expected_page is not None:
            if item.expected_page in retrieved_pages:
                rank = retrieved_pages.index(item.expected_page) + 1
                hit_val = 1.0
                rr_val = 1.0 / rank
            else:
                hit_val = 0.0
                rr_val = 0.0
            hits.append(hit_val)
            mrrs.append(rr_val)
            hit = f"{hit_val:.2f}"
            rr = f"{rr_val:.4f}"

        # Answer Correctness (answerable questions)
        corr_str = ""
        if not item.should_refuse:
            corr_val = _compute_answer_correctness(
                pred=gen.answer,
                ref=item.reference_answer,
                refused=gen.refused,
                embedder=embedder,
            )
            correctness_scores.append(corr_val)
            corr_str = f"{corr_val:.4f}"

        # Faithfulness (all questions)
        faith_val = _compute_faithfulness(
            pred=gen.answer,
            chunks=retrieved,
            refused=gen.refused,
            should_refuse=item.should_refuse,
            embedder=embedder,
        )
        faithfulness_scores.append(faith_val)

        # Refusal Rate (questions requiring refusal)
        refusal_correct = ""
        if item.should_refuse:
            r_val = 1.0 if gen.refused else 0.0
            refusal_hits.append(r_val)
            refusal_correct = f"{r_val:.2f}"

        rows.append(
            {
                "system": system_name,
                "id": item.item_id,
                "question": item.question,
                "should_refuse": item.should_refuse,
                "expected_page": item.expected_page if item.expected_page is not None else "",
                "retrieved_pages": "|".join(str(p) for p in retrieved_pages),
                "refused": gen.refused,
                "generated_answer": gen.answer,
                "reference_answer": item.reference_answer,
                "hit_at_3": hit,
                "reciprocal_rank": rr,
                "answer_correctness": corr_str,
                "faithfulness": f"{faith_val:.4f}",
                "refusal_correct": refusal_correct,
            }
        )

    summary = SystemSummary(
        system_name=system_name,
        hit_rate_at_3=round(float(np.mean(hits)) if hits else 0.0, 4),
        mrr=round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
        answer_correctness=round(
            float(np.mean(correctness_scores)) if correctness_scores else 0.0, 4
        ),
        faithfulness=round(
            float(np.mean(faithfulness_scores)) if faithfulness_scores else 0.0, 4
        ),
        refusal_rate=round(
            float(np.mean(refusal_hits)) if refusal_hits else 0.0, 4
        ),
    )
    return summary, rows


def run_evaluation(
    naive_retriever: DenseOnlyRetriever,
    pipeline_retriever: HybridRetriever,
    generator: GroundedLLMGenerator,
    embedder: EmbeddingModel,
    golden_csv: Path = GOLDEN_TEST_SET_PATH,
    results_csv: Path = RESULTS_CSV_PATH,
) -> tuple[SystemSummary, SystemSummary, list[dict]]:
    """Evaluate System A (Naive RAG) vs System B (Required Pipeline) and save results.csv."""
    golden_items = load_golden_test_set(golden_csv)

    naive_summary, naive_rows = _evaluate_single_system(
        system_name="A_Naive_RAG",
        retriever=naive_retriever,
        generator=generator,
        embedder=embedder,
        golden_items=golden_items,
        strict_grounding=False,
    )

    pipeline_summary, pipeline_rows = _evaluate_single_system(
        system_name="B_Required_Pipeline",
        retriever=pipeline_retriever,
        generator=generator,
        embedder=embedder,
        golden_items=golden_items,
        strict_grounding=True,
    )

    all_rows = naive_rows + pipeline_rows

    # Append summary rows at the bottom of results.csv for quick inspection
    summary_rows = [
        {
            "system": f"SUMMARY_{s.system_name}",
            "id": "SUMMARY",
            "question": "Aggregate Metrics",
            "should_refuse": "",
            "expected_page": "",
            "retrieved_pages": "",
            "refused": "",
            "generated_answer": (
                f"Hit@3={s.hit_rate_at_3:.4f} | MRR={s.mrr:.4f} | "
                f"Correctness={s.answer_correctness:.4f} | "
                f"Faithfulness={s.faithfulness:.4f} | "
                f"RefusalRate={s.refusal_rate:.4f}"
            ),
            "reference_answer": "",
            "hit_at_3": f"{s.hit_rate_at_3:.4f}",
            "reciprocal_rank": f"{s.mrr:.4f}",
            "answer_correctness": f"{s.answer_correctness:.4f}",
            "faithfulness": f"{s.faithfulness:.4f}",
            "refusal_correct": f"{s.refusal_rate:.4f}",
        }
        for s in (naive_summary, pipeline_summary)
    ]

    fieldnames = [
        "system",
        "id",
        "question",
        "should_refuse",
        "expected_page",
        "retrieved_pages",
        "refused",
        "generated_answer",
        "reference_answer",
        "hit_at_3",
        "reciprocal_rank",
        "answer_correctness",
        "faithfulness",
        "refusal_correct",
    ]

    with results_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
        writer.writerows(summary_rows)

    return naive_summary, pipeline_summary, all_rows
