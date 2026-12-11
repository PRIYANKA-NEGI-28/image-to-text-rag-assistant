#!/usr/bin/env python3
"""Main executable entrypoint for the Image-to-Text RAG Assistant.

Runs all 8 required pipeline steps with clearly labelled terminal output blocks:
  Step 1: Load & Extract (OCR on scanned PDFs / page images)
  Step 2: Clean (whitespace, headers, footers, page numbers, duplicates, normalize)
  Step 3: Chunk (Semantic Chunking)
  Step 4: Embed (Sentence Transformers all-MiniLM-L6-v2)
  Step 5: Vector Store (ChromaDB)
  Step 6: Retrieve (Hybrid BM25 + Dense + Reciprocal Rank Fusion, Top K = 3)
  Step 7: Generate (Grounded LLM with page citations + refusal; 3 demo Qs + instructor Q)
  Step 8: Evaluate (Naive RAG vs Required Pipeline on golden_test_set.csv)
"""

from __future__ import annotations

import argparse
import os
import shutil
import warnings
from pathlib import Path

# Suppress noisy tokenizer / transformers warnings for clean terminal output
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

from src.config import (
    CHROMA_DIR,
    GOLDEN_TEST_SET_PATH,
    INPUT_DIR,
    NAIVE_COLLECTION_NAME,
    PIPELINE_COLLECTION_NAME,
    RESULTS_CSV_PATH,
    SAMPLE_DIR,
    TOP_K,
)
from src.step1_ocr import SUPPORTED_EXTENSIONS, load_and_extract
from src.step2_clean import clean_pages
from src.step3_chunk import naive_fixed_chunk_pages, semantic_chunk_pages
from src.step4_embed import EmbeddingModel
from src.step5_vectorstore import ChromaVectorStore
from src.step6_retrieve import DenseOnlyRetriever, HybridRetriever
from src.step7_generate import GroundedLLMGenerator
from src.step8_evaluate import run_evaluation


DEMO_QUESTIONS = [
    "What happens during the Learning step of how AI works?",
    "What is Deep Learning and what example is given for it?",
    "When was the Transformer neural network architecture invented and by whom?",
]

DEFAULT_INSTRUCTOR_QUESTION = (
    "How is AI used in transport according to the guide?"
)


def _banner(step_num: int, title: str) -> None:
    line = "=" * 78
    print(f"\n{line}")
    print(f"STEP {step_num}: {title}")
    print(line)


def _resolve_input_path(user_input: str | None) -> Path:
    if user_input:
        return Path(user_input).expanduser().resolve()

    # Check if the user placed any PDF/images inside data/input/
    if INPUT_DIR.exists():
        user_files = [
            p for p in INPUT_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if user_files:
            return INPUT_DIR

    # Otherwise fall back to the generated sample scanned PDF
    sample_pdf = SAMPLE_DIR / "novatech_handbook_scanned.pdf"
    if not sample_pdf.exists():
        from data.sample.generate_sample_pdf import generate_sample_documents

        sample_pdf, _ = generate_sample_documents(SAMPLE_DIR)
    return sample_pdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Image-to-Text RAG Assistant (8-Step Pipeline)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a scanned PDF, page image, or directory of PDFs/images.",
    )
    parser.add_argument(
        "--ocr-backend",
        type=str,
        choices=["auto", "macos_vision", "tesseract"],
        default="auto",
        help="OCR backend to use (default: auto).",
    )
    parser.add_argument(
        "--golden",
        type=str,
        default=str(GOLDEN_TEST_SET_PATH),
        help="Path to golden_test_set.csv for Step 8 evaluation.",
    )
    parser.add_argument(
        "--instructor-question",
        type=str,
        default=None,
        help="Additional instructor question to answer in Step 7.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt interactively for an additional instructor question in Step 7.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete existing chroma_db/ before running to guarantee a fresh start.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip Step 8 evaluation (useful when testing an ad-hoc PDF without a golden set).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.fresh and CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    input_path = _resolve_input_path(args.input)

    # -------------------------------------------------------------------------
    # STEP 1: LOAD & EXTRACT (OCR)
    # -------------------------------------------------------------------------
    _banner(1, "LOAD & EXTRACT (OCR ON SCANNED PDF / PAGE IMAGES)")
    pages = load_and_extract(input_path, backend=args.ocr_backend)
    print(f"Input Path       : {input_path}")
    print(f"OCR Backend      : {pages[0].ocr_backend if pages else args.ocr_backend}")
    print(f"Total Pages OCRd : {len(pages)}")
    for p in pages:
        preview = " ".join(p.raw_text.splitlines()[:2])[:95]
        print(f"  - [{p.source_file} | Page {p.page_number}] {len(p.raw_text)} chars | Preview: {preview}...")

    # -------------------------------------------------------------------------
    # STEP 2: CLEAN
    # -------------------------------------------------------------------------
    _banner(2, "CLEAN & NORMALIZE OCR TEXT")
    cleaned_pages, clean_stats = clean_pages(pages)
    print(f"Pages Cleaned           : {clean_stats.pages_processed}")
    print(f"Characters (Raw -> Clean): {clean_stats.raw_chars} -> {clean_stats.clean_chars}")
    print(f"Headers/Footers Removed : {clean_stats.headers_footers_removed}")
    print(f"Page Numbers Removed    : {clean_stats.page_numbers_removed}")
    print(f"Duplicate Lines Removed : {clean_stats.duplicates_removed}")
    if cleaned_pages:
        sample_clean = cleaned_pages[0].clean_text.replace("\n", " ")[:180]
        print(f"Cleaned Page 1 Sample   : {sample_clean}...")

    # Initialize Sentence Transformer (all-MiniLM-L6-v2) for Steps 3 & 4
    embedder = EmbeddingModel()

    # -------------------------------------------------------------------------
    # STEP 3: SEMANTIC CHUNKING
    # -------------------------------------------------------------------------
    _banner(3, "SEMANTIC CHUNKING")
    semantic_chunks, chunk_stats = semantic_chunk_pages(cleaned_pages, embedder)
    print(f"Chunking Method          : Sentence-Embedding Cosine Similarity Breakpoints")
    print(f"Total Semantic Chunks    : {chunk_stats['total_chunks']}")
    print(f"Average Chunk Length     : {chunk_stats['avg_chunk_chars']} chars")
    print(f"Avg Adjacent Sent. Sim.  : {chunk_stats['avg_adjacent_similarity']}")
    for c in semantic_chunks[:4]:
        print(f"  - [{c.chunk_id} | Page {c.page_number} | {c.sentence_count} sents] {c.text[:90]}...")
    if len(semantic_chunks) > 4:
        print(f"  ... ({len(semantic_chunks) - 4} more semantic chunks)")

    # -------------------------------------------------------------------------
    # STEP 4: EMBED (Sentence Transformers: all-MiniLM-L6-v2)
    # -------------------------------------------------------------------------
    _banner(4, "EMBED (SENTENCE TRANSFORMERS: all-MiniLM-L6-v2)")
    chunk_embeddings = embedder.embed_texts([c.text for c in semantic_chunks])
    print(f"Embedding Model  : {embedder.model_name}")
    print(f"Embedding Shape  : {chunk_embeddings.shape} (chunks x dimensions)")
    print(f"Vector Norm [0]  : {float((chunk_embeddings[0] ** 2).sum() ** 0.5):.4f} (L2-normalized)")

    # -------------------------------------------------------------------------
    # STEP 5: VECTOR STORE (ChromaDB)
    # -------------------------------------------------------------------------
    _banner(5, "VECTOR STORE (CHROMADB)")
    pipeline_store = ChromaVectorStore(
        persist_dir=CHROMA_DIR,
        collection_name=PIPELINE_COLLECTION_NAME,
    )
    stored_count = pipeline_store.index_chunks(semantic_chunks, chunk_embeddings)
    print(f"ChromaDB Path    : {CHROMA_DIR}")
    print(f"Collection Name  : {PIPELINE_COLLECTION_NAME}")
    print(f"Distance Metric  : cosine")
    print(f"Stored Vectors   : {stored_count}")

    # -------------------------------------------------------------------------
    # STEP 6: HYBRID RETRIEVAL (BM25 + DENSE + RRF, TOP K = 3)
    # -------------------------------------------------------------------------
    _banner(6, "HYBRID RETRIEVAL (BM25 + DENSE + RECIPROCAL RANK FUSION, TOP K=3)")
    hybrid_retriever = HybridRetriever(
        chunks=semantic_chunks,
        embedder=embedder,
        vector_store=pipeline_store,
    )
    sample_query = DEMO_QUESTIONS[0]
    top3 = hybrid_retriever.retrieve(sample_query, top_k=TOP_K)
    print(f"Sample Query : {sample_query}")
    print(f"Returned     : Top {len(top3)} chunks (RRF k=60)")
    for rank, hit in enumerate(top3, start=1):
        print(
            f"  Rank {rank} | Page {hit.page_number} | RRF={hit.rrf_score:.5f} "
            f"| Dense={hit.dense_score:.4f} (r={hit.dense_rank}) "
            f"| BM25={hit.bm25_score:.4f} (r={hit.bm25_rank})"
        )
        print(f"         Text: {hit.text[:110]}...")

    # -------------------------------------------------------------------------
    # STEP 7: GROUNDED GENERATION (3 DEMO QUESTIONS + INSTRUCTOR QUESTION)
    # -------------------------------------------------------------------------
    _banner(7, "GROUNDED GENERATION (LLM + PAGE CITATIONS + REFUSAL)")
    generator = GroundedLLMGenerator()
    print(f"LLM Backend : {generator.provider} ({generator.model_name})\n")

    for idx, q in enumerate(DEMO_QUESTIONS, start=1):
        hits = hybrid_retriever.retrieve(q, top_k=TOP_K)
        result = generator.generate(q, hits, strict_grounding=True)
        print(f"[Demo Q{idx}] {q}")
        print(f"  Retrieved Pages : {[h.page_number for h in hits]}")
        print(f"  Refused         : {result.refused}")
        print(f"  Answer          : {result.answer}\n")

    # Additional Instructor Question
    instructor_q = args.instructor_question
    if args.interactive and not instructor_q:
        try:
            entered = input("Enter an additional instructor question (or press Enter for default): ").strip()
            instructor_q = entered or DEFAULT_INSTRUCTOR_QUESTION
        except EOFError:
            instructor_q = DEFAULT_INSTRUCTOR_QUESTION
    elif not instructor_q:
        instructor_q = DEFAULT_INSTRUCTOR_QUESTION

    inst_hits = hybrid_retriever.retrieve(instructor_q, top_k=TOP_K)
    inst_res = generator.generate(instructor_q, inst_hits, strict_grounding=True)
    print(f"[Instructor Question] {instructor_q}")
    print(f"  Retrieved Pages : {[h.page_number for h in inst_hits]}")
    print(f"  Refused         : {inst_res.refused}")
    print(f"  Answer          : {inst_res.answer}")

    # -------------------------------------------------------------------------
    # STEP 8: EVALUATION (A. NAIVE RAG vs B. REQUIRED PIPELINE)
    # -------------------------------------------------------------------------
    _banner(8, "EVALUATION (A. NAIVE RAG vs B. REQUIRED PIPELINE)")
    golden_path = Path(args.golden).expanduser().resolve()
    if args.skip_eval or not golden_path.exists():
        print("Evaluation skipped (no golden_test_set.csv provided or --skip-eval set).")
        return

    # Build System A (Naive RAG): raw OCR -> fixed-size chunks -> ChromaDB -> plain Top-3 dense search
    naive_chunks = naive_fixed_chunk_pages(pages, chunk_size=450, overlap=50)
    naive_embeddings = embedder.embed_texts([c.text for c in naive_chunks])
    naive_store = ChromaVectorStore(
        persist_dir=CHROMA_DIR,
        collection_name=NAIVE_COLLECTION_NAME,
    )
    naive_store.index_chunks(naive_chunks, naive_embeddings)
    naive_retriever = DenseOnlyRetriever(embedder=embedder, vector_store=naive_store)

    naive_summary, pipe_summary, _ = run_evaluation(
        naive_retriever=naive_retriever,
        pipeline_retriever=hybrid_retriever,
        generator=generator,
        embedder=embedder,
        golden_csv=golden_path,
        results_csv=RESULTS_CSV_PATH,
    )

    print(f"Golden Test Set : {golden_path}")
    print(f"Results Saved To: {RESULTS_CSV_PATH}\n")
    print(f"{'Metric':<22} | {'A. Naive RAG':>14} | {'B. Required Pipeline':>20}")
    print("-" * 64)
    print(f"{'Hit Rate @ 3':<22} | {naive_summary.hit_rate_at_3:>14.4f} | {pipe_summary.hit_rate_at_3:>20.4f}")
    print(f"{'MRR':<22} | {naive_summary.mrr:>14.4f} | {pipe_summary.mrr:>20.4f}")
    print(f"{'Answer Correctness':<22} | {naive_summary.answer_correctness:>14.4f} | {pipe_summary.answer_correctness:>20.4f}")
    print(f"{'Faithfulness':<22} | {naive_summary.faithfulness:>14.4f} | {pipe_summary.faithfulness:>20.4f}")
    print(f"{'Refusal Rate':<22} | {naive_summary.refusal_rate:>14.4f} | {pipe_summary.refusal_rate:>20.4f}")
    print("-" * 64)


if __name__ == "__main__":
    main()
