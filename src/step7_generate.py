"""Step 7: Generate — Grounded LLM generation with page citations and refusal.

Uses local HuggingFace `google/flan-t5-base` by default (zero API keys needed),
and optionally supports OpenAI (`LLM_PROVIDER=openai`) or Gemini
(`LLM_PROVIDER=gemini`) if configured via environment variables.

Enforces:
  1. Answers strictly from retrieved Top-3 chunks.
  2. Cites source page numbers (e.g., [Page 2]).
  3. Refuses questions not supported by the documents.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.config import (
    DEFAULT_LOCAL_LLM_MODEL,
    MIN_CONTENT_OVERLAP,
    MIN_RETRIEVAL_DENSE_SCORE,
    REFUSAL_MESSAGE,
)
from src.step6_retrieve import RetrievedChunk, tokenize_for_bm25


@dataclass
class GenerationResult:
    """Structured output of Step 7 generation."""

    question: str
    answer: str
    cited_pages: list[int]
    refused: bool
    provider: str


REFUSAL_PHRASES = (
    "unsupported",
    "unanswerable",
    "cannot answer",
    "can't answer",
    "not mentioned",
    "not provided",
    "not stated",
    "no information",
    "not contain",
    "does not specify",
    "not in the context",
)


class GroundedLLMGenerator:
    """Grounded RAG answer generator with strict citation and refusal behavior."""

    def __init__(
        self,
        provider: str | None = None,
        model_name: str = DEFAULT_LOCAL_LLM_MODEL,
    ) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER", "local")).lower()
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

        if self.provider == "local":
            self._load_local_model()

    def _load_local_model(self) -> None:
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=True
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name, local_files_only=True
            )
        except Exception:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def _call_local_llm(self, prompt: str, max_new_tokens: int = 96) -> str:
        assert self._tokenizer is not None and self._model is not None
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=2,
            early_stopping=True,
        )
        return self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    def _call_openai(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI()
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict RAG assistant. Answer ONLY from the "
                        "provided context, cite [Page X], and respond with "
                        "UNSUPPORTED if the context does not answer the question."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    def _call_gemini(self, prompt: str) -> str:
        from google import genai

        client = genai.Client()
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        resp = client.models.generate_content(model=model, contents=prompt)
        return (resp.text or "").strip()

    def _call_llm(self, prompt: str, max_new_tokens: int = 96) -> str:
        if self.provider == "openai":
            return self._call_openai(prompt)
        if self.provider == "gemini":
            return self._call_gemini(prompt)
        return self._call_local_llm(prompt, max_new_tokens=max_new_tokens)

    @staticmethod
    def _content_overlap(question: str, context: str) -> float:
        q_tokens = set(tokenize_for_bm25(question))
        if not q_tokens:
            return 0.0
        c_tokens = set(tokenize_for_bm25(context))
        return len(q_tokens & c_tokens) / len(q_tokens)

    @staticmethod
    def _is_refusal_text(text: str) -> bool:
        low = text.strip().lower()
        if not low:
            return True
        return any(phrase in low for phrase in REFUSAL_PHRASES)

    @staticmethod
    def _select_supporting_pages(answer: str, chunks: list[RetrievedChunk]) -> list[int]:
        """Identify which retrieved page(s) support the generated answer."""
        if not chunks:
            return []

        # Respect explicit [Page X] citations if LLM already produced them
        explicit = [int(m) for m in re.findall(r"\[Page\s+(\d+)\]", answer, re.IGNORECASE)]
        valid_pages = {c.page_number for c in chunks}
        explicit_valid = [p for p in dict.fromkeys(explicit) if p in valid_pages]
        if explicit_valid:
            return explicit_valid

        ans_tokens = set(tokenize_for_bm25(answer))
        scored_pages: list[tuple[float, int]] = []
        for idx, chunk in enumerate(chunks):
            c_tokens = set(tokenize_for_bm25(chunk.text))
            overlap = len(ans_tokens & c_tokens) / max(len(ans_tokens), 1)
            # Prioritize overlap with the answer and top retrieval rank
            score = overlap + (0.15 if idx == 0 else 0.0)
            scored_pages.append((score, chunk.page_number))

        scored_pages.sort(key=lambda x: x[0], reverse=True)
        best_score, best_page = scored_pages[0]
        pages = [best_page]
        for score, page in scored_pages[1:]:
            if page not in pages and score >= max(0.35, best_score * 0.8):
                pages.append(page)
        return sorted(pages)

    def generate(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        strict_grounding: bool = True,
    ) -> GenerationResult:
        """Generate a grounded answer (with citations) or refuse if unsupported."""
        if not retrieved_chunks:
            return GenerationResult(
                question=question,
                answer=REFUSAL_MESSAGE,
                cited_pages=[],
                refused=True,
                provider=self.provider,
            )

        context_blocks = [
            f"[Page {c.page_number}] {c.text}" for c in retrieved_chunks
        ]
        full_context = "\n\n".join(context_blocks)

        top_dense = max(c.dense_score for c in retrieved_chunks)
        overlap = self._content_overlap(question, full_context)

        if strict_grounding:
            # Gate 1: Retrieval relevance check — refuse if clearly off-topic
            if top_dense < MIN_RETRIEVAL_DENSE_SCORE and overlap < 0.35:
                return GenerationResult(
                    question=question,
                    answer=REFUSAL_MESSAGE,
                    cited_pages=[],
                    refused=True,
                    provider=self.provider,
                )
            if top_dense < 0.42 and overlap < MIN_CONTENT_OVERLAP:
                return GenerationResult(
                    question=question,
                    answer=REFUSAL_MESSAGE,
                    cited_pages=[],
                    refused=True,
                    provider=self.provider,
                )

            # Gate 2: LLM supportability check (only needed for compact local models)
            if self.provider == "local":
                support_prompt = (
                    "Read the context carefully. Does the context explicitly contain "
                    "the answer to the question? Answer only 'yes' or 'no'.\n\n"
                    f"Context:\n{full_context}\n\n"
                    f"Question: {question}\n"
                    "Answer (yes or no):"
                )
                verdict = self._call_llm(support_prompt, max_new_tokens=8).strip().lower()
                if verdict.startswith("no"):
                    return GenerationResult(
                        question=question,
                        answer=REFUSAL_MESSAGE,
                        cited_pages=[],
                        refused=True,
                        provider=self.provider,
                    )

        # Answer generation strictly from retrieved context
        if strict_grounding:
            qa_prompt = (
                "Answer the question using ONLY the context below. "
                "Be concise and accurate. If the context does not contain the "
                "answer, respond with UNSUPPORTED.\n\n"
                f"Context:\n{full_context}\n\n"
                f"Question: {question}\n"
                "Answer:"
            )
        else:
            # Naive RAG prompt (used only for System A baseline in Step 8)
            qa_prompt = (
                "Answer the question based on the context below.\n\n"
                f"Context:\n{full_context}\n\n"
                f"Question: {question}\n"
                "Answer:"
            )

        raw_answer = self._call_llm(qa_prompt, max_new_tokens=96).strip()

        if strict_grounding and self._is_refusal_text(raw_answer):
            return GenerationResult(
                question=question,
                answer=REFUSAL_MESSAGE,
                cited_pages=[],
                refused=True,
                provider=self.provider,
            )

        # Ensure clean citation formatting
        cited_pages = self._select_supporting_pages(raw_answer, retrieved_chunks)
        answer_clean = re.sub(r"\s*\[Page\s+\d+\]", "", raw_answer).strip()
        if answer_clean and answer_clean[-1] not in ".!?":
            answer_clean += "."

        citation_str = " ".join(f"[Page {p}]" for p in cited_pages)
        final_answer = f"{answer_clean} {citation_str}".strip() if citation_str else answer_clean

        return GenerationResult(
            question=question,
            answer=final_answer,
            cited_pages=cited_pages,
            refused=False,
            provider=self.provider,
        )
