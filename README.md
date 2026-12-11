# Image-to-Text RAG Assistant

A complete, modular, 8-step **Image-to-Text Retrieval-Augmented Generation (RAG)** pipeline built in Python. It performs real OCR on scanned PDFs and page images, cleans OCR noise, applies semantic chunking, embeds chunks with `all-MiniLM-L6-v2`, indexes them in ChromaDB, retrieves Top-3 chunks via Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion), generates grounded cited answers with refusal support, and evaluates the pipeline against a Naive RAG baseline.

---

## Project Structure

```text
project_test_prep/
├── main.py                              # Main executable CLI running Steps 1–8
├── requirements.txt                     # Python dependencies
├── README.md                            # Setup & usage instructions
├── golden_test_set.csv                  # Evaluation dataset (answerable + refusal questions)
├── results.csv                          # Generated evaluation results (Naive vs Pipeline)
├── terminal_output.txt                  # Actual captured terminal output from a fresh run
├── data/
│   ├── input/                           # Drop your own scanned PDF or page images here
│   └── sample/
│       ├── generate_sample_pdf.py       # Generates a realistic 6-page scanned (image-only) PDF
│       ├── novatech_handbook_scanned.pdf
│       └── sample_page_01.png
└── src/
    ├── config.py                        # Centralized configuration & hyperparameters
    ├── step1_ocr.py                     # Step 1: Load & Extract (OCR with page preservation)
    ├── step2_clean.py                   # Step 2: Clean (headers/footers/page nums/duplicates)
    ├── step3_chunk.py                   # Step 3: Semantic Chunking (sentence embedding cosine sim)
    ├── step4_embed.py                   # Step 4: Embed (Sentence Transformers all-MiniLM-L6-v2)
    ├── step5_vectorstore.py             # Step 5: Vector Store (ChromaDB persistent cosine index)
    ├── step6_retrieve.py                # Step 6: Hybrid Search (BM25 + Dense + RRF, Top K=3)
    ├── step7_generate.py                # Step 7: Grounded LLM Generation + Citations + Refusal
    ├── step8_evaluate.py                # Step 8: Evaluation (Naive RAG vs Required Pipeline)
    └── native/
        └── macos_vision_ocr.m           # Native macOS Vision + PDFKit OCR helper
```

---

## Setup Instructions

1. **Install Python dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. **OCR Backend**:
   - **macOS (default, zero extra installs):** Automatically compiles and uses Apple's native Vision framework (`VNRecognizeTextRequest` + `PDFKit`) via `clang`.
   - **Linux / Windows (optional):** Install Tesseract + Poppler and `pip install pytesseract pdf2image`, then pass `--ocr-backend tesseract`.
3. **LLM Backend**:
   - **Local (default, zero API keys):** Uses `google/flan-t5-base` via HuggingFace `transformers`.
   - **Optional Cloud LLMs:** Set `LLM_PROVIDER=openai` (with `OPENAI_API_KEY`) or `LLM_PROVIDER=gemini` (with `GEMINI_API_KEY`).

---

## Running the Pipeline

### 1. Run from a fresh start (using the built-in scanned PDF)
```bash
python3 main.py --fresh
```

### 2. Run on your own scanned PDF or page images
Either drop your PDF/images into `data/input/` and run `python3 main.py --fresh`, or pass `--input` directly:
```bash
python3 main.py --fresh --input /path/to/your_scanned.pdf
```

### 3. Pass a custom Instructor Question
```bash
python3 main.py --fresh --instructor-question "How many days of sick leave do employees receive?"
```
Or run interactively to type an instructor question live:
```bash
python3 main.py --fresh --interactive
```

---

## Pipeline Steps Implemented

1. **Load & Extract (`src/step1_ocr.py`):** Renders each PDF page to a 200 DPI raster image (or loads page images directly) and runs OCR while preserving 1-indexed page numbers.
2. **Clean (`src/step2_clean.py`):** Applies Unicode NFKC normalization, removes repeated headers/footers across pages, strips standalone page numbers, deduplicates repeated lines/sentences, and normalizes whitespace.
3. **Chunk (`src/step3_chunk.py`):** Splits cleaned text into sentences, embeds them with `all-MiniLM-L6-v2`, and places chunk boundaries where adjacent cosine similarity drops below an adaptive percentile threshold.
4. **Embed (`src/step4_embed.py`):** Encodes chunks into 384-dimensional L2-normalized vectors using `sentence-transformers/all-MiniLM-L6-v2`.
5. **Vector Store (`src/step5_vectorstore.py`):** Persists vectors, chunk text, and page metadata in ChromaDB (`hnsw:space = cosine`).
6. **Retrieve (`src/step6_retrieve.py`):** Runs Okapi BM25 keyword search + ChromaDB dense vector search and combines rankings via Reciprocal Rank Fusion (`RRF k = 60`), returning Top K = 3 chunks.
7. **Generate (`src/step7_generate.py`):** Generates concise answers strictly from the Top-3 retrieved chunks, appends `[Page X]` citations, and refuses questions unsupported by the documents.
8. **Evaluate (`src/step8_evaluate.py`):** Compares **A. Naive RAG** (raw OCR + fixed chunks + plain top-3 dense search) vs **B. Required Pipeline (Steps 1–7)** across Hit Rate @ 3, MRR, Answer Correctness, Faithfulness, and Refusal Rate using `golden_test_set.csv`, saving detailed output to `results.csv`.


<!-- how to use 
--- run: python3 main.py --fresh
or

python3 main.py --fresh --interactive -->
