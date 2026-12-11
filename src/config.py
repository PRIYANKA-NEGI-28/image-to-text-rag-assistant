"""Central configuration for the Image-to-Text RAG Assistant."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
SAMPLE_DIR = DATA_DIR / "sample"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
NATIVE_DIR = PROJECT_ROOT / "src" / "native"

GOLDEN_TEST_SET_PATH = PROJECT_ROOT / "golden_test_set.csv"
RESULTS_CSV_PATH = PROJECT_ROOT / "results.csv"
TERMINAL_OUTPUT_PATH = PROJECT_ROOT / "terminal_output.txt"

# Embedding & LLM settings
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_LOCAL_LLM_MODEL = "google/flan-t5-base"

# Retrieval settings
TOP_K = 3
RRF_K = 60
HYBRID_CANDIDATE_POOL = 10

# Semantic chunking settings
SEMANTIC_MIN_SENTENCES = 2
SEMANTIC_MAX_CHARS = 750
SEMANTIC_SIM_PERCENTILE = 35
SEMANTIC_SIM_MIN_THRESHOLD = 0.30
SEMANTIC_SIM_MAX_THRESHOLD = 0.58

# ChromaDB collection names
PIPELINE_COLLECTION_NAME = "rag_semantic_chunks"
NAIVE_COLLECTION_NAME = "naive_fixed_chunks"

# Grounding & refusal thresholds
MIN_RETRIEVAL_DENSE_SCORE = 0.34
MIN_CONTENT_OVERLAP = 0.15
REFUSAL_MESSAGE = (
    "I cannot answer this question because the provided documents do not "
    "contain supporting information."
)
