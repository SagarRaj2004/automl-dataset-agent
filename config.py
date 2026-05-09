"""
Central configuration. Change these to match your environment.
"""

# ── Ollama ─────────────────────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3"
OLLAMA_TIMEOUT = 60          # seconds

# ── HuggingFace ────────────────────────────────────────────────────────────
HF_DATASET_LIMIT = 20        # how many datasets to fetch from HF API

# ── Experiment ─────────────────────────────────────────────────────────────
TEST_SIZE    = 0.2
RANDOM_STATE = 42
CV_FOLDS     = 5             # cross-validation folds for model comparison
TFIDF_MAX_FEATURES = 50

# ── Model comparison ───────────────────────────────────────────────────────
# If True  → compare ALL valid models and pick best (AutoML mode)
# If False → trust LLM recommendation and train only that model
COMPARE_ALL_MODELS = True
