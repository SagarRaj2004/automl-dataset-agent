# AI Dataset Discovery & Experiment Agent

An AutoML-style agent that automates the full ML pipeline — from HuggingFace dataset discovery through feature engineering, multi-model comparison, and experiment tracking — using a hybrid LLM + rule-based architecture with fully local inference.

---

## Architecture

```
main.py
└── agent.py                              Orchestrator — 4 modes
    ├── data/download_dataset.py          HuggingFace parquet → local CSV
    ├── data_analysis/analyze_dataset.py  Automated EDA
    ├── agents/llm_advisor.py             Ollama/Llama3 model recommendation
    ├── ml_experiments/run_experiment.py  AutoML: compare all models, pick best
    ├── database/db_manager.py            SQLite: experiments + leaderboard
    └── config.py                         All settings in one place
```

---

## Setup

```bash
pip install -r requirements.txt
```

For LLM features, Ollama must be running locally:
```bash
ollama serve
ollama pull llama3
```

---

## Usage

```bash
python main.py
```

| Mode | Action |
|---|---|
| `1` | Auto-select top HuggingFace dataset, download, run full pipeline |
| `2` | Provide your own CSV file path |
| `3` | View past experiment results |
| `4` | View model comparison leaderboard |

> **Note:** Mode 1 auto-discovers datasets if the DB is empty — no manual setup step needed.

---

## What the AutoML pipeline does

1. **EDA** — shape, dtypes, missing values, summary stats
2. **LLM recommendation** — Llama3 (local via Ollama HTTP) reads dataset metadata and suggests a model
3. **Multi-model comparison** — trains ALL valid models using 5-fold CV, ranks by score
4. **Best model selection** — picks the top CV scorer regardless of LLM suggestion
5. **Final training** — retrains winner on full train split, evaluates on held-out test set
6. **Feature importance** — prints ranked feature importances for tree-based models
7. **Experiment tracking** — saves results + full leaderboard to SQLite

---

## Key design decisions

| Decision | Reason |
|---|---|
| Direct HTTP to Ollama | Avoids `ollama` Python package connectivity bugs |
| Hybrid LLM + CV comparison | LLM provides a reasoned suggestion; CV scores are ground truth |
| Auto-discover on empty DB | No manual `discover_datasets.py` step required |
| TF-IDF for long text columns | Handles NLP-heavy datasets without manual preprocessing |
| SQLite for all persistence | Zero extra infrastructure — works offline |
| `config.py` for all settings | Change Ollama URL, CV folds, test size in one place |

---

## Tech stack

Python · pandas · scikit-learn · XGBoost · Ollama + Llama3 · HuggingFace Datasets API · SQLite
