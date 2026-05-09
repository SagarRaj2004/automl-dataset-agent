import sqlite3
import os
import pandas as pd

from database.db_manager import create_database, show_experiments, show_model_comparisons
from data.download_dataset import download_dataset
from data_analysis.analyze_dataset import analyze_dataset
from ml_experiments.run_experiment import run_experiment
from agents.llm_advisor import analyze_with_llm


# Datasets known to be tabular and ML-friendly
KNOWN_TABULAR_DATASETS = [
    "scikit-learn/iris",
    "scikit-learn/wine",
    "scikit-learn/diabetes",
    "scikit-learn/breast_cancer",
    "mstz/titanic",
    "mstz/heart_failure",
    "mstz/adult",
    "nateraw/auto-mpg",
    "datasets/titanic",
]


def _get_candidates_from_db(limit=20):
    from database.db_manager import DB_PATH
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT name, tags FROM datasets ORDER BY downloads DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return rows


def _is_tabular_dataset(name: str, tags: str) -> bool:
    """Filter out image, audio, video, and code datasets."""
    bad_tags = ["image", "audio", "video", "speech", "text-generation",
                "translation", "summarization", "question-answering",
                "token-classification", "object-detection"]
    tags_lower = (tags or "").lower()
    name_lower = name.lower()
    for bad in bad_tags:
        if bad in tags_lower or bad in name_lower:
            return False
    return True


def _auto_discover():
    """Fetch tabular-friendly datasets from HuggingFace and seed DB with known good ones."""
    from database.db_manager import insert_dataset
    import requests

    # Always seed known-good tabular datasets first (highest priority)
    print("  Seeding known tabular datasets...")
    for name in KNOWN_TABULAR_DATASETS:
        insert_dataset(name, downloads=999999, tags="tabular,classification,regression")

    print("  Fetching more datasets from HuggingFace API...")
    try:
        resp = requests.get(
            "https://huggingface.co/api/datasets",
            params={"limit": 50, "sort": "downloads", "direction": -1},
            timeout=15,
        )
        resp.raise_for_status()
        saved = 0
        for ds in resp.json():
            name  = ds["id"]
            tags  = ",".join(ds.get("tags", []))
            if _is_tabular_dataset(name, tags):
                insert_dataset(name, ds.get("downloads", 0), tags)
                saved += 1
        print(f"  Added {saved} tabular datasets from HuggingFace API.")
    except Exception as e:
        print(f"  HuggingFace API fetch failed: {e}")


def _is_usable_csv(file_path: str) -> bool:
    """Check that the downloaded CSV has ≥2 columns and ≥10 rows."""
    try:
        df = pd.read_csv(file_path, nrows=20)
        if df.shape[1] < 2:
            return False
        if df.shape[0] < 10:
            return False
        # Must have at least one numeric column to be useful
        if df.select_dtypes(include=["int64", "float64"]).shape[1] == 0:
            return False
        return True
    except Exception:
        return False


def _find_usable_dataset() -> str | None:
    """Try datasets from DB in priority order until one is usable."""
    # Always try known-good tabular datasets first regardless of DB state
    known_candidates = [(name, "tabular") for name in KNOWN_TABULAR_DATASETS]
    db_candidates = _get_candidates_from_db(limit=30)
    candidates = known_candidates + [(n, t) for n, t in db_candidates if n not in KNOWN_TABULAR_DATASETS]

    for name, tags in candidates:
        if not _is_tabular_dataset(name, tags):
            print(f"  Skipping (non-tabular): {name}")
            continue

        print(f"  Trying: {name}")
        file_path = download_dataset(name)

        if not file_path:
            print(f"  Download failed — trying next.")
            continue

        if not _is_usable_csv(file_path):
            print(f"  Not usable (too few columns/rows or no numeric data) — trying next.")
            # Clean up bad file so it doesn't get cached
            try:
                os.remove(file_path)
            except Exception:
                pass
            continue

        print(f"  Found usable dataset: {name}")
        return file_path

    return None


def _banner():
    print("\n" + "=" * 55)
    print("   AI Dataset Discovery & Experiment Agent")
    print("=" * 55)


def run_agent():
    _banner()
    create_database()

    print("""
  Choose mode:
    1  Auto dataset  — find & download a tabular HuggingFace dataset
    2  Custom CSV    — provide your own CSV file path
    3  Experiments   — show past experiment results
    4  Leaderboard   — show last model comparison leaderboard
""")
    mode = input("  Enter choice (1/2/3/4): ").strip()

    if mode == "3":
        print("\n===== PAST EXPERIMENTS =====")
        show_experiments()
        return

    if mode == "4":
        print("\n===== MODEL COMPARISON LEADERBOARD =====")
        show_model_comparisons()
        return

    if mode == "1":
        candidates = _get_candidates_from_db(limit=1)
        if not candidates:
            _auto_discover()

        print("\n  Searching for a usable tabular dataset...")
        file_path = _find_usable_dataset()

        if not file_path:
            print("\n  Could not find a usable dataset automatically.")
            print("  Tip: Use mode 2 with your own CSV (e.g. Titanic, Iris, any Kaggle dataset).")
            return

    elif mode == "2":
        file_path = input("\n  Enter CSV file path: ").strip().strip('"')
        if not os.path.exists(file_path):
            print(f"  File not found: {file_path}")
            return
        print(f"  Using dataset: {file_path}")

    else:
        print("  Invalid choice.")
        return

    print("\n" + "=" * 55)
    print("  STEP 1 — DATA ANALYSIS")
    print("=" * 55)
    analyze_dataset(file_path)

    print("\n" + "=" * 55)
    print("  STEP 2 — LLM MODEL RECOMMENDATION")
    print("=" * 55)
    llm_result        = analyze_with_llm(file_path)
    recommended_model = llm_result.get("recommended_model")
    llm_reason        = llm_result.get("reason")

    print("\n" + "=" * 55)
    print("  STEP 3 — AUTOML EXPERIMENT")
    print("=" * 55)
    run_experiment(file_path, recommended_model=recommended_model, llm_reason=llm_reason)

    print("\n" + "=" * 55)
    print("  PAST EXPERIMENTS")
    print("=" * 55)
    show_experiments()

    print("\n  Agent finished.\n")


if __name__ == "__main__":
    run_agent()