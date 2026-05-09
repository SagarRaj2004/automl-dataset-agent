import re
import sys
import os
import requests
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT

VALID_MODELS = [
    "LogisticRegression",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "LinearRegression",
    "XGBoostClassifier",
    "XGBoostRegressor",
    "SVMClassifier",
]

SKIP = ["url", "link", "poster", "image", "photo", "id", "email", "phone"]


def _get_dataset_info(file_path):
    df = pd.read_csv(file_path)
    n  = len(df)

    float_cols = [c for c in df.select_dtypes("float64").columns if not any(s in c.lower() for s in SKIP)]
    int_cols   = [c for c in df.select_dtypes("int64").columns   if not any(s in c.lower() for s in SKIP)]
    clean_cols = [c for c in df.columns                          if not any(s in c.lower() for s in SKIP)]

    if float_cols:
        target, problem_type = float_cols[-1], "regression"
    elif int_cols:
        target = int_cols[-1]
        problem_type = "regression" if df[target].nunique() / n > 0.05 else "classification"
    else:
        target, problem_type = (clean_cols[-1] if clean_cols else df.columns[-1]), "classification"

    return {
        "columns":      df.columns.tolist(),
        "dtypes":       df.dtypes.astype(str).to_dict(),
        "sample":       df.head(5).to_string(index=False),
        "n_rows":       n,
        "target":       target,
        "problem_type": problem_type,
    }


def _call_ollama(prompt):
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False},
            timeout=OLLAMA_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except Exception as e:
        print(f"  Ollama unavailable: {e}")
        return None


def analyze_with_llm(file_path):
    info = _get_dataset_info(file_path)

    prompt = f"""You are a data science expert helping select the best ML model.

Dataset columns : {info['columns']}
Target column   : {info['target']}
Problem type    : {info['problem_type']}
Row count       : {info['n_rows']}
Column dtypes   : {info['dtypes']}

Sample data:
{info['sample']}

Choose the BEST model from ONLY these options:
- LogisticRegression       : simple binary/multiclass classification
- RandomForestClassifier   : complex classification, mixed feature types
- RandomForestRegressor    : complex regression, mixed feature types
- LinearRegression         : simple linear regression
- XGBoostClassifier        : BEST for large classification with mixed features (>1000 rows)
- XGBoostRegressor         : BEST for large regression with mixed features (>1000 rows)
- SVMClassifier            : small datasets with clear decision boundaries

Rules:
- rows > 1000 + mixed types -> prefer XGBoost
- classifier for classification, regressor for regression only

Respond ONLY in this exact format (no preamble):
recommended_model: <model name>
reason: <one sentence>
"""

    print("  Querying local LLM (Ollama/Llama3)...")
    text = _call_ollama(prompt)

    if text:
        m_match = re.search(r"recommended_model:\s*(\S+)", text, re.IGNORECASE)
        r_match = re.search(r"reason:\s*(.+)",             text, re.IGNORECASE)
        recommended = m_match.group(1).strip() if m_match else None
        reason      = r_match.group(1).strip() if r_match else "N/A"

        if recommended not in VALID_MODELS:
            print(f"  LLM returned unknown model '{recommended}' — using XGBoost default.")
            recommended = None
    else:
        recommended, reason = None, "LLM unavailable — using default"

    if recommended is None:
        recommended = "XGBoostRegressor" if info["problem_type"] == "regression" else "XGBoostClassifier"

    print(f"  LLM recommendation : {recommended}")
    print(f"  Reason             : {reason}")
    return {"recommended_model": recommended, "reason": reason}
