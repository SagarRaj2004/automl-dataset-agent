import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, r2_score

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import TEST_SIZE, RANDOM_STATE, CV_FOLDS, TFIDF_MAX_FEATURES, COMPARE_ALL_MODELS

MODEL_REGISTRY = {
    "LogisticRegression":     lambda: LogisticRegression(max_iter=1000),
    "RandomForestClassifier": lambda: RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "RandomForestRegressor":  lambda: RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
    "LinearRegression":       lambda: LinearRegression(),
    "SVMClassifier":          lambda: SVC(),
    "XGBoostClassifier":      lambda: XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0)
                                      if XGBOOST_AVAILABLE else RandomForestClassifier(random_state=RANDOM_STATE),
    "XGBoostRegressor":       lambda: XGBRegressor(random_state=RANDOM_STATE, verbosity=0)
                                      if XGBOOST_AVAILABLE else RandomForestRegressor(random_state=RANDOM_STATE),
}

CLASSIFIERS = {"LogisticRegression", "RandomForestClassifier", "XGBoostClassifier", "SVMClassifier"}
REGRESSORS  = {"LinearRegression", "RandomForestRegressor", "XGBoostRegressor"}

SKIP_COLS = ["url", "link", "poster", "image", "photo", "id",
             "email", "phone", "address", "description", "overview"]

SKIP_EXACT = {"id", "uuid", "index", "rowid", "row_id", "record_id"}

def _is_junk_col(col):
    import re
    c = col.lower().strip()
    if c in SKIP_EXACT: return True
    for skip in SKIP_COLS:
        if c == skip or re.match(rf"^{skip}[^a-z]", c): return True
    return False


def _pick_target(df):
    def is_junk(col):
        return _is_junk_col(col)
    for dtype in ["float64", "int64"]:
        cols = [c for c in df.select_dtypes(include=[dtype]).columns if not is_junk(c)]
        if cols:
            return cols[-1]
    clean = [c for c in df.columns if not is_junk(c)]
    return clean[-1] if clean else df.columns[-1]


def _detect_problem_type(y):
    if y.dtype == "object":
        return "classification"
    if pd.api.types.is_float_dtype(y):
        return "regression"
    return "regression" if y.nunique() / len(y) > 0.05 else "classification"


def _process_features(X):
    X_out = pd.DataFrame(index=X.index)
    for col in X.columns:
        if _is_junk_col(col):
            continue
        if X[col].dtype in ["int64", "float64"]:
            X_out[col] = pd.to_numeric(X[col], errors="coerce")
        else:
            avg_len = X[col].astype(str).str.len().mean()
            if avg_len > 25:
                tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)
                mat   = tfidf.fit_transform(X[col].astype(str)).toarray()
                tfidf_df = pd.DataFrame(
                    mat,
                    columns=[f"{col}_tfidf_{i}" for i in range(mat.shape[1])],
                    index=X.index,
                )
                X_out = pd.concat([X_out, tfidf_df], axis=1)
            else:
                le = LabelEncoder()
                X_out[col] = le.fit_transform(X[col].astype(str))
    X_out = X_out.apply(pd.to_numeric, errors="coerce")
    X_out = X_out.replace([np.inf, -np.inf], np.nan).fillna(0)
    return X_out


def _fix_model_for_problem(model_name, problem_type):
    if problem_type == "regression" and model_name in CLASSIFIERS:
        return "XGBoostRegressor" if XGBOOST_AVAILABLE else "RandomForestRegressor"
    if problem_type == "classification" and model_name in REGRESSORS:
        return "XGBoostClassifier" if XGBOOST_AVAILABLE else "RandomForestClassifier"
    return model_name


def _get_feature_importance(model, feature_names, top_n=10):
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    if importances is None or len(importances) != len(feature_names):
        return []
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    return pairs[:top_n]


def run_experiment(file_path, recommended_model=None, llm_reason=None):
    df = pd.read_csv(file_path).fillna("missing").reset_index(drop=True)
    if df.shape[1] < 2:
        print("Dataset has fewer than 2 columns — skipping.")
        return None

    target_col   = _pick_target(df)
    problem_type = _detect_problem_type(df[target_col])

    print(f"  Target column  : {target_col}")
    print(f"  Problem type   : {problem_type}")
    print(f"  Dataset size   : {df.shape[0]} rows x {df.shape[1]} cols")

    X = df.drop(columns=[target_col])
    y = df[target_col].copy()
    if y.dtype == "object":
        le = LabelEncoder()
        y  = pd.Series(le.fit_transform(y), index=y.index)

    # Feature engineering summary
    skipped   = [c for c in X.columns if _is_junk_col(c)]
    text_cols = [c for c in X.columns if c not in skipped
                 and X[c].dtype not in ["int64","float64"]
                 and X[c].astype(str).str.len().mean() > 25]
    cat_cols  = [c for c in X.columns if c not in skipped and c not in text_cols
                 and X[c].dtype not in ["int64","float64"]]
    num_cols  = [c for c in X.columns if c not in skipped
                 and X[c].dtype in ["int64","float64"]]

    print("\n  Feature engineering:")
    if skipped:   print(f"    Skipped (junk) : {skipped}")
    if num_cols:  print(f"    Numeric        : {num_cols}")
    if cat_cols:  print(f"    Label-encoded  : {cat_cols}")
    if text_cols: print(f"    TF-IDF         : {text_cols}")

    X_processed   = _process_features(X)
    feature_names = X_processed.columns.tolist()
    scaler        = StandardScaler()
    X_scaled      = scaler.fit_transform(X_processed)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    scoring    = "accuracy" if problem_type == "classification" else "r2"
    valid_pool = ([m for m in MODEL_REGISTRY if m in CLASSIFIERS]
                  if problem_type == "classification"
                  else [m for m in MODEL_REGISTRY if m in REGRESSORS])

    leaderboard = []

    if COMPARE_ALL_MODELS:
        print(f"\n  Model comparison ({CV_FOLDS}-fold CV on training set):")
        print(f"  {'Model':<28} {'CV Mean':>10}  {'CV Std':>8}")
        print(f"  {'-'*52}")

        for name in valid_pool:
            try:
                m  = MODEL_REGISTRY[name]()
                cv = cross_val_score(m, X_train, y_train, cv=CV_FOLDS,
                                     scoring=scoring, n_jobs=-1)
                leaderboard.append((name, round(cv.mean(), 4), round(cv.std(), 4)))
                print(f"  {name:<28} {cv.mean():>10.4f}  +/-{cv.std():.4f}")
            except Exception as e:
                print(f"  {name:<28}  FAILED ({e})")

        if not leaderboard:
            print("  All models failed.")
            return None

        leaderboard.sort(key=lambda x: x[1], reverse=True)
        best_name, best_cv_mean, best_cv_std = leaderboard[0]

        llm_fixed = _fix_model_for_problem(recommended_model, problem_type) if recommended_model else None
        llm_rank  = next((i+1 for i,(n,_,_) in enumerate(leaderboard) if n == llm_fixed), None)

        print(f"\n  Best model     : {best_name}  (CV {scoring} = {best_cv_mean:.4f} +/-{best_cv_std:.4f})")
        if llm_fixed:
            if llm_fixed == best_name:
                print(f"  LLM agreed     : {llm_fixed} was also the top pick")
            else:
                print(f"  LLM suggested  : {llm_fixed} (ranked #{llm_rank} out of {len(leaderboard)})")

        final_model_name = best_name
    else:
        final_model_name = _fix_model_for_problem(
            recommended_model or ("XGBoostRegressor" if problem_type=="regression"
                                  else "XGBoostClassifier"),
            problem_type,
        )
        print(f"\n  Using model: {final_model_name}")

    # Final train
    print(f"\n  Training final model on full train split...")
    final_model = MODEL_REGISTRY[final_model_name]()
    final_model.fit(X_train, y_train)
    y_pred = final_model.predict(X_test)

    if problem_type == "classification":
        score, score_type = accuracy_score(y_test, y_pred), "Accuracy"
    else:
        score, score_type = r2_score(y_test, y_pred), "R2 Score"

    top_features = _get_feature_importance(final_model, feature_names)

    # Print results
    print(f"\n  {'─'*48}")
    print(f"  {'EXPERIMENT RESULTS':^48}")
    print(f"  {'─'*48}")
    print(f"  Target       : {target_col}  ({problem_type})")
    print(f"  Best model   : {final_model_name}")
    print(f"  {score_type:<13}: {round(score, 4)}")
    if COMPARE_ALL_MODELS and leaderboard:
        print(f"  CV Score     : {best_cv_mean:.4f} +/-{best_cv_std:.4f}")
    if llm_reason:
        print(f"  LLM reason   : {llm_reason}")

    if top_features:
        max_imp = top_features[0][1] if top_features else 1
        print(f"\n  Top Features (importance):")
        for feat, imp in top_features:
            bar = "=" * int((imp / max_imp) * 30)
            print(f"    {feat[:30]:<30}  {imp:.4f}  [{bar}]")

    print(f"  {'─'*48}")

    # Save to DB
    from database.db_manager import save_experiment, save_model_comparison
    if COMPARE_ALL_MODELS and leaderboard:
        save_model_comparison(file_path, target_col, problem_type, leaderboard)
    save_experiment(
        dataset_path  = file_path,
        target_column = target_col,
        problem_type  = problem_type,
        model_name    = final_model_name,
        score         = round(score, 4),
        score_type    = score_type,
        llm_model     = recommended_model,
        llm_reason    = llm_reason,
    )

    return {
        "target_column": target_col,
        "problem_type":  problem_type,
        "model_name":    final_model_name,
        "score":         round(score, 4),
        "score_type":    score_type,
        "leaderboard":   leaderboard,
        "top_features":  top_features,
    }