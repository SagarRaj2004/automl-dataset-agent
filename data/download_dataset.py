import os
import requests
import pandas as pd

DATASETS_DIR = os.path.join(os.path.dirname(__file__), "datasets")


def download_dataset(dataset_name: str) -> str | None:
    os.makedirs(DATASETS_DIR, exist_ok=True)

    safe_name = dataset_name.replace("/", "_")
    file_path = os.path.join(DATASETS_DIR, f"{safe_name}.csv")

    if os.path.exists(file_path):
        print(f"  Using cached: {file_path}")
        return file_path

    print(f"  Downloading: {dataset_name}")

    # Strategy 1: HuggingFace datasets-server parquet API
    file_path = _try_datasets_server(dataset_name, file_path)
    if file_path:
        return file_path

    # Strategy 2: direct parquet URL guessing for known dataset structures
    file_path_2 = os.path.join(DATASETS_DIR, f"{safe_name}.csv")
    file_path = _try_direct_parquet(dataset_name, file_path_2)
    if file_path:
        return file_path

    print(f"  All download strategies failed for: {dataset_name}")
    return None


def _try_datasets_server(dataset_name: str, file_path: str) -> str | None:
    try:
        api_url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset_name}"
        resp = requests.get(api_url, timeout=20)
        resp.raise_for_status()
        parquet_files = resp.json().get("parquet_files", [])
        if not parquet_files:
            return None

        train_files = [f for f in parquet_files if f.get("split") == "train"]
        target = train_files[0] if train_files else parquet_files[0]
        df = pd.read_parquet(target["url"])
        df.to_csv(file_path, index=False)
        print(f"  Saved: {file_path}  ({len(df)} rows, {len(df.columns)} cols)")
        return file_path
    except Exception as e:
        print(f"  datasets-server failed: {e}")
        return None


def _try_direct_parquet(dataset_name: str, file_path: str) -> str | None:
    """Try common HuggingFace parquet path patterns directly."""
    owner, repo = (dataset_name.split("/", 1) if "/" in dataset_name
                   else ("datasets", dataset_name))

    url_patterns = [
        f"https://huggingface.co/datasets/{owner}/{repo}/resolve/main/data/train-00000-of-00001.parquet",
        f"https://huggingface.co/datasets/{owner}/{repo}/resolve/main/train.parquet",
        f"https://huggingface.co/datasets/{owner}/{repo}/resolve/main/data/train.parquet",
        f"https://huggingface.co/datasets/{owner}/{repo}/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    ]

    for url in url_patterns:
        try:
            df = pd.read_parquet(url)
            df.to_csv(file_path, index=False)
            print(f"  Saved via direct URL: {file_path}  ({len(df)} rows, {len(df.columns)} cols)")
            return file_path
        except Exception:
            continue

    return None