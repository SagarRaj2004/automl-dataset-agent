"""
Run this once to populate the dataset registry from HuggingFace.
Usage: python discover_datasets.py
"""
import requests
from database.db_manager import create_database, insert_dataset
from config import HF_DATASET_LIMIT


def discover_and_save():
    create_database()
    print(f"Fetching top {HF_DATASET_LIMIT} datasets from HuggingFace...\n")
    resp = requests.get(
        "https://huggingface.co/api/datasets",
        params={"limit": HF_DATASET_LIMIT, "sort": "downloads", "direction": -1},
        timeout=30,
    )
    resp.raise_for_status()
    datasets = resp.json()

    for ds in datasets:
        name      = ds["id"]
        downloads = ds.get("downloads", 0)
        tags      = ",".join(ds.get("tags", []))
        insert_dataset(name, downloads, tags)
        print(f"  Saved: {name}  (downloads: {downloads})")

    print(f"\nDone. {len(datasets)} datasets saved.")


if __name__ == "__main__":
    discover_and_save()
