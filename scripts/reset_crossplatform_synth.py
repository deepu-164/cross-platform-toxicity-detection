#!/usr/bin/env python3
"""
reset_crossplatform_synth.py

Utility to reset the synthetic cross-platform dataset:

- Deletes (or truncates) data/synthetic_users.jsonl
- Resets data/synthetic_index.json with empty message hashes and next_idx = 1

Use this when you want to start fresh with a brand new synthetic dataset.
"""

import json
from pathlib import Path


DATA_FILE = Path("data/synthetic_users.jsonl")
INDEX_FILE = Path("data/synthetic_index.json")


def reset_dataset():
    # Remove or truncate dataset file
    if DATA_FILE.exists():
        DATA_FILE.unlink()  # delete file
        print(f"[RESET] Deleted dataset file: {DATA_FILE}")
    else:
        print(f"[RESET] Dataset file does not exist: {DATA_FILE}")

    # Reset index file
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "message_hashes": [],
        "next_idx": 1,
    }
    with INDEX_FILE.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)

    print(f"[RESET] Index file reset: {INDEX_FILE}")
    print("[RESET] Synthetic cross-platform dataset has been reset.")


if __name__ == "__main__":
    confirm = input(
        "This will DELETE synthetic_users.jsonl and reset synthetic_index.json. Type 'YES' to continue: "
    ).strip()
    if confirm == "YES":
        reset_dataset()
    else:
        print("Aborted.")
