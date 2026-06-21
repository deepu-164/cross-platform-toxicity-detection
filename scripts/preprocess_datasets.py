#!/usr/bin/env python3
"""
preprocess_datasets.py

Cleans your three datasets using minimal preprocessing and saves:
  dataset/FinalBalancedDataset_clean.csv
  dataset/toxicity_en_clean.csv
  dataset/discord_labeled_clean.csv
"""

import pandas as pd
from pathlib import Path
from preprocess_text import apply_minimal_preprocessing


def preprocess_finalbalanced(in_path: Path, out_path: Path):
    print(f"[FinalBalanced] Loading: {in_path}")
    df = pd.read_csv(in_path, low_memory=False)

    if "tweet" not in df.columns:
        raise ValueError(f"'tweet' column not found in {in_path.name}")

    df = apply_minimal_preprocessing(df, text_col="tweet", min_chars=3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[FinalBalanced] Saved cleaned -> {out_path}, rows={df.shape[0]}")


def preprocess_toxicity_en(in_path: Path, out_path: Path):
    print(f"[toxicity_en] Loading: {in_path}")
    df = pd.read_csv(in_path, low_memory=False)

    if "text" not in df.columns:
        raise ValueError(f"'text' column not found in {in_path.name}")

    df = apply_minimal_preprocessing(df, text_col="text", min_chars=3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[toxicity_en] Saved cleaned -> {out_path}, rows={df.shape[0]}")


def preprocess_discord_labeled(in_path: Path, out_path: Path):
    print(f"[discord_labeled] Loading: {in_path}")
    df = pd.read_csv(in_path, low_memory=False)

    if "text" not in df.columns:
        raise ValueError(f"'text' column not found in {in_path.name}")

    df = apply_minimal_preprocessing(df, text_col="text", min_chars=3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[discord_labeled] Saved cleaned -> {out_path}, rows={df.shape[0]}")


if __name__ == "__main__":
    base = Path("dataset")

    fb_in = base / "FinalBalancedDataset.csv"
    tox_in = base / "toxicity_en.csv"
    dc_in = base / "discord_labeled.csv"

    fb_out = base / "FinalBalancedDataset_clean.csv"
    tox_out = base / "toxicity_en_clean.csv"
    dc_out = base / "discord_labeled_clean.csv"

    preprocess_finalbalanced(fb_in, fb_out)
    preprocess_toxicity_en(tox_in, tox_out)
    preprocess_discord_labeled(dc_in, dc_out)

    print("\n[DONE] All three datasets cleaned successfully.")
