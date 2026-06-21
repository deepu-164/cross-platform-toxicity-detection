#!/usr/bin/env python3
import pandas as pd
import random
from pathlib import Path

# ---------------- CONFIG ----------------
SOURCE_DATASET = "dataset/FinalBalancedDataset_clean.csv"
OUTPUT_DIR = Path("dataset/synthetic")
USERS_PER_FILE = 50
NUM_FILES = 5   # change if needed

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Possible text column names (REALISTIC)
TEXT_COLUMNS = [
    "text",
    "comment",
    "tweet",
    "content",
    "sentence",
    "message"
]


def detect_text_column(df):
    for col in TEXT_COLUMNS:
        if col in df.columns:
            return col
    return None


def main():
    # --------- LOAD SOURCE DATA ----------
    df = pd.read_csv(SOURCE_DATASET)

    text_col = detect_text_column(df)

    if not text_col:
        raise ValueError(
            f"No valid text column found. Expected one of: {TEXT_COLUMNS}\n"
            f"Available columns: {list(df.columns)}"
        )

    print(f"✅ Using text column → '{text_col}'")

    comments = (
        df[text_col]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )

    if not comments:
        raise ValueError("No valid comments found in dataset")

    print(f"✅ Loaded {len(comments)} comments")

    # --------- GENERATE FILES ----------
    for file_idx in range(1, NUM_FILES + 1):
        rows = []

        for user_id in range(1, USERS_PER_FILE + 1):
            user = f"user_{file_idx}_{user_id}"
            comment = random.choice(comments)

            rows.append({
                "author": user,
                "text": comment   # <-- IMPORTANT: matches analysis script
            })

        out_file = OUTPUT_DIR / f"synthetic_users_{file_idx}.csv"
        pd.DataFrame(rows).to_csv(out_file, index=False)

        print(f"📄 Generated → {out_file}")

    print("\n🎉 Synthetic CSV generation completed successfully!")


if __name__ == "__main__":
    main()
