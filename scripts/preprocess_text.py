#!/usr/bin/env python3
"""
preprocess_text.py

Minimal, *safe* preprocessing for toxicity detection.

What it does:
- Converts to string
- Replaces newlines/tabs with spaces
- Collapses multiple spaces into one
- Strips leading/trailing spaces
- Drops rows with very short text (min_chars)

What it does NOT do:
- Does NOT remove emojis
- Does NOT remove hashtags
- Does NOT remove mentions (@user)
- Does NOT remove punctuation
- Does NOT lowercase (DistilBERT tokenizer handles that)
- Does NOT censor offensive words
"""

import re
import pandas as pd

# Regex: one or more whitespace chars -> single space
_WHITESPACE_RE = re.compile(r"\s+")


def minimal_clean(text: str) -> str:
    """
    Apply minimal, label-safe cleaning to a single text string.
    """
    if text is None:
        return ""

    # ensure string
    s = str(text)

    # replace newlines / tabs with a space
    s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")

    # collapse multiple spaces into single space
    s = _WHITESPACE_RE.sub(" ", s)

    # strip leading/trailing spaces
    s = s.strip()

    return s


def apply_minimal_preprocessing(
    df: pd.DataFrame,
    text_col: str = "text",
    min_chars: int = 3,
    max_chars: int | None = None,
) -> pd.DataFrame:
    """
    Apply minimal_clean to a DataFrame's text column.

    Returns a new DataFrame (does not modify in-place).
    """
    if text_col not in df.columns:
        raise ValueError(f"text_col '{text_col}' not found in DataFrame columns: {df.columns}")

    df = df.copy()

    # apply minimal cleaning
    df[text_col] = df[text_col].apply(minimal_clean)

    # drop rows that became empty or too short
    df["__len"] = df[text_col].str.len()
    df = df[df["__len"] >= min_chars]

    # optional: drop extremely long texts
    if max_chars is not None:
        df = df[df["__len"] <= max_chars]

    df = df.drop(columns=["__len"])

    df = df.reset_index(drop=True)
    return df


if __name__ == "__main__":
    # tiny self-test
    sample = pd.DataFrame({"text": ["  hi   there \n\n bro 😂 ", None, "ok"]})
    print("Before:\n", sample)
    cleaned = apply_minimal_preprocessing(sample, text_col="text", min_chars=2)
    print("\nAfter:\n", cleaned)
