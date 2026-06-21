#!/usr/bin/env python3
"""
generate_crossplatform_synth.py

Generate a synthetic cross-platform dataset linking Twitter + Discord
for artificial users, each with N comments per platform.

Supports:
- Twitter sources: CSV
- Discord sources: CSV or JSONL

Output:
- JSONL (one user per line)
"""

import argparse
import json
import random
import hashlib
from pathlib import Path
from typing import List, Set, Tuple

import pandas as pd


# ------------------ HELPERS ------------------

def text_hash(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()


def make_user_id(idx: int) -> str:
    return f"user_{idx:07d}"


def make_twitter_account(uid: str) -> str:
    return f"tw_{uid}"


def make_discord_account(uid: str) -> str:
    return f"dc_{uid}#0001"


# ------------------ INDEX HANDLING ------------------

def load_index(index_path: Path) -> Tuple[Set[str], int]:
    seen = set()
    next_idx = 1

    if index_path.exists():
        try:
            data = json.load(index_path.open("r", encoding="utf-8"))
            seen = set(data.get("message_hashes", []))
            next_idx = data.get("next_idx", 1)
        except Exception:
            print("[WARN] Index corrupted, starting fresh.")

    return seen, next_idx


def save_index(index_path: Path, seen: Set[str], next_idx: int):
    index_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "message_hashes": list(seen),
            "next_idx": next_idx
        },
        index_path.open("w", encoding="utf-8"),
        indent=2
    )


def scan_existing_output(out_path: Path, seen: Set[str], next_idx: int):
    if not out_path.exists():
        return seen, next_idx

    print(f"[INFO] Scanning existing output → {out_path}")
    with out_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                obj = json.loads(line)
                for t in obj.get("twitter_comments", []):
                    seen.add(text_hash(t))
                for d in obj.get("discord_comments", []):
                    seen.add(text_hash(d))
                uid = obj.get("user_id", "")
                if uid.startswith("user_"):
                    next_idx = max(next_idx, int(uid.split("_")[1]) + 1)
            except Exception:
                continue

    return seen, next_idx


# ------------------ TEXT LOADING ------------------

TEXT_COLUMNS = ["text", "tweet", "comment", "message", "content", "body"]


def load_text_pool(paths: List[str], forced_col: str = "") -> List[str]:
    pool = []

    for path in paths:
        p = Path(path)
        if not p.exists():
            print(f"[WARN] Missing source file: {p}")
            continue

        print(f"[INFO] Loading source → {p}")

        try:
            if p.suffix.lower() == ".jsonl":
                df = pd.read_json(p, lines=True)
            else:
                df = pd.read_csv(p, low_memory=False)
        except Exception as e:
            print(f"[ERROR] Failed to read {p}: {e}")
            continue

        col = forced_col if forced_col in df.columns else None

        if not col:
            for c in TEXT_COLUMNS:
                if c in df.columns:
                    col = c
                    break

        if not col:
            print(f"[WARN] No text column found in {p}")
            continue

        texts = (
            df[col]
            .dropna()
            .astype(str)
            .map(str.strip)
        )
        texts = texts[texts.astype(bool)]

        pool.extend(texts.tolist())
        print(f"[INFO] Added {len(texts)} texts from {p} (column='{col}')")

    return pool


# ------------------ SAMPLING ------------------

def sample_unique(pool, seen, k):
    out = []
    attempts = 0

    while len(out) < k and attempts < k * 50:
        attempts += 1
        txt = random.choice(pool).strip()
        h = text_hash(txt)

        if h in seen:
            continue

        seen.add(h)
        out.append(txt)

    return out


# ------------------ GENERATION ------------------

def generate(
    twitter_pool,
    discord_pool,
    out_path,
    index_path,
    n_users,
    per_comments
):
    if not twitter_pool or not discord_pool:
        print("[ERROR] Empty text pool. Cannot generate.")
        return

    seen, next_idx = load_index(index_path)
    seen, next_idx = scan_existing_output(out_path, seen, next_idx)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_path.open("a", encoding="utf-8") as fh:
        while written < n_users:
            uid = make_user_id(next_idx)

            tw = sample_unique(twitter_pool, seen, per_comments)
            dc = sample_unique(discord_pool, seen, per_comments)

            if len(tw) < per_comments or len(dc) < per_comments:
                print("[WARN] Pool exhausted.")
                break

            rec = {
                "user_id": uid,
                "twitter_account": make_twitter_account(uid),
                "discord_account": make_discord_account(uid),
                "twitter_comments": tw,
                "discord_comments": dc
            }

            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            next_idx += 1

            if written % 50 == 0:
                print(f"[INFO] Generated {written} users")

    save_index(index_path, seen, next_idx)
    print(f"[DONE] Generated {written} users")
    print(f"[DONE] Index saved → {index_path}")


# ------------------ CLI ------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--twitter_sources", nargs="+", required=True)
    p.add_argument("--discord_sources", nargs="+", required=True)
    p.add_argument("--out", default="data/synthetic_users.jsonl")
    p.add_argument("--index", default="data/synthetic_index.json")
    p.add_argument("--n_users", type=int, default=1000)
    p.add_argument("--per_platform_comments", type=int, default=3)
    p.add_argument("--twitter_text_col", default="")
    p.add_argument("--discord_text_col", default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(42)

    twitter_pool = load_text_pool(args.twitter_sources, args.twitter_text_col)
    discord_pool = load_text_pool(args.discord_sources, args.discord_text_col)

    generate(
        twitter_pool,
        discord_pool,
        Path(args.out),
        Path(args.index),
        args.n_users,
        args.per_platform_comments
    )
