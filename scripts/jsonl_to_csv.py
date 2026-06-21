#!/usr/bin/env python3
"""
jsonl_to_csv.py (fixed + hardened)

Convert JSONL → CSV with columns:
  discord_id, text, orig_tweet_id (optional)

Run example:
  python scripts/jsonl_to_csv.py --in data/discord_synth.jsonl --out data/discord_synth.csv
"""

import argparse
import json
import csv
import sys
from pathlib import Path


def convert(in_path: Path, out_path: Path, sep=','):
    # ---------- Validate input ----------
    if not in_path.exists():
        print(f"[ERROR] Input JSONL file not found: {in_path}")
        sys.exit(1)

    # Create parent folder for output CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- Check if orig_tweet_id exists ----------
    has_orig = False
    try:
        with in_path.open("r", encoding="utf8") as fh:
            for i, line in enumerate(fh):
                if i >= 500:
                    break
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except:
                    continue
                if "orig_tweet_id" in obj:
                    has_orig = True
                    break
    except Exception as e:
        print(f"[ERROR] Failed reading input file: {e}")
        sys.exit(1)

    # ---------- Setup CSV header ----------
    fieldnames = ["discord_id", "text"]
    if has_orig:
        fieldnames.append("orig_tweet_id")

    # ---------- Convert JSONL → CSV ----------
    rows_written = 0
    try:
        with in_path.open("r", encoding="utf8") as infile, \
             out_path.open("w", encoding="utf8", newline="") as outfile:

            writer = csv.DictWriter(outfile, fieldnames=fieldnames, delimiter=sep)
            writer.writeheader()

            for line in infile:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except:
                    continue

                row = {
                    "discord_id": obj.get("discord_id", ""),
                    "text": obj.get("text", "") or ""
                }

                if has_orig:
                    row["orig_tweet_id"] = obj.get("orig_tweet_id", "")

                writer.writerow(row)
                rows_written += 1

    except Exception as e:
        print(f"[ERROR] Failed during file conversion: {e}")
        sys.exit(1)

    print(f"[OK] CSV created successfully!")
    print(f"     → {out_path}")
    print(f"     Rows written: {rows_written}")
    print(f"     Includes 'orig_tweet_id': {has_orig}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True, help="Input JSONL file")
    parser.add_argument("--out", dest="out_path", required=True, help="Output CSV file")
    parser.add_argument("--sep", default=",", help="CSV separator (default: ,)")
    args = parser.parse_args()

    convert(Path(args.in_path), Path(args.out_path), sep=args.sep)
