#!/usr/bin/env python3
"""
verify_discord_synth_local.py (improved)

Checks and summarizes a discord_synth.jsonl file and compares to a discord_idx.json index.

- If you run without arguments it uses defaults:
    synth -> data/discord_synth.jsonl
    index -> data/discord_idx.json

Usage:
  python scripts/verify_discord_synth_local.py
  python scripts/verify_discord_synth_local.py --synth data/discord_synth.jsonl --index data/discord_idx.json --sample 5
"""
import argparse, json, hashlib, sys, os
from collections import Counter

def text_hash(s: str) -> str:
    return hashlib.sha256(s.strip().encode('utf-8')).hexdigest()

def load_index(index_path):
    if not os.path.exists(index_path):
        print(f"[INDEX] index file not found at: {index_path}")
        return set()
    try:
        with open(index_path, 'r', encoding='utf8') as fh:
            data = json.load(fh)
            # support dict with key 'message_hashes' or list directly
            if isinstance(data, dict):
                hashes = data.get('message_hashes') or data.get('hashes') or []
                return set(hashes)
            if isinstance(data, list):
                return set(data)
    except Exception as e:
        print(f"[INDEX] Failed to load index file ({index_path}): {e}")
    return set()

def analyze_synth(synth_path, sample_n=5, max_lines=None):
    if not os.path.exists(synth_path):
        raise FileNotFoundError(f"synth file not found: {synth_path}")
    total = 0
    json_errors = 0
    empty_text = 0
    null_text = 0
    too_short = 0
    hashes = set()
    duplicate_hashes = 0
    text_counter = Counter()
    samples = []

    with open(synth_path, 'r', encoding='utf8') as fh:
        for line in fh:
            total += 1
            if max_lines and total > max_lines:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                json_errors += 1
                if total <= sample_n:
                    print(f"[JSON ERROR] line {total}: {e} -> {line[:200]}")
                continue
            if len(samples) < sample_n:
                samples.append(obj)
            txt = obj.get('text') if isinstance(obj, dict) else None
            if txt is None:
                null_text += 1
                continue
            if isinstance(txt, str) and not txt.strip():
                empty_text += 1
                continue
            if isinstance(txt, str) and len(txt.strip()) < 2:
                too_short += 1
            txt_norm = " ".join(str(txt).split())
            h = text_hash(txt_norm)
            if h in hashes:
                duplicate_hashes += 1
            else:
                hashes.add(h)
            text_counter[txt_norm] += 1

    duplicate_texts = [(t,c) for t,c in text_counter.items() if c>1]
    # sort duplicate_texts by count descending and keep top 20
    duplicate_texts.sort(key=lambda x: x[1], reverse=True)
    duplicate_texts = duplicate_texts[:20]

    return {
        'total_lines': total,
        'json_errors': json_errors,
        'null_text': null_text,
        'empty_text': empty_text,
        'too_short': too_short,
        'unique_hashes': len(hashes),
        'duplicate_hashes_count': duplicate_hashes,
        'duplicate_texts_sample': duplicate_texts,
        'samples': samples
    }

def compare_index_with_synth(index_hashes, synth_path, sample_limit=10000):
    if not index_hashes:
        return 0, 0
    synth_hashes = set()
    overlap = 0
    checked = 0
    with open(synth_path, 'r', encoding='utf8') as fh:
        for line in fh:
            checked += 1
            if checked > sample_limit:
                break
            try:
                obj = json.loads(line)
            except:
                continue
            txt = obj.get('text')
            if not txt:
                continue
            h = hashlib.sha256(txt.strip().encode('utf-8')).hexdigest()
            synth_hashes.add(h)
            if h in index_hashes:
                overlap += 1
    return overlap, len(synth_hashes)

def print_summary(res, index_hashes, synth_path):
    print("\n=== Summary ===")
    print("Total lines (records):", res['total_lines'])
    print("JSON parse errors:", res['json_errors'])
    print("Null text fields:", res['null_text'])
    print("Empty text fields (empty string):", res['empty_text'])
    print("Too short texts (<2 chars):", res['too_short'])
    print("Unique message hashes (SHA256 of text):", res['unique_hashes'])
    print("Duplicate hash occurrences found:", res['duplicate_hashes_count'])
    print("Distinct text values that appear >1 times (sample):", len(res['duplicate_texts_sample']))
    if res['duplicate_texts_sample']:
        print("  duplicate texts (sample top):")
        for t,c in res['duplicate_texts_sample']:
            print("   - count:", c, "text:", t[:160].replace('\n',' '))
    print("\nSample records (up to 5):")
    for i,s in enumerate(res['samples'],1):
        print(f"--- sample #{i} ---")
        try:
            print(json.dumps(s, ensure_ascii=False, indent=2)[:1000])
        except:
            print(str(s)[:1000])

    # compare
    if index_hashes:
        overlap, synth_unique = compare_index_with_synth(index_hashes, synth_path)
        print(f"\nIndex comparisons: {overlap} overlap records found in synth (out of ~{synth_unique} unique synth hashes)")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--synth', default='data/discord_synth.jsonl', help='Path to discord_synth.jsonl (default: data/discord_synth.jsonl)')
    p.add_argument('--index', default='data/discord_idx.json', help='Path to discord_idx.json (default: data/discord_idx.json)')
    p.add_argument('--sample', type=int, default=5, help='Number of sample records to print')
    args = p.parse_args()

    print("[VERIFY] synth:", args.synth)
    print("[VERIFY] index:", args.index)
    # load index
    index_hashes = load_index(args.index)
    print(f"[VERIFY] index hashes loaded: {len(index_hashes)}")

    # analyze synth
    try:
        res = analyze_synth(args.synth, sample_n=args.sample)
    except FileNotFoundError as fe:
        print("[ERROR]", fe)
        sys.exit(1)
    except Exception as e:
        print("[ERROR] unexpected error while analyzing synth:", e)
        sys.exit(1)

    print_summary(res, index_hashes, args.synth)
    print("\n[VERIFY] done.")

if __name__ == '__main__':
    main()
