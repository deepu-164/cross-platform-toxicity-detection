#!/usr/bin/env python3
"""
verify_and_generate_discord.py (fixed + verbose)

Improved, verbose version of the generator. Use this to produce a synthetic Discord dataset from
your Twitter CSV files. Run the small test (n_rows=10) first to confirm behavior.

Dependencies: pandas
"""
import argparse, json, random, hashlib, datetime, os, sys, re, traceback
from pathlib import Path

# pandas
try:
    import pandas as pd
except Exception:
    print("ERROR: pandas is required. Install with: pip install pandas")
    sys.exit(1)

# ---------- helpers ----------
def text_hash(s: str) -> str:
    return hashlib.sha256(s.strip().encode('utf-8')).hexdigest()

def make_discord_id(idx: int) -> str:
    return f"dc_{idx:08d}"

def load_index(index_path: Path):
    seen = set()
    next_idx = 1
    if index_path.exists():
        try:
            with index_path.open('r', encoding='utf8') as fh:
                data = json.load(fh)
                for h in data.get('message_hashes', []):
                    seen.add(h)
                next_idx = data.get('next_idx', next_idx)
            print(f"[INDEX] loaded {len(seen)} message hashes, next_idx={next_idx}")
        except Exception as e:
            print("[INDEX] warning: failed to read index file:", e)
    return seen, next_idx

def persist_index(index_path: Path, seen: set, next_idx: int):
    data = {'message_hashes': list(seen), 'next_idx': next_idx}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open('w', encoding='utf8') as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    print(f"[INDEX] persisted {len(seen)} message hashes to {index_path}")

# ---------- augmentation primitives ----------
SLANG_MAP = {
    "you": "u", "are": "r", "for": "4", "and": "&", "to": "2",
    "please": "pls", "people": "ppl", "what's": "whts", "have": "hav",
    "really": "rly", "because": "cuz", "thanks": "thx", "okay": "ok",
    "sorry": "sry", "great": "gr8", "before": "b4", "later": "l8r",
}
EMOJI_POOL = ["😂","🤣","😅","🔥","👌","🙄","😬","😭","😒","😳","🙂","🤔","😎","💀","🤡","💯","✨","🙌"]
LEET_MAP = str.maketrans({'a':'4','e':'3','i':'1','o':'0','s':'5','t':'7'})
URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
MENTION_PATTERN = re.compile(r'@\w+')

def to_lower_keep_emoji(s: str) -> str:
    return ''.join(ch.lower() if ch.isascii() else ch for ch in s)

def reduce_length(s: str, max_len=140):
    return s if len(s) <= max_len else s[:max_len].rsplit(' ',1)[0] + "..."

def replace_slang(s: str, p=0.25):
    words = s.split()
    for i,w in enumerate(words):
        wl = re.sub(r'\W+$','',w.lower())
        if wl in SLANG_MAP and random.random() < p:
            tail = w[len(re.sub(r'\W+$','',w)):]
            words[i] = SLANG_MAP[wl] + tail
    return " ".join(words)

def insert_emoji(s: str, p=0.25):
    if random.random() < p:
        emo = random.choice(EMOJI_POOL)
        if random.random() < 0.6:
            return s + " " + emo
        else:
            parts = s.split()
            pos = min(len(parts), max(0, int(len(parts)*random.random())))
            parts.insert(pos, emo)
            return " ".join(parts)
    return s

def shorten_urls_and_handles(s: str):
    s = URL_PATTERN.sub("<link>", s)
    s = MENTION_PATTERN.sub("<user>", s)
    return s

def random_typo(s: str, p=0.08):
    def typo_word(w):
        if len(w) <= 3 or random.random() > p:
            return w
        i = random.randrange(len(w))
        ch = chr(random.randrange(97,123))
        return w[:i] + ch + w[i+1:]
    return " ".join(typo_word(w) for w in s.split())

def elongate_words(s: str, p=0.08):
    words = s.split()
    for i,w in enumerate(words):
        if len(w) > 2 and random.random() < p and w.isalpha():
            extra = random.randint(1,4)
            words[i] = w + (w[-1] * extra)
    return " ".join(words)

def leet_transform(s: str, p=0.05):
    if random.random() < p:
        return s.translate(LEET_MAP)
    return s

def random_case_swaps(s: str, p=0.05):
    if random.random() < p:
        return ''.join(ch.upper() if random.random()<0.5 else ch.lower() for ch in s)
    return s

def maybe_trim_excess_punct(s: str):
    s = re.sub(r'(\!){3,}', '!!', s)
    s = re.sub(r'(\?){3,}', '??', s)
    s = re.sub(r'(\.){3,}', '...', s)
    return s

def add_markdown(s: str, p=0.06):
    r = random.random()
    if r < p/2:
        return f"`{s}`"
    elif r < p:
        return f"**{s}**"
    return s

def discordify_text(orig: str, intensity=0.6):
    s = orig.strip()
    s = shorten_urls_and_handles(s)
    s = to_lower_keep_emoji(s)
    s = replace_slang(s, p=0.3*intensity)
    s = random_typo(s, p=0.07*intensity)
    s = elongate_words(s, p=0.06*intensity)
    s = insert_emoji(s, p=0.4*intensity)
    s = leet_transform(s, p=0.03*intensity)
    s = random_case_swaps(s, p=0.02*intensity)
    s = maybe_trim_excess_punct(s)
    s = add_markdown(s, p=0.05*intensity)
    s = reduce_length(s, max_len=120)
    return s

# ---------- verification and generation ----------
def verify_sources(source_paths, text_col_hint=None, sample_n=5):
    loaded = []
    print("[VERIFY] Verifying source files...")
    for p in source_paths:
        p = Path(p)
        if not p.exists():
            print(f"  [MISSING] {p}")
            continue
        try:
            df = pd.read_csv(p, low_memory=False)
        except Exception as e:
            print(f"  [ERROR] failed to read {p}: {e}")
            continue
        info = {'path': str(p), 'rows': df.shape[0], 'cols': df.shape[1], 'columns': df.columns.tolist()}
        # choose text column
        text_col = None
        if text_col_hint and text_col_hint in df.columns:
            text_col = text_col_hint
        else:
            for c in ['text','tweet','tweet_text','comment','message','content','body']:
                if c in df.columns:
                    text_col = c; break
            if text_col is None:
                for c in df.columns:
                    if df[c].dtype == object:
                        text_col = c; break
        info['text_col'] = text_col
        if text_col:
            nulls = int(df[text_col].isnull().sum())
            info['nulls'] = nulls
            info['non_null'] = int(df.shape[0] - nulls)
            samples = df[df[text_col].notnull()][text_col].astype(str).sample(n=min(sample_n, max(1, info['non_null'])), random_state=42).tolist() if info['non_null']>0 else []
            info['samples'] = samples
        else:
            info['nulls'] = None
            info['non_null'] = 0
            info['samples'] = []
        loaded.append(info)
        print(f"  {p.name}: rows={info['rows']} cols={info['cols']} text_col={info['text_col']} non_null={info['non_null']} nulls={info['nulls']}")
        if info['samples']:
            print("    sample texts:")
            for s in info['samples']:
                print("      -", s[:200].replace('\\n',' '))
    return loaded

def generate_from_sources(sources, out_path, index_path, n_rows=10000, intensity=0.6, allow_wrap=False, seed=None, per_tweet_variants=1, preserve_provenance=False, text_col_hint=None):
    try:
        if seed is not None:
            random.seed(seed)
        # load and extract text sources
        pool = []
        print("[GEN] loading sources...")
        for s in sources:
            p = Path(s)
            if not p.exists():
                print(f"[GEN] source missing: {p} (skipping)")
                continue
            df = pd.read_csv(p, low_memory=False)
            # pick text col
            text_col = text_col_hint
            if not text_col:
                for c in ['text','tweet','tweet_text','comment','message','content','body']:
                    if c in df.columns:
                        text_col = c; break
                if not text_col:
                    for c in df.columns:
                        if df[c].dtype == object:
                            text_col = c; break
            if not text_col:
                print(f"[GEN] no text column detected in {p}, skipping")
                continue
            non_null = df[text_col].notnull().sum()
            print(f"[GEN] loaded {p.name}: rows={df.shape[0]} non_null_texts={non_null} using column='{text_col}'")
            for _, row in df.iterrows():
                txt = row.get(text_col)
                if pd.isna(txt): continue
                txts = str(txt).strip()
                if not txts: continue
                rec = {'text': txts}
                if 'tweet_id' in df.columns:
                    rec['tweet_id'] = str(row.get('tweet_id',''))
                pool.append(rec)
        if not pool:
            print("[GEN] ERROR: No valid source texts found. Exiting.")
            return
        print(f"[GEN] total source pool size: {len(pool)}")
        random.shuffle(pool)
        seen, next_idx = load_index(Path(index_path))
        # ensure parent dirs exist
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        # if out exists, find highest discord id to continue
        if Path(out_path).exists():
            try:
                with open(out_path, 'r', encoding='utf8') as fh:
                    for line in fh:
                        if not line.strip(): continue
                        obj = json.loads(line)
                        did = obj.get('discord_id','')
                        if did.startswith('dc_'):
                            idx = int(did.split('_')[1])
                            next_idx = max(next_idx, idx+1)
            except Exception:
                pass
        produced = 0
        attempts = 0
        max_attempts = n_rows * 12 + 1000
        src_idx = 0
        with open(out_path, 'a', encoding='utf8') as fh:
            while produced < n_rows and attempts < max_attempts:
                attempts += 1
                if attempts % 200 == 0:
                    print(f"[GEN] attempts={attempts} produced={produced} src_idx={src_idx} pool_size={len(pool)}")
                if src_idx >= len(pool):
                    if allow_wrap:
                        src_idx = 0
                        random.shuffle(pool)
                        print("[GEN] wrapped pool and reshuffled")
                    else:
                        print("[GEN] source exhausted and allow_wrap=False -> breaking")
                        break
                base = pool[src_idx]; src_idx += 1
                orig = base['text'].strip()
                if not orig:
                    continue
                for _ in range(per_tweet_variants):
                    # attempt several transforms to avoid duplicates
                    written = False
                    for tr in range(8):
                        txt = discordify_text(orig, intensity=intensity)
                        if not txt or len(txt.strip())<2:
                            continue
                        h = text_hash(txt)
                        if h in seen:
                            # skip duplicate transformed text
                            # print small debug every 200 skips
                            if attempts % 200 == 0:
                                print(f"[DEBUG] skipped duplicate transformed text (tr={tr})")
                            continue
                        # accept and write
                        seen.add(h)
                        did = make_discord_id(next_idx); next_idx += 1
                        rec = {'discord_id': did, 'text': txt, 'meta': {'created_at': datetime.datetime.utcnow().isoformat()+'Z', 'strategy':'aug_from_twitter'}}
                        if preserve_provenance and 'tweet_id' in base and base['tweet_id']:
                            rec['orig_tweet_id'] = base['tweet_id']
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        produced += 1
                        written = True
                        break
                    if not written:
                        # couldn't produce unique transform from this base after tries
                        pass
                    if produced >= n_rows:
                        break
            # end loop
        persist_index(Path(index_path), seen, next_idx)
        print(f"[GEN DONE] finished. produced={produced}, attempts={attempts}, unique_index_size={len(seen)}")
        if produced < n_rows:
            print("[GEN DONE] Note: produced fewer rows than requested. Consider --allow_wrap or increase --per_tweet_variants.")
    except Exception as e:
        print("[GEN ERROR] Unexpected exception:")
        traceback.print_exc()

# ---------- CLI ----------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--sources', nargs='+', required=True, help='CSV source files (one or more)')
    p.add_argument('--out', default='discord_synth.jsonl', help='Output JSONL file (appends if exists)')
    p.add_argument('--index', default='discord_idx.json', help='Persistent index file to avoid duplicates') 
    p.add_argument('--n_rows', type=int, default=10000, help='Number of rows to generate')
    p.add_argument('--seed', type=int, default=None, help='Random seed')
    p.add_argument('--intensity', type=float, default=0.6, help='Augmentation intensity 0-1')
    p.add_argument('--allow_wrap', action='store_true', help='Wrap source records when exhausted')
    p.add_argument('--preserve_provenance', action='store_true', help='Include orig tweet id if available')
    p.add_argument('--per_tweet_variants', type=int, default=1, help='Generate K variants per source tweet')
    p.add_argument('--text_col', default='', help='Force text column name if auto-detection fails')
    return p.parse_args()

if __name__ == '__main__':
    args = parse_args()
    print("[START] verify+generate starting with args:", args)
    verify_sources(args.sources, text_col_hint=(args.text_col or None))
    generate_from_sources(args.sources, args.out, args.index, n_rows=args.n_rows, intensity=args.intensity, allow_wrap=args.allow_wrap, seed=args.seed, per_tweet_variants=args.per_tweet_variants, preserve_provenance=args.preserve_provenance, text_col_hint=(args.text_col or None))
