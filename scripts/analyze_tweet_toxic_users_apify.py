#!/usr/bin/env python3
"""
analyze_tweet_toxic_users_apify.py

Uses Apify "X (Twitter) Post Replies Scraper" to fetch replies for a given tweet URL,
then runs your fine-tuned DistilBERT toxicity model on each reply and prints a
toxic users leaderboard + example toxic comments.

Requirements:
  - requests
  - torch
  - transformers
  - python-dotenv

Environment / config:
  - .env file in project root with:
        APIFY_API_TOKEN=your_apify_token_here
  - Your fine-tuned model in: ml/trained_model

Usage (from project root):
  (venv) python scripts/analyze_tweet_toxic_users_apify.py
"""

import os
import sys
import requests
import torch
from collections import defaultdict

from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from dotenv import load_dotenv

# ===== LOAD .env =====
load_dotenv()
APIFY_ACTOR_ID = "scraper_one/x-post-replies-scraper"
APIFY_TOKEN = os.getenv("APIFY_API_TOKEN")

MODEL_PATH = "ml/trained_model"

# We will *request* between 150 and 200 replies per tweet
MIN_REPLIES_REQUEST = 150
MAX_REPLIES_REQUEST = 200

# Toxicity settings
TOXIC_THRESHOLD = 0.7       # probability >= 0.7 -> toxic
MIN_TOXIC_COMMENTS = 1      # user must have at least this many toxic comments to appear
MAX_EXAMPLES_PER_USER = 3   # how many toxic comments to show per user


# ===== MODEL LOADING =====

def load_model_and_tokenizer():
    """Load your fine-tuned DistilBERT model and tokenizer."""
    print("[INFO] Loading fine-tuned model from:", MODEL_PATH)
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model


# ===== APIFY FETCH =====

def fetch_replies_from_apify(tweet_url: str, desired_limit: int = MAX_REPLIES_REQUEST):
    """
    Call Apify actor 'scraper_one/x-post-replies-scraper' synchronously and return replies.

    Note:
      - We *request* up to MAX_REPLIES_REQUEST.
      - If fewer replies exist, Apify will return fewer.
    """
    if not APIFY_TOKEN:
        raise RuntimeError("APIFY_API_TOKEN is not set in environment or .env file.")

    # Bound the limit between MIN_REPLIES_REQUEST and MAX_REPLIES_REQUEST
    limit = max(MIN_REPLIES_REQUEST, min(desired_limit, MAX_REPLIES_REQUEST))

    actor_id_encoded = APIFY_ACTOR_ID.replace("/", "~")
    api_url = (
        f"https://api.apify.com/v2/acts/"
        f"{actor_id_encoded}/run-sync-get-dataset-items"
        f"?token={APIFY_TOKEN}"
    )

    payload = {
        "postUrls": [tweet_url],
        "resultsLimit": limit,
        "includeOriginalPost": False,
    }

    print(f"[INFO] Calling Apify for tweet: {tweet_url}")
    print(f"[INFO] Requesting up to {limit} replies...")

    try:
        resp = requests.post(api_url, json=payload, timeout=180)
    except Exception as e:
        print("[ERROR] Failed to call Apify:", e)
        raise

    # Apify may return 200 or 201 on success
    if resp.status_code not in (200, 201):
        print("[ERROR] Apify request failed:", resp.status_code)
        print("Body:", resp.text[:500])
        raise RuntimeError("Apify API error")

    try:
        data = resp.json()
    except Exception as e:
        print("[ERROR] Failed to parse Apify JSON:", e)
        raise

    print(f"[INFO] Received {len(data)} replies from Apify")
    return data


# ===== TOXICITY PREDICTION =====

def predict_toxicity(text: str, tokenizer, model):
    """
    Run the fine-tuned model on a single text and return (label, toxic_probability).
      label: 0 (non-toxic), 1 (toxic)
    """
    encoded = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():
        out = model(**encoded)
        logits = out.logits
        probs = torch.softmax(logits, dim=1)

    toxic_prob = float(probs[0][1])
    label = int(torch.argmax(probs, dim=1))
    return label, toxic_prob


# ===== AGGREGATION PER USER =====

def analyze_toxic_users(tweet_url: str):
    """Fetch replies, run toxicity model, and print toxic users leaderboard + toxic comment examples."""
    tokenizer, model = load_model_and_tokenizer()
    replies = fetch_replies_from_apify(tweet_url, desired_limit=MAX_REPLIES_REQUEST)

    if not replies:
        print("[INFO] No replies found.")
        return

    # user_stats[user] = dict with counters & examples
    user_stats = defaultdict(lambda: {
        "num_comments": 0,
        "num_toxic": 0,
        "sum_toxic_prob": 0.0,
        "max_toxic_prob": 0.0,
        "examples": [],  # list of {"text": ..., "prob": ...}
    })

    print("[INFO] Running toxicity model on replies...")

    for r in replies:
        text = r.get("replyText") or ""
        author = r.get("author") or {}
        username = author.get("screenName")
        if not username:
            username = f"id_{author.get('id','unknown')}"


        text_strip = text.strip()
        if not text_strip:
            continue

        label, toxic_prob = predict_toxicity(text_strip, tokenizer, model)

        stats = user_stats[username]
        stats["num_comments"] += 1
        stats["sum_toxic_prob"] += toxic_prob
        stats["max_toxic_prob"] = max(stats["max_toxic_prob"], toxic_prob)

        if toxic_prob >= TOXIC_THRESHOLD:
            stats["num_toxic"] += 1
            # Store a few example toxic comments for inspection
            if len(stats["examples"]) < MAX_EXAMPLES_PER_USER:
                stats["examples"].append({
                    "text": text_strip,
                    "prob": toxic_prob,
                })

    # build leaderboard list
    leaderboard = []
    for user, s in user_stats.items():
        if s["num_toxic"] < MIN_TOXIC_COMMENTS:
            continue
        avg_toxic = s["sum_toxic_prob"] / max(1, s["num_comments"])
        leaderboard.append({
            "user": user,
            "num_comments": s["num_comments"],
            "num_toxic_comments": s["num_toxic"],
            "avg_toxic_prob": avg_toxic,
            "max_toxic_prob": s["max_toxic_prob"],
            "examples": s["examples"],
        })

    # sort descending by average toxicity
    leaderboard.sort(key=lambda x: x["avg_toxic_prob"], reverse=True)

    if not leaderboard:
        print("\n[RESULT] No users crossed the toxic threshold in this thread.")
        return

    print("\n========== TOXIC USERS LEADERBOARD ==========")
    print(f"(threshold = {TOXIC_THRESHOLD}, min toxic comments = {MIN_TOXIC_COMMENTS})\n")
    for i, row in enumerate(leaderboard, start=1):
        print(
            f"{i:2d}. @{row['user']:<20} "
            f"comments={row['num_comments']:2d}, "
            f"toxic={row['num_toxic_comments']:2d}, "
            f"avg_prob={row['avg_toxic_prob']:.3f}, "
            f"max_prob={row['max_toxic_prob']:.3f}"
        )
        # print examples of toxic comments for this user
        if row["examples"]:
            print("    Toxic comment examples:")
            for ex in row["examples"]:
                # truncate comment for readability
                txt = ex["text"]
                if len(txt) > 160:
                    txt = txt[:157] + "..."
                print(f"      - [p={ex['prob']:.3f}] {txt}")
        print()  # blank line between users


# ===== MAIN CLI =====

if __name__ == "__main__":
    if not APIFY_TOKEN:
        print("ERROR: APIFY_API_TOKEN is not set. Make sure you have a .env file with APIFY_API_TOKEN=...")
        sys.exit(1)

    print("=== Twitter Toxic Users via Apify + Fine-tuned Model ===")
    tweet_url = input("Enter X/Twitter post URL: ").strip()

    if not tweet_url:
        print("No URL provided, exiting.")
        sys.exit(0)

    try:
        analyze_toxic_users(tweet_url)
    except Exception as e:
        print("[FATAL ERROR]", e)
        sys.exit(1)
