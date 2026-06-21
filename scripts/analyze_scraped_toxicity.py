#!/usr/bin/env python3
"""
Analyze scraped Twitter replies and generate reports.
"""

import sys
from pathlib import Path
import json
import csv
from collections import defaultdict, Counter
import matplotlib.pyplot as plt

# ---------- UTF-8 SAFE ----------
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------- PATH FIX ----------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.model_utils import ToxicityModels

# ---------- PATHS ----------
SCRAPED_DIR = Path("data/scraped")
OUT_DIR = Path("reports/scraped")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUT = OUT_DIR / "scraped_toxicity.csv"
BAR_OUT = OUT_DIR / "leaderboard_bar.png"
PIE_OUT = OUT_DIR / "category_pie.png"
JSON_OUT = Path("data/reports/twitter_live_leaderboard.json")
JSON_OUT.parent.mkdir(parents=True, exist_ok=True)

TOXIC_THRESHOLD = 0.30


# ---------- CATEGORY ----------
def categorize_toxicity(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["kill", "murder", "die", "threat"]):
        return "Threat"
    if any(k in t for k in ["rape", "sex", "porn", "nude"]):
        return "Sexual Content"
    if any(k in t for k in ["hate", "religion", "caste", "terrorist"]):
        return "Hate / Abuse"
    if any(k in t for k in ["idiot", "stupid", "moron", "fool"]):
        return "Insult"
    if any(k in t for k in ["fuck", "shit", "bitch", "asshole"]):
        return "Profanity"
    return "Other"


def get_latest_scraped_file():
    files = sorted(SCRAPED_DIR.glob("*_replies.json"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def main():
    scraped_file = get_latest_scraped_file()
    if not scraped_file:
        print("[WARN] No scraped file found")
        return

    replies = json.load(open(scraped_file, encoding="utf-8"))
    if not replies:
        print("[WARN] Scraped file empty")
        return

    model = ToxicityModels()

    rows = []
    user_scores = defaultdict(list)
    category_counts = Counter()
    toxic_found = False

    for r in replies:
        text = r.get("reply_text", "").strip()
        user = r.get("author_handle", "unknown")
        if not text:
            continue

        prob = model.predict_ft(text)["prob"]

        if prob >= TOXIC_THRESHOLD:
            toxic_found = True
            category = categorize_toxicity(text)
            rows.append([user, text, round(prob, 4), category])
            user_scores[user].append(prob)
            category_counts[category] += 1

    # ---------- NO TOXIC CONTENT ----------
    if not toxic_found:
        print("[INFO] No toxic comments found")
        json.dump(
            {"message": "No toxic comments found"},
            open(JSON_OUT, "w", encoding="utf-8"),
            indent=2
        )
        return

    # ---------- SAVE CSV ----------
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user", "comment", "toxicity_probability", "category"])
        writer.writerows(rows)

    # ---------- LEADERBOARD ----------
    leaderboard = sorted(
        ((u, sum(v) / len(v)) for u, v in user_scores.items()),
        key=lambda x: x[1],
        reverse=True
    )[:10]

    # ---------- BAR ----------
    plt.figure(figsize=(6, 3))
    plt.bar([u for u, _ in leaderboard], [s for _, s in leaderboard])
    plt.title("Top Toxic Users")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(BAR_OUT)
    plt.close()

    # ---------- PIE ----------
    plt.figure(figsize=(4, 4))
    plt.pie(category_counts.values(), labels=category_counts.keys(), autopct="%1.1f%%")
    plt.title("Toxicity Categories")
    plt.tight_layout()
    plt.savefig(PIE_OUT)
    plt.close()

    # ---------- JSON ----------
    json.dump(
        {
            "leaderboard": [
                {"username": u, "toxicity": round(s, 3)}
                for u, s in leaderboard
            ]
        },
        open(JSON_OUT, "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2
    )

    print("[SUCCESS] Toxicity analysis completed")


if __name__ == "__main__":
    main()
