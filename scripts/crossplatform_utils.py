#!/usr/bin/env python3
"""
crossplatform_utils.py

Helper functions to load your synthetic cross-platform dataset and
analyze toxicity for a specific user across Twitter + Discord.
"""

from typing import Dict, Any, List
import json
from pathlib import Path

from ml.model_utils import ToxicityModels, categorize_toxicity, explain_prediction


DATA_PATH = Path("data/synthetic_users.jsonl")


def load_synthetic_users() -> List[Dict[str, Any]]:
    users = []
    if not DATA_PATH.exists():
        print("[WARN] synthetic_users.jsonl not found at", DATA_PATH)
        return users

    with DATA_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                users.append(obj)
            except Exception:
                continue
    return users


def find_user_record(users: List[Dict[str, Any]], query: str) -> Dict[str, Any] | None:
    """Find user by twitter_account, discord_account or user_id (case-insensitive)."""
    q = query.strip().lower()
    for u in users:
        if str(u.get("user_id", "")).lower() == q:
            return u
        if str(u.get("twitter_account", "")).lower() == q:
            return u
        if str(u.get("discord_account", "")).lower() == q:
            return u
    return None


def analyze_user_crossplatform(user_obj: Dict[str, Any], model: ToxicityModels, threshold: float = 0.7):
    """
    Run toxicity analysis on a user's Twitter and Discord comments.
    Returns:
        - per_comment list (dicts)
        - summary stats per platform
    """
    rows = []
    twitter_comments = user_obj.get("twitter_comments", []) or []
    discord_comments = user_obj.get("discord_comments", []) or []

    def _analyze_comments(comments, platform: str):
        for c in comments:
            text = str(c).strip()
            if not text:
                continue
            ft_pred = model.predict_ft(text)
            label = ft_pred["label"]
            prob = ft_pred["prob"]
            is_toxic = prob >= threshold and label == 1

            category = categorize_toxicity(text) if is_toxic else None
            explanation = explain_prediction(text, prob, category) if is_toxic else None

            rows.append(
                {
                    "platform": platform,
                    "text": text,
                    "prob": prob,
                    "label": label,
                    "is_toxic": is_toxic,
                    "category": category,
                    "explanation": explanation,
                }
            )

    _analyze_comments(twitter_comments, "twitter")
    _analyze_comments(discord_comments, "discord")

    # Summary per platform
    summary = {
        "twitter": {"total": 0, "toxic": 0, "avg_prob": 0.0},
        "discord": {"total": 0, "toxic": 0, "avg_prob": 0.0},
    }
    for r in rows:
        plat = r["platform"]
        summary[plat]["total"] += 1
        summary[plat]["avg_prob"] += r["prob"]
        if r["is_toxic"]:
            summary[plat]["toxic"] += 1

    for plat in summary.keys():
        if summary[plat]["total"] > 0:
            summary[plat]["avg_prob"] /= summary[plat]["total"]

    return rows, summary
