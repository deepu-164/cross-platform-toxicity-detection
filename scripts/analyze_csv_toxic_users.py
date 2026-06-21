from pathlib import Path
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline
from ml.model_utils import ToxicityModels

REPORT_DIR = Path("reports/csv_prediction")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def analyze(csv_file: Path):
    df = pd.read_csv(csv_file)

    local = ToxicityModels()
    hf = pipeline("text-classification", model="unitary/toxic-bert")

    local_scores = defaultdict(list)
    hf_scores = defaultdict(list)

    for _, row in df.iterrows():
        user = row.get("author", "unknown")
        text = str(row.get("text", "")).strip()
        if not text:
            continue

        local_scores[user].append(local.predict_ft(text)["prob"])
        hf_scores[user].append(hf(text)[0]["score"])

    leaderboard = sorted(
        ((u, sum(v) / len(v)) for u, v in local_scores.items()),
        key=lambda x: x[1],
        reverse=True
    )[:10]

    users = [u for u, _ in leaderboard]
    local_vals = [local_scores[u][0] for u in users]
    hf_vals = [hf_scores[u][0] for u in users]

    plt.figure(figsize=(10, 4))
    plt.bar(users, local_vals, label="Custom Model")
    plt.bar(users, hf_vals, label="HF Toxic-BERT", alpha=0.7)
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()

    out = REPORT_DIR / "csv_model_comparison.png"
    plt.savefig(out)
    plt.close()

    return leaderboard, out
