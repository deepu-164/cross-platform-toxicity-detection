import json
from pathlib import Path
import matplotlib.pyplot as plt
from transformers import pipeline
from ml.model_utils import ToxicityModels

DATA_FILE = Path("data/synthetic_users.jsonl")
REPORT_DIR = Path("reports/cross")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def analyze(username: str):
    local = ToxicityModels()
    hf = pipeline("text-classification", model="unitary/toxic-bert")

    with DATA_FILE.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["user_id"] == username:
                tw = rec["twitter_comments"]
                dc = rec["discord_comments"]

                l_tw = [local.predict_ft(t)["prob"] for t in tw]
                l_dc = [local.predict_ft(t)["prob"] for t in dc]
                h_tw = [hf(t)[0]["score"] for t in tw]
                h_dc = [hf(t)[0]["score"] for t in dc]

                labels = ["Twitter", "Discord"]
                local_avg = [sum(l_tw)/len(l_tw), sum(l_dc)/len(l_dc)]
                hf_avg = [sum(h_tw)/len(h_tw), sum(h_dc)/len(h_dc)]

                plt.figure(figsize=(6, 4))
                plt.bar(labels, local_avg, label="Custom")
                plt.bar(labels, hf_avg, label="HF", alpha=0.7)
                plt.legend()

                out = REPORT_DIR / f"{username}_comparison.png"
                plt.savefig(out)
                plt.close()

                return local_avg, hf_avg, out

    raise ValueError("User not found")
