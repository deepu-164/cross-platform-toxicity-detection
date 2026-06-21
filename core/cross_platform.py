import json
from pathlib import Path
import matplotlib.pyplot as plt

from transformers import pipeline
from ml.model_utils import ToxicityModels

# ---------------- PROJECT ROOT ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------- DATA FILE ----------------
DATA_FILE = PROJECT_ROOT / "data" / "synthetic_users.jsonl"

# ---------------- REPORT DIR (EXISTING ONLY) ----------------
REPORT_DIR = PROJECT_ROOT / "streamlit_app" / "reports" / "cross"

if not REPORT_DIR.exists():
    raise FileNotFoundError(
        f"Report directory missing: {REPORT_DIR}. Create it once manually."
    )


def _avg(values):
    return round(sum(values) / len(values), 3) if values else 0.0


def analyze_user(username: str):
    """
    Returns:
        local_avg (float)
        hf_avg (float)
        comparison (dict)
        graph_path (Path)
    """

    # ---------- LOAD MODELS ----------
    local_model = ToxicityModels()

    hf_available = True
    try:
        hf_model = pipeline(
            "text-classification",
            model="unitary/toxic-bert",
            device=-1
        )
    except Exception:
        hf_available = False
        hf_model = None

    # ---------- LOAD DATA ----------
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")

    with DATA_FILE.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)

            if record.get("user_id") == username:
                twitter_comments = record.get("twitter_comments", [])
                discord_comments = record.get("discord_comments", [])

                if not twitter_comments and not discord_comments:
                    raise ValueError("No comments found for this user.")

                # ---------- YOUR MODEL ----------
                local_tw = [local_model.predict_both(t)["custom"] for t in twitter_comments]
                local_dc = [local_model.predict_both(t)["custom"] for t in discord_comments]

                # ---------- HF MODEL ----------
                hf_tw, hf_dc = [], []
                if hf_available:
                    hf_tw = [hf_model(t)[0]["score"] for t in twitter_comments]
                    hf_dc = [hf_model(t)[0]["score"] for t in discord_comments]

                # ---------- AVERAGES ----------
                local_avg = _avg(local_tw + local_dc)
                hf_avg = _avg(hf_tw + hf_dc) if hf_available else 0.0

                comparison = {
                    "Twitter (Custom)": _avg(local_tw),
                    "Twitter (HF)": _avg(hf_tw),
                    "Discord (Custom)": _avg(local_dc),
                    "Discord (HF)": _avg(hf_dc),
                }

                # ---------- SAVE GRAPH ----------
                graph_path = REPORT_DIR / f"cross_platform_{username}.png"

                plt.figure(figsize=(7, 4))
                plt.bar(comparison.keys(), comparison.values())
                plt.ylabel("Average Toxicity")
                plt.ylim(0, 1)
                plt.xticks(rotation=25, ha="right")
                plt.title(f"Cross-Platform Toxicity Comparison ({username})")
                plt.tight_layout()
                plt.savefig(graph_path)
                plt.close()

                return local_avg, hf_avg, comparison, graph_path

    raise ValueError("User not found in dataset.")
