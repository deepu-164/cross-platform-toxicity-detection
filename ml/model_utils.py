# ml/model_utils.py
"""
Robust toxicity model utilities.
- Works OFFLINE
- Supports Custom model + Hugging Face model
- Backward compatible with existing pipeline
"""

from pathlib import Path
import torch
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    pipeline
)

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
LOCAL_MODEL_DIR = Path(__file__).parent / "trained_model"
HF_MODEL = "unitary/toxic-bert"


class ToxicityModels:
    """
    Loads models safely.
    - Custom model is REQUIRED for offline mode
    - HF model is OPTIONAL (used only if available)
    """

    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1

        self.custom_pipeline = None
        self.hf_pipeline = None

        # ---------- LOAD CUSTOM MODEL (OFFLINE SAFE) ----------
        if LOCAL_MODEL_DIR.exists() and LOCAL_MODEL_DIR.is_dir():
            try:
                tokenizer = DistilBertTokenizerFast.from_pretrained(
                    LOCAL_MODEL_DIR, local_files_only=True
                )
                model = DistilBertForSequenceClassification.from_pretrained(
                    LOCAL_MODEL_DIR, local_files_only=True
                )
                self.custom_pipeline = pipeline(
                    "text-classification",
                    model=model,
                    tokenizer=tokenizer,
                    device=self.device,
                    truncation=True
                )
            except Exception as e:
                print(f"[WARN] Failed to load custom model: {e}")

        # ---------- TRY HF MODEL (ONLINE OPTIONAL) ----------
        try:
            self.hf_pipeline = pipeline(
                "text-classification",
                model=HF_MODEL,
                device=self.device,
                truncation=True
            )
        except Exception as e:
            print(f"[INFO] HF model unavailable (offline): {e}")
            self.hf_pipeline = None

        if self.custom_pipeline is None and self.hf_pipeline is None:
            raise RuntimeError(
                "No model available. "
                "Please ensure local trained model exists for offline use."
            )

    # -------------------------------------------------
    # BACKWARD COMPATIBLE METHOD (USED EVERYWHERE)
    # -------------------------------------------------
    def predict_ft(self, text: str):
        """
        Returns a single toxicity probability.
        Preference: Custom model > HF model
        """
        if not text or not text.strip():
            return {"prob": 0.0}

        if self.custom_pipeline:
            r = self.custom_pipeline(text)[0]
            return {"prob": self._to_prob(r)}

        # fallback
        r = self.hf_pipeline(text)[0]
        return {"prob": self._to_prob(r)}

    # -------------------------------------------------
    # NEW METHOD (FOR COMPARISON UI)
    # -------------------------------------------------
    def predict_both(self, text: str):
        """
        Returns toxicity from both models.
        """
        results = {"custom": None, "huggingface": None}

        if not text or not text.strip():
            return results

        if self.custom_pipeline:
            r = self.custom_pipeline(text)[0]
            results["custom"] = self._to_prob(r)

        if self.hf_pipeline:
            r = self.hf_pipeline(text)[0]
            results["huggingface"] = self._to_prob(r)

        return results

    # -------------------------------------------------
    # INTERNAL
    # -------------------------------------------------
    def _to_prob(self, result):
        label = result["label"].upper()
        score = float(result["score"])
        if label in ("LABEL_1", "TOXIC"):
            return score
        return 1.0 - score


# -------------------------------------------------
# CATEGORY
# -------------------------------------------------
def categorize_toxicity(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ["kill", "die", "murder", "threat"]):
        return "Threat"
    if any(w in t for w in ["hate", "idiot", "stupid", "dumb"]):
        return "Hate / Abuse"
    if any(w in t for w in ["fuck", "sex", "bitch"]):
        return "Sexual / Explicit"
    return "General Toxicity"


# -------------------------------------------------
# EXPLANATION
# -------------------------------------------------
def explain_prediction(text: str, prob: float, category: str) -> str:
    if prob >= 0.8:
        level = "highly toxic"
    elif prob >= 0.5:
        level = "moderately toxic"
    else:
        level = "low toxicity"

    return (
        f"The text is classified as {level} "
        f"and belongs to the '{category}' category."
    )
