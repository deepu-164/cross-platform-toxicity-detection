#!/usr/bin/env python3
import sys
from pathlib import Path

# ---------------- PATH FIX ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.model_utils import ToxicityModels, categorize_toxicity, explain_prediction


def main():
    # --------- USER INPUT ----------
    text = input("✏️ Enter a word or sentence: ").strip()

    if not text:
        print("❌ No input provided.")
        sys.exit(1)

    # --------- LOAD MODEL ----------
    model = ToxicityModels()

    # --------- PREDICTION ----------
    result = model.predict_ft(text)
    prob = result.get("prob", 0.0)

    # --------- CATEGORY ----------
    category = categorize_toxicity(text)

    # --------- EXPLANATION ----------
    # IMPORTANT: positional arguments (text, prob, category)
    explanation = explain_prediction(text, prob, category)

    # --------- OUTPUT ----------
    print("\n📊 TOXICITY PREDICTION RESULT")
    print("-" * 50)
    print(f"Input Text          : {text}")
    print(f"Toxicity Probability: {prob:.3f}")
    print(f"Toxicity Category   : {category}")
    print(f"Explanation         : {explanation}")
    print("-" * 50)


if __name__ == "__main__":
    main()
