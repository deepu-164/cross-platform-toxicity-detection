from ml.model_utils import ToxicityModels, categorize_toxicity, explain_prediction


def explain_text(text: str):
    if not text.strip():
        raise ValueError("Empty input")

    model = ToxicityModels()
    result = model.predict_ft(text)
    prob = result["prob"]
    category = categorize_toxicity(text)
    explanation = explain_prediction(text, prob, category)

    return {
        "probability": prob,
        "category": category,
        "explanation": explanation
    }
