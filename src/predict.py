"""Load the saved model and classify a message."""
import joblib

from src.train import MODEL_PATH


def load_model(path=MODEL_PATH) -> dict:
    """Only load model files you created yourself: Joblib files can execute code."""
    return joblib.load(path)


def predict_message(bundle: dict, message: str) -> dict:
    if not message or not message.strip():
        raise ValueError("Message is empty.")
    pipe = bundle["pipeline"]
    label = int(pipe.predict([message.strip()])[0])
    prob = None
    if hasattr(pipe, "predict_proba"):
        prob = float(pipe.predict_proba([message.strip()])[0, 1])
    return {"label": "spam" if label else "ham", "spam_probability": prob}
