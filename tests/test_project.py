import pandas as pd
import pytest

from src.data import load_clean_data
from src.data_preprocessing import preprocess_data
from src.features import clean_text
from src.predict import load_model, predict_message
from src.train import train

HAM = ["are we meeting for lunch", "see you at home tonight", "can you send the notes",
       "happy birthday have a great day", "i will call you after class"]
SPAM = ["win a free prize now", "claim your cash reward today", "free entry text to win",
        "urgent you won a lottery", "cheap loan offer reply now"]


@pytest.fixture
def sample():
    rows = [(label, f"{text} {i}x{'a' * i}") for i in range(1, 9)
            for label, texts in ((0, HAM), (1, SPAM)) for text in texts]
    return pd.DataFrame(rows, columns=["label", "message"])


def test_preprocess_maps_labels_and_removes_duplicates():
    df = pd.DataFrame({"label": ["ham", "ham", "spam", "other"],
                       "message": ["hi", "hi", " win ", "x"]})
    out = preprocess_data(df)
    assert out["label"].tolist() == [0, 1]
    assert out["message"].tolist() == ["hi", "win"]


def test_clean_text():
    assert clean_text("Visit WWW.x.com  NOW 123") == "visit urltoken now numtoken"


def test_loader_keeps_lines_with_quotes(tmp_path):
    path = tmp_path / "sms"
    path.write_text('ham\t"unclosed quote\nspam\twin now\n', encoding="utf-8")
    assert len(load_clean_data(path)) == 2


def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_clean_data(tmp_path / "none")


def test_train_save_and_predict(sample, tmp_path):
    model_path = tmp_path / "m.joblib"
    results = train(sample, model_path, tmp_path / "reports")
    assert len(results) == 4
    assert results[["accuracy", "precision", "recall", "f1", "roc_auc"]].stack().between(0, 1).all()
    bundle = load_model(model_path)
    assert predict_message(bundle, "free prize win now")["label"] in {"ham", "spam"}
    with pytest.raises(ValueError):
        predict_message(bundle, "   ")
