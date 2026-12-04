"""Load the raw UCI file and apply the project's preprocessing."""
import csv
from pathlib import Path

import pandas as pd

from src.data_preprocessing import preprocess_data

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "SMSSpamCollection"


def load_clean_data(path: Path = RAW_PATH) -> pd.DataFrame:
    """Read the tab-separated file (quotes kept as text) and clean it."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    raw = pd.read_csv(path, sep="\t", header=None, names=["label", "message"],
                      quoting=csv.QUOTE_NONE, encoding="utf-8")
    print(f"Raw rows: {len(raw)}")
    df = preprocess_data(raw)
    df = df[df["message"] != ""].drop_duplicates(subset="message").reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    print(f"Rows after cleaning: {len(df)}")
    return df
