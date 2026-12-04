

import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/SMSSpamCollection")
OUTPUT_PATH = Path("data/processed_sms.csv")

def load_data():
    df = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"]
    )
    return df

def preprocess_data(df):
    df = df.dropna()
    df = df.drop_duplicates().reset_index(drop=True)

    df["label"] = df["label"].map({
        "ham": 0,
        "spam": 1
    })

    df["message"] = df["message"].astype(str).str.strip()
    df = df.dropna(subset=["label"])

    return df

def main():
    df = load_data()
    print("Original dataset:", df.shape)

    df = preprocess_data(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Processed dataset:", df.shape)
    print("\nClass distribution:")
    print(df["label"].value_counts())
    print("\nSaved to:", OUTPUT_PATH)

if __name__ == "__main__":
    main()