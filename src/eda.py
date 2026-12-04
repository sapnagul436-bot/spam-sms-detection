"""Exploratory data analysis. Saves figures and a summary to reports/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer

from src.data import ROOT, load_clean_data

REPORTS = ROOT / "reports"


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    df = load_clean_data()
    df["length"] = df["message"].str.len()
    df["words"] = df["message"].str.split().str.len()

    summary = df.groupby("label")[["length", "words"]].describe().T
    summary.to_csv(REPORTS / "eda_summary.csv")
    print(df["label"].value_counts())

    ax = df["label"].map({0: "ham", 1: "spam"}).value_counts().plot.bar(rot=0)
    ax.set(title="Class distribution", xlabel="", ylabel="Messages")
    plt.tight_layout()
    plt.savefig(REPORTS / "class_distribution.png", dpi=150)
    plt.close()

    for label, name in ((0, "ham"), (1, "spam")):
        plt.hist(df.loc[df["label"] == label, "length"], bins=40, alpha=0.6, label=name, density=True)
    plt.title("Message length by class")
    plt.xlabel("Characters")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "message_length.png", dpi=150)
    plt.close()

    for label, name in ((0, "ham"), (1, "spam")):
        vec = CountVectorizer(stop_words="english")
        counts = vec.fit_transform(df.loc[df["label"] == label, "message"]).sum(axis=0).A1
        top = sorted(zip(counts, vec.get_feature_names_out()))[-15:]
        plt.barh([w for _, w in top], [c for c, _ in top])
        plt.title(f"Top words: {name}")
        plt.tight_layout()
        plt.savefig(REPORTS / f"top_words_{name}.png", dpi=150)
        plt.close()
    print("EDA saved to", REPORTS)


if __name__ == "__main__":
    main()
