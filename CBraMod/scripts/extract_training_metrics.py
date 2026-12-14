import argparse
import re
from pathlib import Path

import pandas as pd


def extract_training_metrics(results_dir):
    results_dir = Path(results_dir)
    log = (results_dir / "training.log").read_text()

    pattern = (
        r"Epoch (\d+) : "
        r"Training Loss: ([\d.eE+-]+), "
        r"acc: ([\d.eE+-]+), "
        r"pr_auc: ([\d.eE+-]+), "
        r"roc_auc: ([\d.eE+-]+), "
        r"LR: ([\d.eE+-]+), "
        r"Time elapsed ([\d.eE+-]+) mins"
        r"\s*\[\[\s*(\d+)\s+(\d+)\s*\]"
        r"\s*\[\s*(\d+)\s+(\d+)\s*\]\]"
    )

    columns = [
        "epoch",
        "training_loss",
        "balanced_accuracy",
        "pr_auc",
        "roc_auc",
        "learning_rate",
        "time_minutes",
        "tn",
        "fp",
        "fn",
        "tp",
    ]

    df = pd.DataFrame(
        re.findall(pattern, log),
        columns=columns,
    )

    if df.empty:
        raise ValueError("No epoch metrics found in the log.")

    df = df.apply(pd.to_numeric)
    df = df.sort_values("epoch").reset_index(drop=True)

    if df["epoch"].duplicated().any():
        raise ValueError("Duplicate epochs found in the log.")

    # Additional metrics derived from the confusion matrix
    df["sensitivity"] = df["tp"] / (df["tp"] + df["fn"])
    df["specificity"] = df["tn"] / (df["tn"] + df["fp"])
    df["precision"] = df["tp"] / (df["tp"] + df["fp"])
    df["f1_score"] = (
        2 * df["tp"] /
        (2 * df["tp"] + df["fp"] + df["fn"])
    )
    df["accuracy"] = (
        (df["tp"] + df["tn"]) /
        (df["tp"] + df["tn"] + df["fp"] + df["fn"])
    )

    output_path = results_dir / "training_metrics.csv"
    df.to_csv(output_path, index=False)

    print(f"Extracted epochs: {len(df)}")
    print(f"Total epoch time: {df['time_minutes'].sum() / 60:.2f} hours")
    print(f"Metrics saved to: {output_path}")

    print("\nBest epoch according to validation ROC-AUC:")
    print(df.loc[df["roc_auc"].idxmax()].to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()

    extract_training_metrics(args.results_dir)
