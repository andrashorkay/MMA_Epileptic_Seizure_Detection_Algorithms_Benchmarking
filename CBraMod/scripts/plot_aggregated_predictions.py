import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.preprocess_szcore_one import load_seizures


def plot_aggregated_predictions(predictions_path, events_path):
    """Compare second-level seizure probabilities across temporal aggregation methods."""

    df = pd.read_csv(predictions_path)
    seizures = load_seizures(events_path)
    methods = {
        "baseline": "Non-overlapping baseline",
        "last": "Last second",
        "centre": "Central second",
        "mean": "Mean aggregation",
        "maximum": "Maximum aggregation",
    }

    output_dir = predictions_path.parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Allocate one row per aggregation method, with complete and zoomed views
    fig, axes = plt.subplots(len(methods), 2, figsize=(16, 12), sharey=True)

    for i, (column, label) in enumerate(methods.items()):
        for j in range(2):
            ax = axes[i, j]

            # Represent second-level predictions as piecewise constant values.
            # Clip probabilities for visualisation on a logarithmic scale.
            ax.step(
                df["second"],
                df[column].clip(lower=1e-15),
                where="post",
                linewidth=1,
                label=label,
            )

            # Highlight reference seizure intervals, with a single legend entry
            for k, (start, end) in enumerate(seizures):
                ax.axvspan(
                    start,
                    end,
                    color="red",
                    alpha=0.15,
                    label="Actual seizure" if k == 0 else None,
                )
            ax.set_yscale("log")
            ax.set_ylim(1e-15, 1)
            ax.set_ylabel("Probability")
            ax.grid(alpha=0.2)
            ax.legend(loc="upper right")

            # Display the complete recording on the left and the seizure
            # intervals with 30 seconds of surrounding context on the right
            if j == 0:
                ax.set_xlim(0, len(df))
            elif seizures:
                start = seizures[0][0]
                end = seizures[-1][1]

                ax.set_xlim(max(0, start - 30), min(len(df), end + 30))

    axes[0, 0].set_title("Complete recording")
    axes[0, 1].set_title("Seizure interval — zoomed")
    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Time [s]")

    fig.suptitle("CBraMod temporal aggregation comparison")
    fig.tight_layout()
    output_path = output_dir / "aggregation_comparison.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print("Figure saved to:", output_path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    args = parser.parse_args()
    plot_aggregated_predictions(args.predictions, args.events)
