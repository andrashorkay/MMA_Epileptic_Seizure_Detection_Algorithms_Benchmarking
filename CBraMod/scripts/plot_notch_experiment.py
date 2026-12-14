from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


INPUT_DIR = Path("results/chbmit_run01/diagnostics")
OUTPUT_DIR = INPUT_DIR / "notch_filtering"

GROUPS = [
    ("79", "False positive", "False positives", 20),
    ("79", "True negative", "True negatives", 20),
    ("72", "True positive", "True positives", 26),
    ("72", "False negative", "False negatives", 44),
    ("72", "True negative", "True negatives", 20),
]

BEFORE_COLOUR = "#4C78A8"
AFTER_COLOUR = "#54A24B"


def load_results():
    results = []

    for patient in ["79", "72"]:
        path = (
            INPUT_DIR
            / f"seizeit_sub{patient}_notch_experiment.csv"
        )

        df = pd.read_csv(path)
        df["patient"] = patient

        results.append(df)

    combined = pd.concat(results, ignore_index=True)

    required_columns = [
        "logit_before",
        "logit_after",
        "score_before",
        "score_after",
        "std_before",
        "std_after",
    ]

    if not np.isfinite(
        combined[required_columns].to_numpy()
    ).all():
        raise ValueError("Invalid values in notch experiment.")

    for patient, group, _, expected_count in GROUPS:
        selected = combined[
            (combined["patient"] == patient)
            & (combined["group"] == group)
        ]

        if len(selected) != expected_count:
            raise ValueError(
                f"Unexpected number of windows: "
                f"patient {patient}, {group}"
            )

    return combined


def plot_paired_comparison(
    results,
    before_column,
    after_column,
    ylabel,
    title,
    filename,
    threshold=None,
    logarithmic=False,
):
    fig, axes = plt.subplots(
        1, 5,
        figsize=(15, 5.5),
        sharey=True,
    )

    rng = np.random.default_rng(3407)

    for ax, (patient, group, label, _) in zip(
        axes, GROUPS
    ):
        selected = results[
            (results["patient"] == patient)
            & (results["group"] == group)
        ]

        before = selected[before_column].to_numpy()
        after = selected[after_column].to_numpy()

        jitter = rng.uniform(
            -0.08, 0.08, len(selected)
        )

        # Connect measurements from the same EEG window.
        for j in range(len(selected)):
            ax.plot(
                [jitter[j], 1 + jitter[j]],
                [before[j], after[j]],
                color="grey",
                alpha=0.3,
                linewidth=0.8,
                zorder=1,
            )

        ax.scatter(
            jitter,
            before,
            color=BEFORE_COLOUR,
            alpha=0.65,
            s=18,
            zorder=2,
        )

        ax.scatter(
            1 + jitter,
            after,
            color=AFTER_COLOUR,
            alpha=0.65,
            s=18,
            zorder=2,
        )

        # Highlight the median before and after filtering.
        ax.plot(
            [0, 1],
            [np.median(before), np.median(after)],
            color="black",
            marker="D",
            linewidth=2,
            markersize=6,
            zorder=3,
        )

        if threshold is not None:
            ax.axhline(
                threshold,
                color="red",
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
            )

        if logarithmic:
            ax.set_yscale("log")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Before", "After"])
        ax.set_xlim(-0.3, 1.3)

        ax.set_title(
            f"Patient {patient}\n"
            f"{label}\n"
            f"(n={len(selected)})"
        )

        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel(ylabel)

    fig.suptitle(
        title,
        fontweight="bold",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {path}")


def calculate_summary(results):
    summary = []

    for patient, group, _, _ in GROUPS:
        selected = results[
            (results["patient"] == patient)
            & (results["group"] == group)
        ]

        summary.append({
            "patient": patient,
            "group": group,
            "windows": len(selected),

            "positive_before": (
                selected["score_before"] > 0.5
            ).sum(),

            "positive_after": (
                selected["score_after"] > 0.5
            ).sum(),

            "median_logit_before":
                selected["logit_before"].median(),

            "median_logit_after":
                selected["logit_after"].median(),

            "median_logit_change": (
                selected["logit_after"]
                - selected["logit_before"]
            ).median(),

            "median_std_before":
                selected["std_before"].median(),

            "median_std_after":
                selected["std_after"].median(),

            "median_std_reduction_percent": (
                100 * (
                    1 - selected["std_after"]
                    / selected["std_before"]
                )
            ).median(),
        })

    return pd.DataFrame(summary)


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = load_results()

    plot_paired_comparison(
        results,
        before_column="logit_before",
        after_column="logit_after",
        ylabel="Model logit",
        title="Effect of 50 Hz notch filtering on model predictions",
        filename="notch_filtering_logits.png",
        threshold=0,
    )

    plot_paired_comparison(
        results,
        before_column="std_before",
        after_column="std_after",
        ylabel="EEG standard deviation (µV)",
        title="Effect of 50 Hz notch filtering on EEG amplitude",
        filename="notch_filtering_amplitude.png",
        logarithmic=True,
    )

    summary = calculate_summary(results)

    summary.to_csv(
        OUTPUT_DIR / "notch_filtering_summary.csv",
        index=False,
    )

    print("\n=== Notch filtering summary ===")
    print(summary.to_string(index=False))

    print("\nPASS: Notch filtering plots generated.")


if __name__ == "__main__":
    main()
