import argparse
import json
from pathlib import Path

import pandas as pd
from szcore_evaluation.evaluate import evaluate_dataset


def evaluate_configurations(
    annotations_dir, predictions_dir, configurations_path, output_dir
):
    """Evaluate selected inference configurations using the official SzCORE evaluator."""

    # Load the inference configurations previously selected during validation
    with configurations_path.open() as f:
        configurations = json.load(f)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_files = {
        path.relative_to(annotations_dir)
        for path in annotations_dir.rglob("*_events.tsv")
    }

    if not reference_files:
        raise ValueError("No reference annotations found.")
    results = []
    for name, config in configurations.items():
        hypothesis_dir = predictions_dir / name
        hypothesis_files = {
            path.relative_to(hypothesis_dir)
            for path in hypothesis_dir.rglob("*_events.tsv")
        }

        # Ensure that every reference recording has a corresponding
        # prediction file and that no additional predictions are present
        if reference_files != hypothesis_files:
            raise ValueError(f"Annotation files do not match for {name}.")
        print(f"\n=== Evaluating {name} ===")

        # Use the official SzCORE evaluator with subject-level macro-averaging.
        # Counts are accumulated across recordings within each subject before
        # computing subject-level metrics and averaging across subjects.
        scores = evaluate_dataset(
            reference=annotations_dir,
            hypothesis=hypothesis_dir,
            outFile=output_dir / f"{name}.json",
            avg_per_subject=True,
        )

        # Combine configuration parameters and evaluation metrics into a single row
        row = {"configuration": name, **config}
        for prefix in ["sample", "event"]:
            for metric, value in scores[f"{prefix}_results"].items():
                row[f"{prefix}_{metric}"] = value

        results.append(row)

    df = pd.DataFrame(results)

    # Distinguish false-positive events per day from false-positive
    # seconds per day, preserving their respective standard deviations
    df = df.rename(
        columns={
            "event_fpRate": "false_alarms_per_day",
            "event_fpRate_std": "false_alarms_per_day_std",
            "sample_fpRate": "false_positive_seconds_per_day",
            "sample_fpRate_std": "false_positive_seconds_per_day_std",
        }
    )

    # Save all official metrics for subsequent comparison across configurations
    df.to_csv(output_dir / "official_metrics.csv", index=False)

    # Select the principal metrics for the terminal summary
    display_columns = [
        "configuration",
        "method",
        "stride",
        "threshold",
        "sample_sensitivity",
        "sample_precision",
        "sample_f1",
        "event_sensitivity",
        "event_precision",
        "event_f1",
        "false_alarms_per_day",
    ]

    print("\n=== Official SzCORE results ===")
    print(df[display_columns].to_string(index=False))
    print("\nResults saved to:", output_dir)
    print("PASS: Official SzCORE evaluation completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--configurations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    evaluate_configurations(
        annotations_dir=args.annotations_dir,
        predictions_dir=args.predictions_dir,
        configurations_path=args.configurations,
        output_dir=args.output_dir,
    )
