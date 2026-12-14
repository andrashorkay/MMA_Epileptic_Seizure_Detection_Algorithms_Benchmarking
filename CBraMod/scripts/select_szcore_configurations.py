import argparse
import json
from pathlib import Path

import pandas as pd


parser = argparse.ArgumentParser(
    description="Select optimal SzCORE validation configurations."
)

parser.add_argument(
    "--run-dir",
    type=Path,
    required=True,
    help="Directory containing the results of the training run.",
)
args = parser.parse_args()
root = args.run_dir
results_dir = root / "validation_multistride_fine"
best = pd.read_csv(results_dir / "best_per_method.csv").set_index("method")
all_results = pd.read_csv(results_dir / "dataset_metrics.csv")

# Select the overall best validation configuration
overall_best = all_results.sort_values(
    ["event_f1", "false_alarms_per_day"], ascending=[False, True]
).iloc[0]


def get_configuration(method):
    row = best.loc[method]
    return {
        "method": method,
        "stride": int(row["stride"]),
        "threshold": float(row["threshold"]),
    }


configurations = {
    "original_baseline": {
        "method": "baseline",
        "stride": 10,
        "threshold": 0.5,
    },
    "optimised_baseline": get_configuration("baseline"),
    "optimised_centre": get_configuration("centre"),
    "optimised_mean": get_configuration("mean"),
}

output_path = root / "selected_configurations.json"
with output_path.open("w") as f:
    json.dump(configurations, f, indent=4)

print("=== Selected configurations ===")
print(json.dumps(configurations, indent=4))
print("\n=== Overall best validation configuration ===")
print(overall_best.to_string())
print("\nConfigurations saved to:", output_path)
