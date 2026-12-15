import argparse
import json
from pathlib import Path

import pandas as pd

# parse arguments from command line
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

# Load the fine-grained validation search results
results_dir = root / "validation_multistride_fine"
best = pd.read_csv(results_dir / "best_per_method.csv").set_index("method")
all_results = pd.read_csv(results_dir / "dataset_metrics.csv")

# Rank configurations by event F1, using the false alarm rate as a tie-breaker
overall_best = all_results.sort_values(
    ["event_f1", "false_alarms_per_day"], ascending=[False, True]
).iloc[0]


def get_configuration(method):
    """Retrieve the best validation configuration for a given aggregation method."""
    row = best.loc[method]
    return {
        "method": method,
        "stride": int(row["stride"]),
        "threshold": float(row["threshold"]),
    }


# Retain the original CBraMod inference configuration and the best
# configurations for each aggregation method based on the fine-grained validation search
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

# Freeze the selected configurations for test and cross-dataset evaluation
output_path = root / "selected_configurations.json"
with output_path.open("w") as f:
    json.dump(configurations, f, indent=4)

print("=== Selected configurations ===")
print(json.dumps(configurations, indent=4))
print("\n=== Overall best validation configuration ===")
print(overall_best.to_string())
print("\nConfigurations saved to:", output_path)
