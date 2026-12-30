
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. Paths
# ==========================================

OUTPUT_DIR = Path("final_results")
OUTPUT_DIR.mkdir(exist_ok=True)

SOURCES = [
    ("set1", Path("models/rf_ablation_results.csv")),
    ("set2", Path("models_set2/rf_ablation_results.csv")),
    ("set2_normalized", Path("models_set2_norm/normalized_results.csv")),
]

name_map = {
    "RF_OperationOnly": "Operation Only",
    "RF_GraphPlusOperation": "Raw Graph + Operation",
    "RF_NormalizedGraphPlusOperation":
        "Normalized Graph + Operation",
}


# ==========================================
# 2. Load experiment results
# ==========================================

all_results = []

for dataset_name, path in SOURCES:

    if not path.exists():
        print("Warning: missing file:", path)
        continue

    df = pd.read_csv(path)

    df["Dataset"] = dataset_name
    df["Model"] = df["Model"].map(
        lambda x: name_map.get(x, x)
    )

    df["Split"] = df["Split"].str.lower()

    all_results.append(df)


if not all_results:
    raise FileNotFoundError("No experiment result files found.")


summary = pd.concat(
    all_results,
    ignore_index=True
)

summary = summary[
    [
        "Dataset",
        "Split",
        "Model",
        "Features",
        "MAE",
        "RMSE",
        "R2"
    ]
]

summary.to_csv(
    OUTPUT_DIR / "experiment_summary.csv",
    index=False
)


# ==========================================
# 3. Save final test comparison
# ==========================================

test_summary = summary[
    summary["Split"] == "test"
].copy()

test_summary.to_csv(
    OUTPUT_DIR / "final_test_comparison.csv",
    index=False
)

print("\n=== Final Test Comparison ===")
print(test_summary.to_string(index=False))


# ==========================================
# 4. Plot set1 Test RMSE
# ==========================================

for dataset_name, filename, title in [
    ("set1", "set1_test_rmse.png",
     "Set1: Test RMSE Comparison"),

    ("set2", "set2_test_rmse.png",
     "Set2: Test RMSE Comparison"),
    ("set2_normalized", "set2_normalized_test_rmse.png",
     "Set2: Normalized Graph Feature Comparison"),
]:

    part = test_summary[
        test_summary["Dataset"] == dataset_name
    ]

    if part.empty:
        continue

    plt.figure(figsize=(9, 5))

    plt.bar(
        part["Model"],
        part["RMSE"]
    )

    plt.ylabel("RMSE (Lower is Better)")
    plt.title(title)
    plt.xticks(rotation=12, ha="right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 5. Save Linear Regression vs RF comparison
# ==========================================

lr_path = Path("models/validation_results.csv")

if lr_path.exists():

    lr_results = pd.read_csv(lr_path)

    lr_results["Model"] = lr_results["Model"].map({
        "LR_OperationOnly": "LR Operation Only",
        "LR_GraphPlusOperation":
            "LR Graph + Operation",
        "RF_GraphPlusOperation":
            "RF Graph + Operation"
    })

    lr_results.to_csv(
        OUTPUT_DIR / "set1_model_comparison.csv",
        index=False
    )


print("\n================================")
print("Final summary completed!")
print("================================")

print("Output directory:", OUTPUT_DIR)

print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print("-", path.name)
