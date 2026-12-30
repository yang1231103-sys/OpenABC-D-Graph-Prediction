
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. 設定路徑
# ==========================================

DATA_PATH = Path("features_set2/test.csv")
MODEL_DIR = Path("models_set2")

MODEL_NAMES = [
    "RF_OperationOnly",
    "RF_GraphPlusOperation"
]


# ==========================================
# 2. 載入測試資料
# ==========================================

print("Loading set2 test data...")

test = pd.read_csv(DATA_PATH)

print("Test samples:", len(test))
print("Test designs:", test["design"].nunique())

print("\nTest design distribution:")
print(test["design"].value_counts().to_string())


# ==========================================
# 3. 逐模型進行預測
# ==========================================

all_results = []

for model_name in MODEL_NAMES:

    print("\n================================")
    print("Analyzing:", model_name)
    print("================================")

    saved = joblib.load(
        MODEL_DIR / f"{model_name}.pkl"
    )

    model = saved["model"]
    features = saved["features"]

    X = test[features].to_numpy(dtype=np.float64)
    y = test["label"].to_numpy(dtype=np.float64)

    predictions = model.predict(X)

    # Global evaluation
    global_mae = mean_absolute_error(y, predictions)

    global_rmse = np.sqrt(
        mean_squared_error(y, predictions)
    )

    global_r2 = r2_score(y, predictions)

    print("\nOverall Test Results:")
    print(f"MAE:  {global_mae:.6f}")
    print(f"RMSE: {global_rmse:.6f}")
    print(f"R2:   {global_r2:.6f}")

    # Store predictions
    result = test[["design", "syn_id", "label"]].copy()
    result["prediction"] = predictions
    result["error"] = predictions - y
    result["absolute_error"] = np.abs(result["error"])
    result["squared_error"] = result["error"] ** 2
    result["Model"] = model_name

    all_results.append(result)


# ==========================================
# 4. 合併模型預測結果
# ==========================================

prediction_df = pd.concat(
    all_results,
    ignore_index=True
)

prediction_df.to_csv(
    MODEL_DIR / "set2_predictions.csv",
    index=False
)


# ==========================================
# 5. 計算每個電路的評估指標
# ==========================================

summary = []

for (model_name, design), group in prediction_df.groupby(
    ["Model", "design"]
):

    y_true = group["label"].to_numpy()
    y_pred = group["prediction"].to_numpy()

    summary.append({
        "Model": model_name,
        "Design": design,
        "Samples": len(group),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred)
    })


summary_df = pd.DataFrame(summary)

summary_df = summary_df.sort_values(
    ["Design", "Model"]
)

print("\n================================")
print("Per-Design Test Results")
print("================================")

print(
    summary_df.to_string(index=False)
)

summary_df.to_csv(
    MODEL_DIR / "set2_per_design_results.csv",
    index=False
)


# ==========================================
# 6. 比較每個電路的兩種模型
# ==========================================

pivot = summary_df.pivot(
    index="Design",
    columns="Model",
    values="RMSE"
)

pivot["RMSE_Difference"] = (
    pivot["RF_GraphPlusOperation"]
    - pivot["RF_OperationOnly"]
)

pivot = pivot.sort_values(
    "RMSE_Difference",
    ascending=False
)

print("\n================================")
print("Per-Design RMSE Difference")
print("================================")

print(
    pivot.to_string()
)

pivot.to_csv(
    MODEL_DIR / "set2_design_comparison.csv"
)


print("\nAnalysis completed!")

print("Generated files:")
print("- set2_predictions.csv")
print("- set2_per_design_results.csv")
print("- set2_design_comparison.csv")
