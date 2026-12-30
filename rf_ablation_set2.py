
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. 設定
# ==========================================

DATA_DIR = Path("features_set2")
OUTPUT_DIR = Path("models_set2")

OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
N_ESTIMATORS = 300
MIN_SAMPLES_LEAF = 2


# ==========================================
# 2. 載入資料
# ==========================================

print("Loading datasets...")

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "val.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))


# ==========================================
# 3. 區分特徵
# ==========================================

excluded = {
    "design",
    "syn_id",
    "and_count",
    "label"
}

operation_cols = [
    col for col in train.columns
    if col.startswith("op_")
]

graph_cols = [
    col for col in train.columns
    if col not in excluded and col not in operation_cols
]

full_cols = graph_cols + operation_cols

print("\nFeature configuration:")
print("Graph features:", len(graph_cols))
print("Operation features:", len(operation_cols))
print("Combined features:", len(full_cols))


# ==========================================
# 4. 評估函式
# ==========================================

def evaluate(model, dataset, columns, split_name):

    X = dataset[columns].to_numpy(dtype=np.float64)
    y = dataset["label"].to_numpy(dtype=np.float64)

    predictions = model.predict(X)

    return {
        "Split": split_name,
        "MAE": mean_absolute_error(y, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y, predictions)
        ),
        "R2": r2_score(y, predictions)
    }


# ==========================================
# 5. 建立兩個相同設定的 RF 模型
# ==========================================

experiments = {
    "RF_OperationOnly": operation_cols,
    "RF_GraphPlusOperation": full_cols
}

results = []
models = {}

for model_name, columns in experiments.items():

    print("\n================================")
    print("Training:", model_name)
    print("Features:", len(columns))
    print("================================")

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    X_train = train[columns].to_numpy(dtype=np.float64)
    y_train = train["label"].to_numpy(dtype=np.float64)

    model.fit(X_train, y_train)

    models[model_name] = model

    # Validation and test evaluation
    for dataset, split_name in [
        (val, "Validation"),
        (test, "Test")
    ]:

        metrics = evaluate(
            model,
            dataset,
            columns,
            split_name
        )

        row = {
            "Model": model_name,
            "Features": len(columns),
            **metrics
        }

        results.append(row)

        print(
            f"{split_name} | "
            f"MAE: {metrics['MAE']:.6f} | "
            f"RMSE: {metrics['RMSE']:.6f} | "
            f"R2: {metrics['R2']:.6f}"
        )

    # Save model
    joblib.dump(
        {
            "model": model,
            "features": columns,
            "model_name": model_name
        },
        OUTPUT_DIR / f"{model_name}.pkl"
    )


# ==========================================
# 6. 儲存實驗結果
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "rf_ablation_results.csv",
    index=False
)

print("\n================================")
print("RF Ablation Experiment Results")
print("================================")

print(
    results_df.to_string(index=False)
)


# ==========================================
# 7. 繪製 Test RMSE 比較圖
# ==========================================

test_results = results_df[
    results_df["Split"] == "Test"
]

plt.figure(figsize=(9, 5))

plt.bar(
    test_results["Model"],
    test_results["RMSE"]
)

plt.ylabel("RMSE (Lower is Better)")
plt.title("Random Forest: Operation Only vs Graph + Operation")
plt.xticks(rotation=10)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rf_ablation_rmse.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAblation experiment completed!")
print("Results saved in:", OUTPUT_DIR)
