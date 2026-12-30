
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. Settings
# ==========================================

DATA_DIR = Path("features_set2")
FEATURE_DIR = Path("features_set2_norm")
MODEL_DIR = Path("models_set2_norm")

FEATURE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
N_ESTIMATORS = 300
MIN_SAMPLES_LEAF = 2


# ==========================================
# 2. Normalized graph feature extraction
# ==========================================

NORMALIZED_GRAPH_COLS = [
    "node_type_0_ratio",
    "node_type_1_ratio",
    "node_type_2_ratio",
    "inverted_edge_ratio",
    "edge_per_node",
    "maximum_degree_ratio",
    "maximum_row1_degree_ratio",
    "dag_depth_ratio"
]


def normalize_graph_features(df):

    df = df.copy()

    node_count = df["node_count"].clip(lower=1)
    edge_count = df["edge_count"].clip(lower=1)

    # Node type proportions
    df["node_type_0_ratio"] = (
        df["node_type_0_count"] / node_count
    )

    df["node_type_1_ratio"] = (
        df["node_type_1_count"] / node_count
    )

    df["node_type_2_ratio"] = (
        df["node_type_2_count"] / node_count
    )

    # Edge proportions
    df["inverted_edge_ratio"] = (
        df["inverted_edge_count"] / edge_count
    )

    # Graph connectivity
    df["edge_per_node"] = (
        edge_count / node_count
    )

    # Degree normalization
    df["maximum_degree_ratio"] = (
        df["maximum_degree"] / node_count
    )

    df["maximum_row1_degree_ratio"] = (
        df["maximum_row1_degree"] / node_count
    )

    # DAG depth normalization
    df["dag_depth_ratio"] = (
        df["dag_longest_path"] / node_count
    )

    return df


# ==========================================
# 3. Load and transform datasets
# ==========================================

print("Loading set2 datasets...")

datasets = {}

for role in ["train", "val", "test"]:

    df = pd.read_csv(DATA_DIR / f"{role}.csv")

    df = normalize_graph_features(df)

    operation_cols = [
        c for c in df.columns
        if c.startswith("op_")
    ]

    selected_cols = [
        "design",
        "syn_id",
        "and_count",
        "label"
    ] + NORMALIZED_GRAPH_COLS + operation_cols

    df = df[selected_cols]

    df.to_csv(
        FEATURE_DIR / f"{role}.csv",
        index=False
    )

    datasets[role] = df

    print(
        f"{role}: {len(df)} samples, "
        f"{len(df.columns)} columns"
    )


# ==========================================
# 4. Define feature configurations
# ==========================================

train = datasets["train"]

operation_cols = [
    c for c in train.columns
    if c.startswith("op_")
]

# Original graph features
original_train = pd.read_csv(
    DATA_DIR / "train.csv"
)

excluded = {
    "design",
    "syn_id",
    "and_count",
    "label"
}

original_operation_cols = [
    c for c in original_train.columns
    if c.startswith("op_")
]

original_graph_cols = [
    c for c in original_train.columns
    if c not in excluded
    and c not in original_operation_cols
]

experiments = {
    "RF_OperationOnly": operation_cols,

    "RF_NormalizedGraphPlusOperation":
        NORMALIZED_GRAPH_COLS + operation_cols
}


# ==========================================
# 5. Evaluation
# ==========================================

def evaluate(model, df, columns, role):

    X = df[columns].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=np.float64)

    pred = model.predict(X)

    return {
        "Split": role,
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred)
    }


results = []
trained_models = {}


# ==========================================
# 6. Train operation-only and normalized models
# ==========================================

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

    X_train = train[columns].to_numpy(
        dtype=np.float64
    )

    y_train = train["label"].to_numpy(
        dtype=np.float64
    )

    model.fit(X_train, y_train)

    trained_models[model_name] = model

    for role in ["val", "test"]:

        metrics = evaluate(
            model,
            datasets[role],
            columns,
            role
        )

        results.append({
            "Model": model_name,
            "Features": len(columns),
            **metrics
        })

        print(
            f"{role.upper()} | "
            f"MAE: {metrics['MAE']:.6f} | "
            f"RMSE: {metrics['RMSE']:.6f} | "
            f"R2: {metrics['R2']:.6f}"
        )

    joblib.dump(
        {
            "model": model,
            "features": columns,
            "model_name": model_name
        },
        MODEL_DIR / f"{model_name}.pkl"
    )


# ==========================================
# 7. Save results
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    MODEL_DIR / "normalized_results.csv",
    index=False
)

print("\n================================")
print("Normalized Graph Experiment Results")
print("================================")

print(results_df.to_string(index=False))

print("\nExperiment completed!")

print("Results saved in:", MODEL_DIR)
