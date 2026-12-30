
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_DIR = Path("features")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    return train, val, test


def get_feature_columns(df):
    # Operation sequence features
    operation_cols = [
        c for c in df.columns if c.startswith("op_")
    ]

    # Graph structural features
    excluded = {
        "design", "syn_id", "and_count", "label"
    }

    graph_cols = [
        c for c in df.columns
        if c not in excluded and c not in operation_cols
    ]

    return graph_cols, operation_cols


def evaluate(model, X, y):
    pred = model.predict(X)

    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred),
    }


def main():
    print("Loading feature datasets...")
    train, val, test = load_data()

    graph_cols, operation_cols = get_feature_columns(train)
    full_cols = graph_cols + operation_cols

    print("Training samples:", len(train))
    print("Validation samples:", len(val))
    print("Test samples:", len(test))
    print("Graph features:", len(graph_cols))
    print("Operation features:", len(operation_cols))
    print("Total features:", len(full_cols))

    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()
    y_test = test["label"].to_numpy()

    # Experiment 1: operation-only vs graph + operation
    # Experiment 2: Linear Regression vs Random Forest

    experiments = {
        "LR_OperationOnly": (
            make_pipeline(
                StandardScaler(),
                LinearRegression()
            ),
            operation_cols
        ),

        "LR_GraphPlusOperation": (
            make_pipeline(
                StandardScaler(),
                LinearRegression()
            ),
            full_cols
        ),

        "RF_GraphPlusOperation": (
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            full_cols
        ),
    }

    results = []
    trained_models = {}

    for name, (model, columns) in experiments.items():
        print(f"\nTraining {name}...")

        X_train = train[columns].to_numpy(dtype=np.float64)
        X_val = val[columns].to_numpy(dtype=np.float64)

        model.fit(X_train, y_train)

        metrics = evaluate(model, X_val, y_val)

        results.append({
            "Model": name,
            "Features": len(columns),
            **metrics
        })

        trained_models[name] = model

        print(
            f"Validation MAE: {metrics['MAE']:.4f}, "
            f"RMSE: {metrics['RMSE']:.4f}, "
            f"R2: {metrics['R2']:.4f}"
        )

    # Select the best model using validation RMSE only
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("RMSE")

    print("\n=== Validation Comparison ===")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        MODEL_DIR / "validation_results.csv",
        index=False
    )

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    best_columns = experiments[best_name][1]

    # Evaluate the selected model on the untouched test set
    X_test = test[best_columns].to_numpy(dtype=np.float64)
    test_metrics = evaluate(best_model, X_test, y_test)

    print("\n=== Final Test Result ===")
    print("Selected model:", best_name)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    joblib.dump(
        {
            "model": best_model,
            "features": best_columns,
            "model_name": best_name,
        },
        MODEL_DIR / "best_model.pkl"
    )

    pd.DataFrame([{
        "Model": best_name,
        **test_metrics
    }]).to_csv(
        MODEL_DIR / "test_results.csv",
        index=False
    )

    print("\nModel training completed!")
    print("Results saved in:", MODEL_DIR)


if __name__ == "__main__":
    main()
