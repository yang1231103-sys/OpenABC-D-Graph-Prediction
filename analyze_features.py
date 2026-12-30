
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline


# ==========================================
# 1. 設定路徑
# ==========================================

MODEL_PATH = Path("models/best_model.pkl")
OUTPUT_DIR = Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. 載入模型
# ==========================================

print("Loading trained model...")

saved = joblib.load(MODEL_PATH)

model = saved["model"]
feature_names = saved["features"]
model_name = saved["model_name"]

print("Selected model:", model_name)


# ==========================================
# 3. 取得 Random Forest 模型
# ==========================================

if isinstance(model, RandomForestRegressor):

    rf = model

elif isinstance(model, Pipeline):

    # 從 Pipeline 取得 Random Forest
    rf = model.named_steps["randomforestregressor"]

else:

    raise TypeError(
        f"Unsupported model type: {type(model)}"
    )

print("Model type:", type(rf).__name__)


# ==========================================
# 4. 計算特徵重要性
# ==========================================

print("\nCalculating feature importance...")

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n=== Top 20 Important Features ===")

print(
    importance.head(20).to_string(index=False)
)

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)


# ==========================================
# 5. 繪製 Top 20 特徵重要性
# ==========================================

top20 = importance.head(20).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    top20["Feature"],
    top20["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Random Forest - Top 20 Feature Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 6. 分析特徵群組重要性
# ==========================================

graph_prefixes = (
    "node_",
    "edge_",
    "average_",
    "maximum_",
    "row0_",
    "row1_",
    "inverted_",
    "normal_",
    "ninv_",
    "dag_"
)

graph_mask = importance["Feature"].str.startswith(
    graph_prefixes
)

operation_mask = importance["Feature"].str.startswith("op_")


graph_importance = importance.loc[
    graph_mask, "Importance"
].sum()

operation_importance = importance.loc[
    operation_mask, "Importance"
].sum()


print("\n=== Group Importance ===")

print(f"Graph features:     {graph_importance:.6f}")
print(f"Operation features: {operation_importance:.6f}")


# ==========================================
# 7. 儲存群組重要性
# ==========================================

group_df = pd.DataFrame({
    "Feature Group": [
        "Graph",
        "Operation"
    ],
    "Importance": [
        graph_importance,
        operation_importance
    ]
})

group_df.to_csv(
    OUTPUT_DIR / "feature_group_importance.csv",
    index=False
)


# ==========================================
# 8. 繪製群組重要性圖
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    group_df["Feature Group"],
    group_df["Importance"]
)

plt.ylabel("Total Feature Importance")
plt.title("Graph Features vs Operation Features")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_group_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 9. 完成
# ==========================================

print("\n================================")
print("Feature importance analysis completed!")
print("================================")

print("\nGenerated files:")

print("1. models/feature_importance.csv")
print("2. models/feature_importance.png")
print("3. models/feature_group_importance.csv")
print("4. models/feature_group_importance.png")
