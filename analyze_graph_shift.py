
from pathlib import Path

import pandas as pd


# ==========================================
# 1. 設定
# ==========================================

DATA_DIR = Path("features_set2")
OUTPUT_DIR = Path("models_set2")
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. 載入資料
# ==========================================

print("Loading set2 datasets...")

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "val.csv")
test = pd.read_csv(DATA_DIR / "test.csv")


# ==========================================
# 3. 找出圖論特徵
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

print("Graph features:", len(graph_cols))


# ==========================================
# 4. 每個電路只保留一筆圖特徵
# ==========================================

train_graph = (
    train[["design"] + graph_cols]
    .drop_duplicates(subset="design")
    .set_index("design")
)

test_graph = (
    test[["design"] + graph_cols]
    .drop_duplicates(subset="design")
    .set_index("design")
)

print("Training designs:", len(train_graph))
print("Testing designs:", len(test_graph))


# ==========================================
# 5. 計算訓練集的特徵範圍
# ==========================================

train_min = train_graph[graph_cols].min()
train_max = train_graph[graph_cols].max()

test_min = test_graph[graph_cols].min()
test_max = test_graph[graph_cols].max()


# ==========================================
# 6. 判斷測試電路是否超出訓練範圍
# ==========================================

outside = (
    test_graph[graph_cols].lt(train_min)
    | test_graph[graph_cols].gt(train_max)
)

range_results = []

for feature in graph_cols:

    range_results.append({
        "Feature": feature,
        "Train_Min": train_min[feature],
        "Train_Max": train_max[feature],
        "Test_Min": test_min[feature],
        "Test_Max": test_max[feature],
        "Test_Designs_Outside_Range": int(
            outside[feature].sum()
        )
    })


range_df = pd.DataFrame(range_results)

range_df = range_df.sort_values(
    "Test_Designs_Outside_Range",
    ascending=False
)


# ==========================================
# 7. 每個測試電路超出範圍的特徵數
# ==========================================

design_results = []

for design in test_graph.index:

    exceeded = outside.loc[design]
    exceeded_features = exceeded[
        exceeded
    ].index.tolist()

    design_results.append({
        "Design": design,
        "Outside_Feature_Count": len(exceeded_features),
        "Total_Graph_Features": len(graph_cols),
        "Outside_Features": ", ".join(
            exceeded_features
        )
    })


design_df = pd.DataFrame(design_results)

design_df = design_df.sort_values(
    "Outside_Feature_Count",
    ascending=False
)


# ==========================================
# 8. 輸出結果
# ==========================================

range_df.to_csv(
    OUTPUT_DIR / "graph_feature_range.csv",
    index=False
)

design_df.to_csv(
    OUTPUT_DIR / "graph_shift_by_design.csv",
    index=False
)


print("\n================================")
print("Graph Feature Range Comparison")
print("================================")

print(range_df.to_string(index=False))


print("\n================================")
print("Graph Distribution Shift by Design")
print("================================")

print(design_df.to_string(index=False))


print("\n================================")
print("Analysis completed!")
print("================================")

print("Generated files:")
print("- models_set2/graph_feature_range.csv")
print("- models_set2/graph_shift_by_design.csv")
