# Circuit Synthesis Quality Prediction Using AIG Graph Features and Machine Learning

**圖論期末專題：基於 AIG 圖論特徵與合成操作序列之電路合成品質預測研究**

本研究使用 OpenABC-D 資料集，結合 AIG（And-Inverter Graph）圖論結構特徵與合成操作序列，建立機器學習模型，預測電路合成後的標準化 AND Gate 數量。

研究主要探討圖論特徵是否能改善電路合成品質預測，以及模型能否泛化至訓練階段未曾看過的電路。

## 1. Research Objectives

本研究主要研究問題：

1. 加入 AIG 圖論特徵，是否能改善電路合成品質預測？
2. 圖論特徵是否能提升模型對未見電路的泛化能力？
3. 電路結構規模差異是否會影響模型的預測表現？

研究假設為：AIG 的節點、邊、度數及 DAG 路徑等結構資訊，可以補充合成操作序列所提供的資訊。

## 2. Dataset

本研究使用課程提供的 OpenABC-D 資料子集。
 openabc_data資料下載: https://drive.google.com/drive/folders/10r7MSXyhXNVXPOzF25F1LYlZk5fFSaR2?usp=sharing
 
- 電路數量：27 個
- 每個電路：1,500 組合成操作序列
- 每組操作序列：20 個操作
- 總樣本數：40,500 筆
- 操作代碼：0–6，共 7 種類別

### Dataset Splits

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| set1 | 24,300 | 2,700 | 13,500 |
| set2 | 21,000 | 6,000 | 13,500 |

- **set1：** 訓練與測試資料可以包含相同電路，主要評估已知電路上的新合成操作序列。
- **set2：** 測試電路與訓練、驗證電路不同，主要評估未見電路的泛化能力。

預測目標為官方提供的標準化 AND Gate 數量標籤（label），因此 MAE 與 RMSE 均以標準化尺度表示。

## 3. Graph Theory and Feature Extraction

本研究使用 AIG 作為電路圖表示。AIG 是有向非循環圖（DAG），包含節點、邊及可能帶有反相屬性的連接。

從初始電路圖提取 16 個圖論特徵，包括：

- Node Count
- Edge Count
- Node Type Counts
- Average Degree
- Maximum Degree
- Normal Edge Count
- Inverted Edge Count
- NINV Statistics
- DAG Longest Path

合成操作序列則使用 One-hot Encoding：

- 20 個操作位置
- 每個位置 7 個類別
- 共 140 個操作特徵

因此，完整模型輸入包含：

| Feature Group | Dimensions |
|---|---:|
| Graph Features | 16 |
| Operation Features | 140 |
| Combined Features | 156 |

## 4. Methodology

本研究使用以下機器學習方法：

- Linear Regression：線性基準模型。
- Random Forest Regressor：非線性預測模型。

主要評估指標：

- MAE：平均絕對誤差，越低越好。
- RMSE：均方根誤差，越低越好。
- R²：決定係數，越高通常越好；負值表示模型表現比預測測試集平均值還差。

### Experimental Design

1. set1：比較 Operation Only 與 Graph + Operation。
2. set2：比較 Operation Only 與 Raw Graph + Operation。
3. Feature Importance：分析圖論特徵與操作特徵的重要性。
4. Normalized Graph Experiment：將部分原始圖論特徵轉換為比例型特徵，探索跨電路泛化改善的可能性。

Random Forest 主要實驗參數：

- n_estimators = 300
- min_samples_leaf = 2
- random_state = 42

## 5. Experimental Results

### Experiment 1: set1

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| RF Operation Only | 0.7464 | 0.9303 | 0.1520 |
| RF Graph + Operation | 0.6920 | 0.8643 | 0.2680 |

加入圖論特徵後，Test RMSE 降低約 7.09%。

此結果支持圖論結構資訊能補充已知電路新操作序列的預測資訊。

### Experiment 2: set2

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| RF Operation Only | 0.6442 | 0.8233 | 0.3222 |
| RF Graph + Operation | 0.8377 | 1.0565 | -0.1162 |

在未見電路的測試情境中，加入原始圖論特徵後，RMSE 增加約 28.32%，模型沒有取得較好的泛化表現。

### Experiment 3: Normalized Graph Features

| Model | Test RMSE | Test R² |
|---|---:|---:|
| RF Operation Only | 0.8233 | 0.3222 |
| RF Normalized Graph + Operation | 1.0256 | -0.0518 |

比例型圖論特徵相較原始圖論特徵略有改善，但仍未超越 Operation Only。

此實驗屬於探索性分析，因為特徵設計是在觀察 set2 測試結果後進行，不能視為完全獨立的最終測試。

## 6. Feature Importance Analysis

在 set1 的 Random Forest Graph + Operation 模型中，特徵重要性群組統計如下：

| Feature Group | Importance |
|---|---:|
| Graph Features | 39.66% |
| Operation Features | 60.34% |

重要的圖論特徵包括：

1. dag_longest_path
2. node_type_1_count
3. maximum_row1_degree
4. maximum_degree
5. node_type_0_count

其中 DAG Longest Path 的重要性最高，約為 0.0662。

此結果反映模型在 set1 中使用特徵的情況，不代表特徵與合成品質之間具有因果關係。

## 7. Generalization Analysis

進一步比較 set2 訓練與測試電路的圖論特徵範圍，發現：

- 9 個測試電路的 Node Count 全部超出訓練資料範圍。
- 9 個測試電路的 Edge Count 全部超出訓練資料範圍。
- 8 個測試電路的 Inverted Edge Count 超出訓練資料範圍。
- 7 個測試電路的 Maximum Degree 超出訓練資料範圍。

這顯示訓練與測試電路存在明顯的結構規模差異，可能是模型跨電路泛化表現下降的原因之一。

## 8. Conclusion

本研究得到以下結論：

1. 在 set1 中，加入圖論特徵能改善已知電路的新操作序列預測。
2. 在 set2 中，原始圖論特徵沒有改善未見電路的預測表現。
3. 比例型圖論特徵可以部分改善原始圖論特徵的結果，但仍未超越只有操作序列的模型。
4. 電路圖結構規模差異可能影響模型的跨電路泛化能力。

未來可進一步研究更具可遷移性的圖論特徵、圖神經網路，以及更多不同規模的電路資料。

## 9. Project Structure

```text
OpenABC-D-Graph-Prediction/
├── README.md
├── requirements.txt
├── feature_extraction.py
├── feature_extraction_set2.py
├── train_model.py
├── rf_ablation.py
├── rf_ablation_set2.py
├── rf_normalized_set2.py
├── analyze_features.py
├── analyze_set2.py
├── analyze_graph_shift.py
├── final_summary.py
├── final_results/
└── docs/
    ├── index.html
    ├── styles.css
    └── app.js
```

## 10. Environment and Reproducibility

建議環境：

- Python 3.10
- NumPy 1.26.4
- Pandas 2.2.3
- PyTorch
- Scikit-learn
- Matplotlib
- Joblib

安裝套件：

```bash
pip install -r requirements.txt
```

本專題使用課程提供的 OpenABC-D 資料及 `dataset_tools` 工具。請依課程資料包取得 `openabc_data/` 與 `dataset_tools/`，並放在專案根目錄。

資料準備完成後，可依序執行：

```bash
python feature_extraction.py
python rf_ablation.py

python feature_extraction_set2.py
python rf_ablation_set2.py

python analyze_features.py
python analyze_set2.py
python analyze_graph_shift.py

python rf_normalized_set2.py
python final_summary.py
```

注意：以上指令需搭配課程提供的資料及相應程式檔案。各階段產生的 CSV、模型與圖表會儲存在對應資料夾。

## 11. Website

專題展示網站：

https://yang1231103-sys.github.io/OpenABC-D-Graph-Prediction/

## 12. References and Acknowledgements

- OpenABC: https://github.com/NYU-MLDA/OpenABC
- OpenABC-D Dataset: https://zenodo.org/records/6399454
- Original Paper: https://arxiv.org/abs/2110.11292
- ABC Logic Synthesis Tool: https://people.eecs.berkeley.edu/~alanmi/abc/

本研究使用課程提供的 OpenABC-D 資料與工具，並自行完成圖論特徵提取、機器學習實驗、結果分析及展示網站。

## 13. Team Members and AI Usage Disclosure

- Members: 江晨揚 M1454009



AI Usage Disclosure:

本次期末專題使用 chat GPt 輔助完成網頁製作
