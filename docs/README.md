# OpenABC-D 期末專題展示網站

深藍色學術科技風格的單頁式研究展示網站。使用純 HTML、CSS、JavaScript，不需要 Node.js、資料庫或後端服務。

## 本機預覽

1. 解壓縮網站資料夾。
2. 使用瀏覽器開啟 `index.html` 即可預覽。
3. 也可以使用 VS Code 的 Live Server 預覽。

## 發布到 GitHub Pages

1. 建立公開 GitHub repository（例如 `openabc-graph-project`）。
2. 將 `index.html`、`styles.css`、`app.js`、`README.md` 上傳到 repository 根目錄。
3. 開啟 repository 的 **Settings → Pages**。
4. 在 **Build and deployment** 選擇 **Deploy from a branch**。
5. Branch 選 `main`，資料夾選 `/ (root)`，按 Save。
6. 等待 GitHub Pages 部署完成，複製顯示的公開網址。

## 發布前務必修改

在 `index.html` 搜尋並替換以下佔位文字：

- `[組別／組長姓名]`、`[組員姓名]`、`[學號]`、`[負責工作]`
- `[請依實際使用紀錄填寫]`：AI 模型版本、提示詞／工具流程、使用成本
- `https://github.com/REPLACE-ME/REPLACE-ME`：替換成實際公開儲存庫網址
- 封面中的學校、課程、組別、指導教師等資訊（若需要）

## 研究數據說明

- set1 Test：RF Operation Only RMSE 0.930270；RF Graph + Operation RMSE 0.864296。
- set2 Test：RF Operation Only RMSE 0.823284；Raw Graph + Operation RMSE 1.056503。
- set2 normalized exploratory test：Operation Only RMSE 0.823284；Normalized Graph + Operation RMSE 1.025593。
- set1 RF feature importance：Graph 39.6627%；Operation 60.3373%。

注意：set2 比例型特徵是在觀察 set2 測試結果後提出，應標示為探索性分析，不能當成完全獨立的最終測試。所有 RMSE 與 MAE 均以官方 per-design normalized label 計算，不是原始 AND gate 數量。

## 參考來源

- OpenABC paper: https://arxiv.org/abs/2110.11292
- OpenABC repository: https://github.com/NYU-MLDA/OpenABC
- OpenABC-D Zenodo: https://zenodo.org/records/6399454
- Berkeley ABC: https://people.eecs.berkeley.edu/~alanmi/abc/
