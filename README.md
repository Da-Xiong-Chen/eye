# 青光眼影像辨識平台

上傳眼底影像，由訓練好的 YOLOv5 模型標出視盤（Disc）與視杯（Cup）的位置與信心分數。

**[線上試用](https://eye.tail0593f1.ts.net/)**：頁面附三張範例圖，沒有眼底影像也能操作。試用版架設在個人電腦上，偶爾可能連不上。

> 這是學習作品，不能當作醫療診斷。請不要上傳含有姓名或病歷資料的圖片。

## 執行

需要 [Docker Desktop](https://www.docker.com/products/docker-desktop/)。第一次建置會下載 PyTorch，需要幾分鐘。

```powershell
docker build -t eye .
docker run --rm -p 127.0.0.1:8101:8080 eye
```

開啟 <http://localhost:8101>。

## 做法

| 部分 | 內容 |
| --- | --- |
| 模型 | YOLOv5，兩個類別：`disk`（視盤）、`cup`（視杯），權重為 `best.pt` |
| 後端 | Flask，以 Waitress 執行；模型在啟動時載入一次，使用 CPU 推論 |
| 前端 | HTML、CSS、JavaScript |

- 上傳的圖片只在記憶體中處理，不寫入硬碟。
- 限制 8 MB 以內的 JPG、PNG、WebP 或 BMP，並檢查檔案內容與圖片尺寸。
- 同一位訪客每分鐘最多 20 次，一次只推論一張，避免記憶體不足。

## 檔案

| 檔案 | 內容 |
| --- | --- |
| `app.py` | 網頁與辨識 API |
| `templates/`、`static/` | 前端頁面與範例圖 |
| `best.pt` | 訓練好的權重 |
| `eye_20240716.zip` | 訓練用資料集 |
| `cmd/` | 其他檔案，包含 YOLOv9 加入 CBAM、SE、SimAM 的模型設定 |

## 資料來源

資料集與範例圖取自 [eye_20240716](https://universe.roboflow.com/gneyes/eye_20240716)（Roboflow，CC BY 4.0）。
