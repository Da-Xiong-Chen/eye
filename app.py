"""青光眼影像辨識平台（線上展示版）。

模型只在啟動時載入一次；上傳的圖片只在記憶體中處理，不寫入硬碟。
"""
import base64
import io
import os
import threading
import time
from collections import defaultdict, deque

import torch

# best.pt 是本專案自己訓練的權重；新版 torch 預設不載入完整模型物件，這裡明確允許。
_torch_load = torch.load
torch.load = lambda *args, **kwargs: _torch_load(*args, **{**kwargs, "weights_only": False})

import yolov5  # noqa: E402
from flask import Flask, jsonify, render_template, request  # noqa: E402
from PIL import Image, ImageDraw, ImageOps  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
MAX_UPLOAD_MB = 8
MAX_PIXELS = 40_000_000
MAX_SIDE = 1600
PER_MINUTE = 20
LABELS = {"disk": ("Disc", (37, 99, 235)), "cup": ("Cup", (220, 38, 38))}

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
model = yolov5.load(os.path.join(BASE, "best.pt"), device="cpu")
model_lock = threading.Lock()  # 一次只推論一張，避免同時上傳時記憶體暴增
visits = defaultdict(deque)
visits_lock = threading.Lock()

Image.MAX_IMAGE_PIXELS = MAX_PIXELS
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def too_many_requests():
    # 這個標頭由 Tailscale Funnel 覆寫，用來分辨不同訪客
    visitor = request.headers.get("X-Forwarded-For") or request.remote_addr or "local"
    now = time.monotonic()
    with visits_lock:
        if len(visits) > 5000:
            for key in [k for k, v in visits.items() if not v or now - v[-1] > 60]:
                del visits[key]
        times = visits[visitor]
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= PER_MINUTE:
            return True
        times.append(now)
        return False


def error(message, status):
    return jsonify({"error": message}), status


def draw(image, detections):
    canvas = ImageDraw.Draw(image)
    width = max(2, round(max(image.size) / 300))
    for item in detections:
        text, color = LABELS[item["type"]]
        x1, y1, x2, y2 = item["box"]
        canvas.rectangle((x1, y1, x2, y2), outline=color, width=width)
        caption = f"{text} {item['confidence']:.2f}"
        size = max(12, round(max(image.size) / 45))
        left, top, right, bottom = canvas.textbbox((0, 0), caption, font_size=size)
        height = bottom - top + 6
        # Disc 標在框上方，Cup 標在框下方，兩個標籤才不會疊在一起
        y = y1 - height if item["type"] == "disk" else y2
        y = min(max(y, 0), image.height - height)
        canvas.rectangle((x1, y, x1 + right - left + 8, y + height), fill=color)
        canvas.text((x1 + 4, y + 3 - top), caption, fill="white", font_size=size)


@app.get("/")
def index():
    return render_template("index.html", max_mb=MAX_UPLOAD_MB)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/analyze")
def analyze():
    if too_many_requests():
        return error("操作太頻繁，請一分鐘後再試。", 429)
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return error("請先選擇一張圖片。", 400)
    try:
        image = Image.open(upload.stream, formats=("JPEG", "PNG", "WEBP", "BMP"))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return error("圖片尺寸太大。", 400)
    except Exception:
        return error("無法讀取這個檔案，請上傳 JPG、PNG、WebP 或 BMP 圖片。", 400)
    image.thumbnail((MAX_SIDE, MAX_SIDE))

    with model_lock, torch.no_grad():
        rows = model(image).pred[0].tolist()
    detections = [
        {"type": model.names[int(row[5])], "confidence": round(row[4], 3), "box": [round(v) for v in row[:4]]}
        for row in rows
    ]
    draw(image, detections)
    output = io.BytesIO()
    image.save(output, "JPEG", quality=90)
    return jsonify({
        "image": "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode(),
        "detections": [{"type": d["type"], "confidence": d["confidence"]} for d in detections],
    })


@app.errorhandler(413)
def too_large(_):
    return error(f"檔案超過 {MAX_UPLOAD_MB} MB。", 413)


@app.after_request
def headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    if request.path == "/analyze":
        response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    from waitress import serve

    serve(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")), threads=8)
