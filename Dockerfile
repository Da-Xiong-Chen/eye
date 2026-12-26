FROM python:3.10-slim
RUN useradd --uid 1654 --create-home app
WORKDIR /app
# CPU 版 PyTorch，體積比 GPU 版小很多
RUN pip install --no-cache-dir typing-extensions numpy pillow \
 && pip install --no-cache-dir torch==2.14.1+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
COPY requirements.txt .
# yolov5 會連帶安裝含視窗功能的 opencv，在這裡換成伺服器用的 headless 版
RUN pip install --no-cache-dir -r requirements.txt \
 && pip uninstall -y opencv-python opencv-python-headless \
 && pip install --no-cache-dir opencv-python-headless==5.1.0.95
COPY . .
ENV PORT=8080 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 YOLO_CONFIG_DIR=/tmp MPLCONFIGDIR=/tmp HF_HUB_OFFLINE=1
USER app
CMD ["python", "app.py"]
