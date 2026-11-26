# Môi trường chạy hệ thống tìm kiếm ảnh món ăn tương đồng (Yêu cầu 3–4).
# Ảnh Docker chỉ chứa thư viện; mã nguồn, ảnh và CSDL được gắn vào /app khi chạy
# (xem docker-compose.yml), nên kết quả ghi ra nằm ngay trong thư mục dự án.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/opt/torch \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch bản CPU (nhỏ hơn nhiều so với bản CUDA mặc định trên PyPI)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Tải sẵn trọng số ResNet-50 (ImageNet V2) để chạy được khi không có mạng
RUN python -c "import torchvision as tv; tv.models.resnet50(weights=tv.models.ResNet50_Weights.IMAGENET1K_V2)" \
    && chmod -R a+rX /opt/torch

WORKDIR /app/cbir_system
EXPOSE 5000
ENTRYPOINT ["python"]
CMD ["webapp.py"]
