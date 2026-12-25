"""Giao diện web: đưa vào 1 ảnh món ăn, trả về đúng 5 ảnh tương đồng nhất trong CSDL."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

from engine import DEFAULT_CONFIG, SearchEngine

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DB_PATH = HERE / "food_features.db"
TOP_K = 5  # yêu cầu đề bài: luôn trả về đúng 5 ảnh giống nhất
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_UPLOAD_BYTES = 12 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
_engine: SearchEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = SearchEngine(str(DB_PATH), config=DEFAULT_CONFIG)
    return _engine


def similarity_percent(distance: float) -> int:
    """Khoảng cách đã chia trung vị: 0 = giống hệt, 1 = xa như một cặp ảnh điển hình."""
    return int(round(max(0.0, min(1.0, 1.0 - distance)) * 100))


@app.get("/")
def index():
    meta = get_engine().meta
    return render_template(
        "index.html",
        library_size=len(meta),
        dish_count=len({m["ten_mon"] for m in meta.values()}),
    )


@app.post("/api/search")
def search():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify(error="Vui lòng chọn một ảnh món ăn để tìm kiếm."), 400
    if upload.mimetype not in ALLOWED_TYPES:
        return jsonify(error="Định dạng ảnh chưa được hỗ trợ. Hãy dùng JPG, PNG hoặc WebP."), 400

    raw = upload.read()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="Không đọc được ảnh này. Vui lòng thử một tệp ảnh khác."), 400

    try:
        result = get_engine().search(image, top_k=TOP_K)
    except Exception:
        app.logger.exception("Image search failed")
        return jsonify(error="Có lỗi khi tìm kiếm ảnh. Vui lòng thử lại."), 500

    matches = [
        {
            "rank": item["hang"],
            "id": item["id"],
            "name": item["ten_mon"],
            "category": item["nhom_mon"],
            "distance": round(item["khoang_cach"], 4),
            "similarity": similarity_percent(item["khoang_cach"]),
            "image_url": f"/api/images/{item['id']}",
        }
        for item in result["results"]
    ]
    return jsonify(matches=matches, elapsed_ms=round(result["timing"]["tong_ms"]))


@app.get("/api/images/<image_id>")
def result_image(image_id: str):
    item = get_engine().meta.get(image_id)
    if not item:
        return "Không tìm thấy ảnh", 404
    image_path = (ROOT / item["file_path"]).resolve()
    if not image_path.is_relative_to(ROOT.resolve()) or not image_path.is_file():
        return "Không tìm thấy ảnh", 404
    return send_file(image_path, conditional=True, max_age=86400)


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify(error="Ảnh quá lớn. Dung lượng tối đa là 12 MB."), 413


if __name__ == "__main__":
    get_engine()  # nạp CSDL và ResNet-50 trước, để lần tìm đầu tiên không phải chờ
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
