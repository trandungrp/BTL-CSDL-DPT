"""
Phần 3 – Lưu trữ thuộc tính vào cơ sở dữ liệu SQLite.

Lược đồ giữ đúng hai bảng chính của mục 1.8 báo cáo lần 1 (food_cbir.db):
  images   – mỗi dòng một ảnh: id, đường dẫn tệp gốc và tệp chuẩn hóa, các trường nhãn
             (ten_mon, nhom_mon, do_dung, co_nuoc, clip_conf), các chỉ số kiểm định bố cục
             (cx, cy, r, roundness, offset, radius_ratio, status, reasons) và các thuộc tính
             mô tả cấp cao (brightness, saturation, mau_chu_dao, mau_phu, food_ratio,
             edge_density, glcm_homogeneity, vanh_bat).
  features – vector của từng ảnh theo từng bộ thuộc tính (id, feature, metric, dim,
             vector BLOB float32), cho phép nạp riêng từng loại thuộc tính.
Thêm một bảng phụ:
  tham_so  – các tham số phải dùng lại khi xử lý ảnh truy vấn: từ điển ORB 200 từ và IDF
             (D1), trung bình/độ lệch chuẩn z-score (bộ dùng khoảng cách Euclid), trung vị
             khoảng cách cặp của từng bộ (chuẩn hóa khi ghép bộ) và trọng số nhóm.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

IMAGE_COLUMNS = [
    "id", "file_path", "original_file", "nguon",
    "ten_mon", "ten_mon_clip", "clip_conf", "nhom_mon", "do_dung", "co_nuoc",
    "status", "reasons", "method", "cx", "cy", "r", "support", "roundness", "offset",
    "radius_ratio",
    "mask_fallback", "brightness", "saturation", "mau_chu_dao", "mau_phu",
    "ti_le_mau_chu_dao", "food_ratio", "edge_density", "glcm_homogeneity", "vanh_bat",
]
_TYPES = {"clip_conf": "REAL", "cx": "REAL", "cy": "REAL", "r": "REAL", "support": "REAL",
          "roundness": "REAL", "offset": "REAL", "radius_ratio": "REAL",
          "mask_fallback": "INTEGER", "brightness": "REAL", "saturation": "REAL",
          "ti_le_mau_chu_dao": "REAL", "food_ratio": "REAL", "edge_density": "REAL",
          "glcm_homogeneity": "REAL", "vanh_bat": "REAL"}

SCHEMA = (
    "PRAGMA foreign_keys = ON;\n"
    "CREATE TABLE IF NOT EXISTS images (\n    id TEXT PRIMARY KEY,\n"
    + ",\n".join(f"    {c} {_TYPES.get(c, 'TEXT')}" for c in IMAGE_COLUMNS[1:]) + "\n);\n"
    """CREATE TABLE IF NOT EXISTS features (
    id      TEXT REFERENCES images(id) ON DELETE CASCADE,
    feature TEXT,       -- tên bộ thuộc tính, vd A1_hsv_hist
    metric  TEXT,       -- độ đo khoảng cách: chi2 / euclid / cosine
    dim     INTEGER,
    vector  BLOB,       -- float32 little-endian, dim phần tử
    PRIMARY KEY (id, feature)
);
CREATE INDEX IF NOT EXISTS idx_features_feature ON features(feature);
CREATE INDEX IF NOT EXISTS idx_images_ten_mon ON images(ten_mon);
CREATE TABLE IF NOT EXISTS tham_so (
    ten     TEXT PRIMARY KEY,
    kieu    TEXT,       -- 'array' (BLOB float32, kèm shape JSON) hoặc 'json'
    shape   TEXT,
    gia_tri BLOB,
    mo_ta   TEXT
);
""")


def to_blob(v) -> bytes:
    return np.asarray(v, dtype="<f4").tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<f4").astype(np.float64)


class FeatureDB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.con = sqlite3.connect(self.path)
        self.con.execute("PRAGMA foreign_keys = ON")

    def create(self, reset: bool = False):
        if reset:
            for t in ("tham_so", "features", "images"):
                self.con.execute(f"DROP TABLE IF EXISTS {t}")
        self.con.executescript(SCHEMA)
        self.con.commit()

    # ---------------- ghi ----------------
    def put_image(self, row: dict):
        self.con.execute(
            f"INSERT OR REPLACE INTO images ({','.join(IMAGE_COLUMNS)}) "
            f"VALUES ({','.join('?' * len(IMAGE_COLUMNS))})",
            [row.get(c) for c in IMAGE_COLUMNS])

    def put_feature(self, image_id: str, name: str, metric: str, vec):
        vec = np.asarray(vec, dtype=np.float64)
        self.con.execute("INSERT OR REPLACE INTO features VALUES (?,?,?,?,?)",
                         (image_id, name, metric, int(vec.size), to_blob(vec)))

    def put_array(self, name: str, arr, note: str = ""):
        arr = np.asarray(arr, dtype=np.float64)
        self.con.execute("INSERT OR REPLACE INTO tham_so VALUES (?,?,?,?,?)",
                         (name, "array", json.dumps(list(arr.shape)), to_blob(arr), note))

    def put_json(self, name: str, obj, note: str = ""):
        self.con.execute("INSERT OR REPLACE INTO tham_so VALUES (?,?,?,?,?)",
                         (name, "json", None, json.dumps(obj, ensure_ascii=False), note))

    def commit(self):
        self.con.commit()

    # ---------------- đọc ----------------
    def image_ids(self) -> list[str]:
        return [r[0] for r in self.con.execute(
            "SELECT id FROM images ORDER BY CAST(SUBSTR(id, 6) AS INTEGER)")]

    def images(self) -> list[dict]:
        cur = self.con.execute("SELECT * FROM images ORDER BY CAST(SUBSTR(id, 6) AS INTEGER)")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur]

    def matrix(self, name: str, ids: list[str] | None = None) -> np.ndarray:
        """Nạp một bộ thuộc tính của nhiều ảnh thành ma trận n × dim."""
        ids = ids or self.image_ids()
        rows = dict(self.con.execute("SELECT id, vector FROM features WHERE feature=?", (name,)))
        return np.stack([from_blob(rows[i]) for i in ids])

    def get_array(self, name: str) -> np.ndarray:
        shape, blob = self.con.execute(
            "SELECT shape, gia_tri FROM tham_so WHERE ten=?", (name,)).fetchone()
        return from_blob(blob).reshape(json.loads(shape))

    def get_json(self, name: str, default=None):
        r = self.con.execute("SELECT gia_tri FROM tham_so WHERE ten=?", (name,)).fetchone()
        return json.loads(r[0]) if r else default
