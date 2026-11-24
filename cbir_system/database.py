"""
Hệ CSDL quản trị đặc trưng ảnh món ăn (Yêu cầu 3) – SQLite.

Lược đồ (xem SCHEMA): dishes, images, feature_types, features, feature_stats,
codebooks, search_config, query_log. Vector đặc trưng lưu dạng BLOB float32
(little-endian), mỗi (ảnh, họ đặc trưng) một bản ghi.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from features import FEATURES, feature_columns

DESCRIPTIONS = {
    "A1_hsv_hist": "Histogram HSV 16x4x4 trên vùng món, chuẩn hóa L1",
    "A2_color_moments": "Trung bình, độ lệch chuẩn, độ lệch (moment bậc 3) kênh H,S,V",
    "A3_dominant_colors": "5 màu trội (k-means trong Lab) + tỉ lệ diện tích, xếp giảm dần",
    "A4_ring_hist": "Histogram HSV 8x4x2 trên 3 vành đồng tâm của vùng món",
    "B1_glcm": "GLCM 32 mức, d=1,3, TB 4 hướng: contrast, correlation, energy, homogeneity",
    "B2_lbp": "Histogram LBP uniform (P=8,R=1: 10 bin; P=16,R=2: 18 bin)",
    "B3_gabor": "Năng lượng Gabor 4 bước sóng x 6 hướng: mean và std",
    "C1_edge_orient": "Histogram hướng biên Canny (18 bin 10°), trọng số độ lớn gradient",
    "C2_shape": "Mật độ cạnh, số cụm, tỉ lệ phủ, độ đặc, độ lộ vành, 7 Hu moments (log)",
    "D1_orb_bovw": "Túi từ thị giác ORB: 500 điểm/ảnh, từ điển 200 từ, Hamming",
    "E1_resnet50": "ResNet-50 ImageNet, vector global average pooling 2048 chiều",
}

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS dataset_info (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS dishes (
    ten_mon   TEXT PRIMARY KEY,
    nhom_mon  TEXT,           -- nhóm chuẩn của món (mo_ta_mon_an.csv, YC1)
    so_anh    INTEGER         -- số ảnh của món (tính khi lập chỉ mục)
);
CREATE TABLE IF NOT EXISTS images (
    id            TEXT PRIMARY KEY,
    file_path     TEXT NOT NULL,
    ten_mon       TEXT REFERENCES dishes(ten_mon),
    nhom_mon      TEXT,       -- nhóm gán cho TỪNG ẢNH trong labels.csv (có thể khác dishes)
    do_dung       TEXT,
    clip_conf     REAL,
    status        TEXT,
    width         INTEGER,
    height        INTEGER,
    food_ratio    REAL,
    mask_fallback INTEGER,
    n_orb         INTEGER,
    added_at      TEXT
);
CREATE TABLE IF NOT EXISTS feature_types (
    name        TEXT PRIMARY KEY,
    code        TEXT,
    grp         TEXT,
    dim         INTEGER,
    metric      TEXT,
    description TEXT,
    columns     TEXT          -- JSON: tên từng chiều
);
CREATE TABLE IF NOT EXISTS features (
    image_id     TEXT REFERENCES images(id) ON DELETE CASCADE,
    feature_name TEXT REFERENCES feature_types(name),
    vector       BLOB NOT NULL,      -- float32[dim]
    l2norm       REAL,
    PRIMARY KEY (image_id, feature_name)
);
CREATE INDEX IF NOT EXISTS idx_features_name ON features(feature_name);
CREATE INDEX IF NOT EXISTS idx_images_mon ON images(ten_mon);
CREATE TABLE IF NOT EXISTS feature_stats (
    feature_name TEXT PRIMARY KEY REFERENCES feature_types(name),
    vec_mean     BLOB,     -- dùng chuẩn hóa z-score cho độ đo euclid
    vec_std      BLOB,
    dist_mean    REAL,     -- thống kê khoảng cách cặp trong CSDL (chuẩn hóa để hợp nhất)
    dist_std     REAL,
    dist_q       BLOB      -- 101 phân vị khoảng cách (tính percentile)
);
CREATE TABLE IF NOT EXISTS codebooks (name TEXT PRIMARY KEY, k INTEGER, dim INTEGER, data BLOB);
CREATE TABLE IF NOT EXISTS search_config (name TEXT PRIMARY KEY, weights TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS query_log (
    qid INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT, query_path TEXT, config TEXT, top5 TEXT, elapsed_ms REAL
);
"""


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype="<f4").tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<f4").astype(np.float64)


class FeatureDB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.con = sqlite3.connect(self.path)
        self.con.execute("PRAGMA foreign_keys = ON")

    # ---------------- tạo lược đồ ----------------
    def create(self, reset: bool = False):
        if reset:
            for t in ("query_log", "search_config", "codebooks", "feature_stats", "features",
                      "feature_types", "images", "dishes", "dataset_info"):
                self.con.execute(f"DROP TABLE IF EXISTS {t}")
        self.con.executescript(SCHEMA)
        for code, name, dim, metric, grp in FEATURES:
            self.con.execute(
                "INSERT OR REPLACE INTO feature_types VALUES (?,?,?,?,?,?,?)",
                (name, code, grp, dim, metric, DESCRIPTIONS[name],
                 json.dumps(feature_columns(name))))
        self.con.commit()

    # ---------------- ghi ----------------
    def set_info(self, key, value):
        self.con.execute("INSERT OR REPLACE INTO dataset_info VALUES (?,?)", (key, str(value)))

    def upsert_dish(self, ten_mon, nhom_mon, so_anh):
        self.con.execute("INSERT OR REPLACE INTO dishes VALUES (?,?,?)", (ten_mon, nhom_mon, so_anh))

    def upsert_image(self, row: dict):
        cols = ["id", "file_path", "ten_mon", "nhom_mon", "do_dung", "clip_conf", "status",
                "width", "height", "food_ratio", "mask_fallback", "n_orb", "added_at"]
        row = {**row, "added_at": row.get("added_at") or time.strftime("%Y-%m-%d %H:%M:%S")}
        self.con.execute(f"INSERT OR REPLACE INTO images ({','.join(cols)}) VALUES "
                         f"({','.join('?' * len(cols))})", [row.get(c) for c in cols])

    def put_feature(self, image_id, name, vec):
        vec = np.asarray(vec, dtype=np.float64)
        self.con.execute("INSERT OR REPLACE INTO features VALUES (?,?,?,?)",
                         (image_id, name, to_blob(vec), float(np.linalg.norm(vec))))

    def put_stats(self, name, vec_mean, vec_std, dist_mean, dist_std, dist_q):
        self.con.execute("INSERT OR REPLACE INTO feature_stats VALUES (?,?,?,?,?,?)",
                         (name, to_blob(vec_mean), to_blob(vec_std), float(dist_mean),
                          float(dist_std), to_blob(dist_q)))

    def put_codebook(self, name, cb: np.ndarray):
        self.con.execute("INSERT OR REPLACE INTO codebooks VALUES (?,?,?,?)",
                         (name, cb.shape[0], cb.shape[1], to_blob(cb)))

    def put_config(self, name, weights: dict, note=""):
        self.con.execute("INSERT OR REPLACE INTO search_config VALUES (?,?,?)",
                         (name, json.dumps(weights), note))

    def log_query(self, query_path, config, top5, elapsed_ms):
        self.con.execute("INSERT INTO query_log (ts, query_path, config, top5, elapsed_ms) "
                         "VALUES (?,?,?,?,?)", (time.strftime("%Y-%m-%d %H:%M:%S"), query_path,
                                                config, json.dumps(top5, ensure_ascii=False),
                                                elapsed_ms))
        self.con.commit()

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
        ids = ids or self.image_ids()
        rows = dict(self.con.execute(
            "SELECT image_id, vector FROM features WHERE feature_name=?", (name,)))
        return np.stack([from_blob(rows[i]) for i in ids])

    def stats(self, name: str) -> dict:
        r = self.con.execute("SELECT * FROM feature_stats WHERE feature_name=?", (name,)).fetchone()
        return {"vec_mean": from_blob(r[1]), "vec_std": from_blob(r[2]), "dist_mean": r[3],
                "dist_std": r[4], "dist_q": from_blob(r[5])}

    def codebook(self, name="orb_bovw_200") -> np.ndarray:
        k, dim, data = self.con.execute(
            "SELECT k, dim, data FROM codebooks WHERE name=?", (name,)).fetchone()
        return from_blob(data).reshape(k, dim).astype(np.float32)

    def config(self, name="default") -> dict:
        return json.loads(self.con.execute(
            "SELECT weights FROM search_config WHERE name=?", (name,)).fetchone()[0])
