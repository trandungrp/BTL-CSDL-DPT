"""
Phần 4 – Bộ máy tìm kiếm ảnh món ăn, dùng đúng cách so khớp của báo cáo lần 1.

Cách so khớp đã cho ra Bảng 2.10 (mục 2.6) – tái lập chính xác bằng evaluate.py:
  1. Khoảng cách từng bộ thuộc tính theo độ đo lưu trong cột `metric` của food_cbir.db:
       chi2   – χ² = ½ Σ (x − y)² / (x + y)       cho histogram A1, A4, B2, C1, D1
       euclid – Euclid trên giá trị z-score       cho vector thống kê A2, A3, B1, B3, C2
       cosine – 1 − cos(x, y)                     cho vector học sâu E1
  2. Chia khoảng cách của mỗi bộ cho trung vị khoảng cách mọi cặp ảnh trong CSDL, để các
     bộ có cùng thang đo.
  3. Khoảng cách một NHÓM (A, B, C, D, E) = trung bình khoảng cách các bộ trong nhóm.
  4. Tổ hợp nhiều nhóm:
       “đều”          – trung bình khoảng cách các nhóm,
       “có trọng số”  – trung bình có trọng số, trọng số nhóm = mAP của nhóm − mức ngẫu
                        nhiên (0,045),
       “A–D + E”      – trung bình của khoảng cách A–D có trọng số và khoảng cách E.
  5. Xếp hạng ảnh trong CSDL theo khoảng cách tăng dần (độ tương đồng giảm dần), trả về
     5 ảnh đầu.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import features as F
from database import FeatureDB

EPS_CHI2 = 1e-10
EPS_STD = 1e-8
CHANCE = 0.045   # mức ngẫu nhiên của giao thức đánh giá (mục 2.6)

# Từ điển ORB + IDF: tệp mô hình do build_index.py học một lần (như trọng số ResNet-50)
CODEBOOK_PATH = Path(__file__).resolve().parent / "orb_codebook.npz"

# mAP từng nhóm đo bằng evaluate.py, dùng tính trọng số nhóm; evaluate.py nhắc khi cần cập nhật
MAP_NHOM = {"A": 0.09054, "B": 0.07265, "C": 0.06540, "D": 0.07529, "E": 0.15401}

# 21 cấu hình thuộc tính của Bảng 2.10
CONFIGS: dict[str, tuple] = {n: ("feat", n) for n in F.FEATURE_NAMES}
CONFIGS.update({
    "A_mau": ("groups", "A"), "B_ket_cau": ("groups", "B"), "C_hinh_dang": ("groups", "C"),
    "D_cuc_bo": ("groups", "D"), "E_cnn": ("groups", "E"),
    "A+B": ("groups", "AB"), "A+B+C": ("groups", "ABC"),
    "A+B+C+D (đều)": ("groups", "ABCD"),
    "A+B+C+D (có trọng số)": ("weighted", "ABCD"),
    "A–D + E": ("hybrid", None),
})
DEFAULT_CONFIG = "A–D + E"      # dùng đủ 11 bộ thuộc tính của Phần 2


def config_features(cfg: str) -> list[str]:
    kind, arg = CONFIGS[cfg]
    if kind == "feat":
        return [arg]
    groups = "ABCDE" if kind == "hybrid" else arg
    return [f for g in groups for f in F.GROUPS[g]]


def group_weights(map_nhom: dict) -> dict:
    """Trọng số nhóm = mAP của nhóm − mức ngẫu nhiên (không âm)."""
    return {g: max(map_nhom[g] - CHANCE, 0.0) for g in "ABCD"}


# ---------------------------------------------------------------------------
# Khoảng cách từng bộ thuộc tính
# ---------------------------------------------------------------------------
def transform(name: str, X: np.ndarray, zmean=None, zstd=None) -> np.ndarray:
    """Bộ dùng Euclid được chuẩn hóa z-score theo thống kê của CSDL."""
    if F.FEATURE_METRIC[name] == "euclid":
        return (X - zmean) / (zstd + EPS_STD)
    return X


def corpus_stats(name: str, X: np.ndarray):
    """Thống kê của một bộ tính từ vector trong CSDL: (trung bình, độ lệch chuẩn, trung vị
    khoảng cách mọi cặp ảnh). Hai giá trị đầu chỉ có với bộ dùng Euclid."""
    zm = zs = None
    if F.FEATURE_METRIC[name] == "euclid":
        zm, zs = X.mean(0), X.std(0)
    return zm, zs, median_pair(pairwise(name, transform(name, X, zm, zs)))


def dist_to_all(name: str, q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Khoảng cách từ một vector q (đã transform) tới mọi hàng của X."""
    m = F.FEATURE_METRIC[name]
    if m == "chi2":
        return 0.5 * (((X - q) ** 2) / (X + q + EPS_CHI2)).sum(axis=1)
    if m == "euclid":
        return np.sqrt(((X - q) ** 2).sum(axis=1))
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return 1.0 - Xn @ (q / np.linalg.norm(q))


def pairwise(name: str, X: np.ndarray) -> np.ndarray:
    """Ma trận khoảng cách n × n của một bộ (X đã transform)."""
    m = F.FEATURE_METRIC[name]
    if m == "chi2":
        D = np.stack([dist_to_all(name, x, X) for x in X])
    elif m == "euclid":
        sq = (X ** 2).sum(1)
        D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))
    else:
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        D = 1.0 - Xn @ Xn.T
    np.fill_diagonal(D, 0.0)
    return D


def median_pair(D: np.ndarray) -> float:
    iu = np.triu_indices(len(D), 1)
    return float(np.median(D[iu]))


# ---------------------------------------------------------------------------
# Ghép bộ thuộc tính
# ---------------------------------------------------------------------------
def group_distance(nd: dict, g: str):
    fs = F.GROUPS[g]
    return sum(nd[f] for f in fs) / len(fs)


def config_distance(nd: dict, cfg: str, weights: dict):
    """nd: khoảng cách đã chia trung vị của từng bộ (vector hoặc ma trận)."""
    kind, arg = CONFIGS[cfg]
    if kind == "feat":
        return nd[arg]
    if kind == "groups":
        return sum(group_distance(nd, g) for g in arg) / len(arg)
    dw = sum(weights[g] * group_distance(nd, g) for g in "ABCD") / sum(weights[g] for g in "ABCD")
    if kind == "weighted":
        return dw
    return (dw + group_distance(nd, "E")) / 2.0


# ---------------------------------------------------------------------------
class SearchEngine:
    def __init__(self, db_path: str, config: str = DEFAULT_CONFIG, load_cnn: bool = True,
                 codebook_path: str | Path = CODEBOOK_PATH):
        if config not in CONFIGS:
            raise ValueError(f"Cấu hình không có: {config}. Chọn một trong: {list(CONFIGS)}")
        self.db = FeatureDB(db_path)
        self.ids = self.db.image_ids()
        self.meta = {r["id"]: r for r in self.db.images()}
        self.config = config
        self.zmean, self.zstd, self.median, self.X = {}, {}, {}, {}
        for n in F.FEATURE_NAMES:
            X = self.db.matrix(n, self.ids)
            self.zmean[n], self.zstd[n], self.median[n] = corpus_stats(n, X)
            self.X[n] = transform(n, X, self.zmean[n], self.zstd[n])
        self.codebook, self.idf = F.load_codebook(codebook_path)
        self.weights = group_weights(MAP_NHOM)
        self.cnn = F.ResNetExtractor() if load_cnn else None

    # ---- trích thuộc tính ảnh truy vấn ----
    def extract(self, img_bgr: np.ndarray, already_normalized: bool = False):
        t0 = time.perf_counter()
        ctx = F.prepare(img_bgr, already_normalized)
        t1 = time.perf_counter()
        feats = F.extract_handcrafted(ctx)
        des = F.orb_descriptors(ctx)
        counts = F.bovw_counts(des, self.codebook)
        feats["D1_orb_bovw"] = F.bovw_tfidf(counts, self.idf)
        t2 = time.perf_counter()
        feats["E1_resnet50"] = self.cnn([ctx.bgr])[0]
        t3 = time.perf_counter()
        timing = {"chuan_hoa_va_mat_na_ms": (t1 - t0) * 1e3,
                  "thuoc_tinh_A_D_ms": (t2 - t1) * 1e3, "resnet50_ms": (t3 - t2) * 1e3}
        return ctx, feats, des, timing

    # ---- so khớp & xếp hạng ----
    def rank(self, feats: dict, config: str | None = None, exclude: set | None = None,
             top_k: int = 5):
        cfg = config or self.config
        used = config_features(cfg)
        raw, nd = {}, {}
        for n in used:
            q = transform(n, np.asarray(feats[n], float), self.zmean.get(n), self.zstd.get(n))
            raw[n] = dist_to_all(n, q, self.X[n])
            nd[n] = raw[n] / self.median[n]
        D = config_distance(nd, cfg, self.weights)
        groups = sorted({F.FEATURE_GROUP[n] for n in used})
        gd = {g: group_distance(nd, g) for g in groups if all(f in nd for f in F.GROUPS[g])}
        order = np.argsort(D, kind="stable")
        if exclude:
            order = np.array([i for i in order if self.ids[i] not in exclude])
        results = []
        for r, i in enumerate(order[:top_k], 1):
            m = self.meta[self.ids[i]]
            results.append({
                "hang": r, "id": self.ids[i], "ten_mon": m["ten_mon"], "nhom_mon": m["nhom_mon"],
                "file_path": m["file_path"], "khoang_cach": float(D[i]),
                "khoang_cach_nhom": {g: float(v[i]) for g, v in gd.items()},
                "chi_tiet": {n: {"d": float(raw[n][i]), "d_chuan_hoa": float(nd[n][i])}
                             for n in used},
            })
        return results, {"D": D, "raw": raw, "nd": nd, "group": gd, "order": order}

    def search(self, img_bgr, already_normalized=False, top_k=5, config=None, exclude=None):
        t0 = time.perf_counter()
        ctx, feats, des, timing = self.extract(img_bgr, already_normalized)
        t1 = time.perf_counter()
        results, detail = self.rank(feats, config, exclude, top_k)
        timing["so_khop_xep_hang_ms"] = (time.perf_counter() - t1) * 1e3
        timing["tong_ms"] = (time.perf_counter() - t0) * 1e3
        return {"ctx": ctx, "features": feats, "orb": des, "results": results,
                "detail": detail, "timing": timing, "config": config or self.config}
