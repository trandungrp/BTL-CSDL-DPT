"""
Bộ máy tìm kiếm ảnh tương đồng (Yêu cầu 4).

Khối xử lý:
  [1] Tiền xử lý & chuẩn hóa bố cục ảnh truy vấn       (features.prepare)
  [2] Trích 11 họ đặc trưng                             (features.*, ResNet, BoVW)
  [3] Chuẩn hóa vector theo thống kê CSDL               (z-score / L2)
  [4] Tính khoảng cách từng họ tới toàn bộ CSDL         (chi2 / euclid / cosine)
  [5] Chuẩn hóa khoảng cách & hợp nhất có trọng số      (z-score khoảng cách)
  [6] Đổi sang độ tương đồng, xếp hạng, trả top-K
"""
from __future__ import annotations

import time
from math import erf, sqrt

import numpy as np

import features as F
from database import FeatureDB

EPS = 1e-10


# ---------------------------------------------------------------------------
# Độ đo khoảng cách
# ---------------------------------------------------------------------------
def chi2_dist(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    """χ² = ½ Σ (q-x)² / (q+x)  – cho histogram chuẩn hóa."""
    return 0.5 * (((M - q) ** 2) / (M + q + EPS)).sum(axis=1)


def euclid_dist(q, M):
    return np.sqrt(((M - q) ** 2).sum(axis=1))


def cosine_dist(q, M):
    return 1.0 - M @ q          # q, M đã chuẩn hóa L2


METRICS = {"chi2": chi2_dist, "euclid": euclid_dist, "cosine": cosine_dist}


def transform(name: str, X: np.ndarray, stats: dict) -> np.ndarray:
    """Biến đổi vector trước khi đo khoảng cách (khối [3])."""
    metric = F.FEATURE_METRIC[name]
    if metric == "euclid":
        Z = (X - stats["vec_mean"]) / (stats["vec_std"] + EPS)
        return Z / sqrt(X.shape[-1])        # chia √dim để khoảng cách không phụ thuộc số chiều
    if metric == "cosine":
        return X / (np.linalg.norm(X, axis=-1, keepdims=True) + EPS)
    return X


def pairwise(name: str, T: np.ndarray) -> np.ndarray:
    """Ma trận khoảng cách n×n (dùng cho thống kê & đánh giá)."""
    metric = F.FEATURE_METRIC[name]
    if metric == "cosine":
        D = 1.0 - T @ T.T
    elif metric == "euclid":
        sq = (T ** 2).sum(1)
        D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * T @ T.T, 0))
    else:
        n = len(T)
        D = np.zeros((n, n))
        for i in range(n):
            D[i] = chi2_dist(T[i], T)
    np.fill_diagonal(D, 0)
    return D


def distance_stats(D: np.ndarray) -> tuple[float, float, np.ndarray]:
    iu = np.triu_indices(len(D), 1)
    d = D[iu]
    return float(d.mean()), float(d.std()), np.quantile(d, np.linspace(0, 1, 101))


def phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


# ---------------------------------------------------------------------------
# Cấu hình trọng số
# ---------------------------------------------------------------------------
# Trọng số mặc định chọn thủ công theo hướng phối hợp của YC2 (E1 chính, A1/A4 màu, B1 kết cấu);
# evaluate.py so sánh với bộ trọng số tối ưu bằng CV 2-fold. Bản lưu trong CSDL được ưu tiên.
DEFAULT_WEIGHTS = {
    "A1_hsv_hist": 1.0, "A2_color_moments": 0.0, "A3_dominant_colors": 0.0,
    "A4_ring_hist": 1.0, "B1_glcm": 0.5, "B2_lbp": 0.0, "B3_gabor": 0.0,
    "C1_edge_orient": 0.0, "C2_shape": 0.0, "D1_orb_bovw": 0.0, "E1_resnet50": 4.0,
}


class SearchEngine:
    def __init__(self, db_path: str, config: str = "default", load_cnn: bool = True):
        self.db = FeatureDB(db_path)
        self.ids = self.db.image_ids()
        self.meta = {r["id"]: r for r in self.db.images()}
        self.stats = {n: self.db.stats(n) for n in F.FEATURE_NAMES}
        self.raw = {n: self.db.matrix(n, self.ids) for n in F.FEATURE_NAMES}
        self.T = {n: transform(n, self.raw[n], self.stats[n]) for n in F.FEATURE_NAMES}
        self.codebook = self.db.codebook()
        try:
            self.weights = self.db.config(config)
        except Exception:
            self.weights = dict(DEFAULT_WEIGHTS)
        self.config_name = config
        self.cnn = F.ResNetExtractor() if load_cnn else None

    # ---- khối [1]+[2] ----
    def extract(self, img_bgr: np.ndarray, already_normalized: bool = False):
        t0 = time.perf_counter()
        ctx = F.prepare(img_bgr, already_normalized)
        t1 = time.perf_counter()
        feats = F.extract_handcrafted(ctx)
        des = F.orb_descriptors(ctx)
        feats["D1_orb_bovw"] = F.bovw_histogram(des, self.codebook)
        t2 = time.perf_counter()
        feats["E1_resnet50"] = self.cnn([ctx.bgr])[0]
        t3 = time.perf_counter()
        timing = {"tien_xu_ly_ms": (t1 - t0) * 1e3, "dac_trung_thu_cong_ms": (t2 - t1) * 1e3,
                  "resnet50_ms": (t3 - t2) * 1e3}
        return ctx, feats, des, timing

    # ---- khối [3]+[4]+[5]+[6] ----
    def rank(self, feats: dict, weights: dict | None = None, exclude: set | None = None,
             top_k: int = 5):
        w = weights or self.weights
        used = [n for n in F.FEATURE_NAMES if w.get(n, 0) > 0]
        wsum = sum(w[n] for n in used)
        dist, znorm, pct = {}, {}, {}
        for n in used:
            q = transform(n, np.asarray(feats[n], float)[None, :], self.stats[n])[0]
            d = METRICS[F.FEATURE_METRIC[n]](q, self.T[n])
            st = self.stats[n]
            dist[n] = d
            znorm[n] = (d - st["dist_mean"]) / (st["dist_std"] + EPS)
            pct[n] = np.interp(d, st["dist_q"], np.linspace(0, 100, 101))
        fused = sum(w[n] * znorm[n] for n in used) / wsum
        # độ tương đồng ∈ (0,1): xác suất một cặp ảnh ngẫu nhiên trong CSDL có khoảng cách
        # hợp nhất lớn hơn (xấp xỉ chuẩn, μ/σ đo trên các cặp ảnh CSDL khi lưu cấu hình)
        mu_d = w.get("_fused_mean", 0.0)
        sigma_d = w.get("_fused_std") or sqrt(sum(w[n] ** 2 for n in used)) / wsum
        sim = np.array([1 - phi((x - mu_d) / sigma_d) for x in fused])
        order = np.argsort(fused, kind="stable")
        if exclude:
            order = np.array([i for i in order if self.ids[i] not in exclude])
        top = order[:top_k]
        results = []
        for r, i in enumerate(top, 1):
            iid = self.ids[i]
            m = self.meta[iid]
            results.append({
                "hang": r, "id": iid, "ten_mon": m["ten_mon"], "nhom_mon": m["nhom_mon"],
                "file_path": m["file_path"], "khoang_cach_hop_nhat": float(fused[i]),
                "do_tuong_dong": float(sim[i]),
                "chi_tiet": {n: {"d": float(dist[n][i]), "z": float(znorm[n][i]),
                                 "percentile": float(pct[n][i]), "w": float(w[n])}
                             for n in used},
            })
        return results, {"fused": fused, "sim": sim, "dist": dist, "z": znorm, "pct": pct,
                         "order": order}

    def search(self, img_bgr, already_normalized=False, top_k=5, weights=None, exclude=None,
               query_path=None, log=True):
        t0 = time.perf_counter()
        ctx, feats, des, timing = self.extract(img_bgr, already_normalized)
        t1 = time.perf_counter()
        results, detail = self.rank(feats, weights, exclude, top_k)
        timing["so_khop_xep_hang_ms"] = (time.perf_counter() - t1) * 1e3
        timing["tong_ms"] = (time.perf_counter() - t0) * 1e3
        if log:
            self.db.log_query(query_path or "<memory>", self.config_name,
                              [{"id": r["id"], "sim": round(r["do_tuong_dong"], 4)}
                               for r in results], timing["tong_ms"])
        return {"ctx": ctx, "features": feats, "orb": des, "results": results,
                "detail": detail, "timing": timing}
