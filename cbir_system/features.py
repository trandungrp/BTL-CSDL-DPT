"""
Phần 3 – Trích rút 11 bộ thuộc tính (5 nhóm A–E, 2 839 chiều) đúng như Phần 1–2
của báo cáo lần 1.

  A1 Histogram HSV toàn cục 16×4×4 (256)      A2 Mô-men màu mean/std/skew H,S,V (9)
  A3 Màu trội: 5 cụm K-means trong Lab (20)    A4 Histogram HSV 4×4×4 theo 3 vành (192)
  B1 GLCM d = 1, 3 – 4 thống kê Haralick (8)   B2 LBP uniform P8R1 + P16R2 (28)
  B3 Gabor 4 tần số × 6 hướng × mean/std (48)  C1 Histogram hướng cạnh Sobel 18 bin (18)
  C2 Thống kê hình dạng vùng (12)              D1 ORB Bag-of-Visual-Words TF-IDF (200)
  E1 ResNet-50 global average pooling, L2 (2048)

Mọi thuộc tính A–D chỉ tính trên vùng món ăn (food mask), đã loại vành đĩa/bát
(mục 1.4 và 2.1 báo cáo lần 1). Ảnh truy vấn mới đi qua đúng quy trình chuẩn hóa của
mục 1.2: dò đĩa/bát bằng Hough circle → kiểm định độ tròn, độ lệch tâm, tỉ lệ bán
kính → cắt hình vuông ngoại tiếp đường tròn → resize 840 × 840.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

SIZE = 840          # kích thước chuẩn hóa (mục 1.2)
WORK = 280          # độ phân giải làm việc cho kết cấu/hình dạng (chỉ để tăng tốc)
R_FALLBACK = 0.842  # mặt nạ dự phòng: tròn đồng tâm 0,842r; YC1: food_ratio = 0,709 = 0,842²

# ----------------------------------------------------------------------------
# Danh mục 11 bộ thuộc tính: mã, tên, số chiều, độ đo, nhóm.
# Độ đo lấy đúng cột `metric` của bảng features trong food_cbir.db (YC1–2):
#   chi2 cho histogram, euclid (trên giá trị chuẩn hóa z-score) cho vector thống kê,
#   cosine cho vector học sâu.
# ----------------------------------------------------------------------------
FEATURES = [
    ("A1", "A1_hsv_hist",        256, "chi2",   "A"),
    ("A2", "A2_color_moments",     9, "euclid", "A"),
    ("A3", "A3_dominant_colors",  20, "euclid", "A"),
    ("A4", "A4_ring_hist",       192, "chi2",   "A"),
    ("B1", "B1_glcm",              8, "euclid", "B"),
    ("B2", "B2_lbp",              28, "chi2",   "B"),
    ("B3", "B3_gabor",            48, "euclid", "B"),
    ("C1", "C1_edge_orient",      18, "chi2",   "C"),
    ("C2", "C2_shape",            12, "euclid", "C"),
    ("D1", "D1_orb_bovw",        200, "chi2",   "D"),
    ("E1", "E1_resnet50",       2048, "cosine", "E"),
]
FEATURE_NAMES = [f[1] for f in FEATURES]
FEATURE_CODE = {f[1]: f[0] for f in FEATURES}
FEATURE_DIM = {f[1]: f[2] for f in FEATURES}
FEATURE_METRIC = {f[1]: f[3] for f in FEATURES}
FEATURE_GROUP = {f[1]: f[4] for f in FEATURES}
GROUPS = {g: [f[1] for f in FEATURES if f[4] == g] for g in "ABCDE"}
GROUP_NAMES = {"A": "màu sắc", "B": "kết cấu", "C": "hình dạng bên trong", "D": "cục bộ",
               "E": "học sâu"}


def feature_columns(name: str) -> list[str]:
    """Tên từng chiều – theo quy ước cột của features_handcrafted.csv (YC2)."""
    if name == "A1_hsv_hist":
        return [f"A1_H{h}_S{s}_V{v}" for h in range(16) for s in range(4) for v in range(4)]
    if name == "A2_color_moments":
        return [f"A2_{m}_{c}" for m in ("mean", "std", "skew") for c in "HSV"]
    if name == "A3_dominant_colors":
        return [f"A3_mau{i}_{c}" for i in range(1, 6) for c in ("L", "a", "b", "tile")]
    if name == "A4_ring_hist":
        return [f"A4_vong{r}_H{h}_S{s}_V{v}" for r in (1, 2, 3)
                for h in range(4) for s in range(4) for v in range(4)]
    if name == "B1_glcm":
        return [f"B1_{p}_d{d}" for p in ("contrast", "correlation", "energy", "homogeneity")
                for d in (1, 3)]
    if name == "B2_lbp":
        return [f"B2_lbp8_{i}" for i in range(10)] + [f"B2_lbp16_{i}" for i in range(18)]
    if name == "B3_gabor":
        return [f"B3_{s}_lam{l}_o{o}" for s in ("mean", "std") for l in (4, 8, 16, 32)
                for o in range(6)]
    if name == "C1_edge_orient":
        return [f"C1_huong{i}" for i in range(18)]
    if name == "C2_shape":
        return ["C2_mat_do_canh", "C2_so_cum", "C2_ti_le_phu_dia", "C2_do_dac",
                "C2_vanh_bat"] + [f"C2_hu{i}" for i in range(1, 8)]
    if name == "D1_orb_bovw":
        return [f"D1_word{i}" for i in range(200)]
    if name == "E1_resnet50":
        return [f"E1_{i}" for i in range(2048)]
    raise KeyError(name)


# ----------------------------------------------------------------------------
# 1. Đọc ảnh & chuẩn hóa bố cục (mục 1.2 báo cáo lần 1)
# ----------------------------------------------------------------------------
def read_image(path: str) -> np.ndarray:
    """Đọc ảnh (hỗ trợ đường dẫn Unicode trên Windows), trả về BGR uint8."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return img


def detect_plate(img: np.ndarray) -> dict | None:
    """Dò miệng đĩa/bát bằng biến đổi Hough circle trên ảnh xám đã làm mờ.

    Trả về tâm (cx, cy), bán kính r (theo pixel ảnh gốc) và độ ủng hộ (support) –
    tỉ lệ điểm biên nằm trên đường tròn ước lượng.
    """
    h, w = img.shape[:2]
    scale = 400.0 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 5)
    sh, sw = gray.shape
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min(sh, sw),
                               param1=120, param2=40, minRadius=int(0.30 * min(sh, sw)),
                               maxRadius=int(0.62 * max(sh, sw)))
    if circles is None:
        return None
    cx, cy, r = (float(v) for v in circles[0][0])
    edges = cv2.dilate(cv2.Canny(gray, 60, 150), np.ones((3, 3), np.uint8)) > 0
    t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    xs = np.round(cx + r * np.cos(t)).astype(int)
    ys = np.round(cy + r * np.sin(t)).astype(int)
    inside = (xs >= 0) & (xs < sw) & (ys >= 0) & (ys < sh)
    support = float(edges[ys[inside], xs[inside]].mean()) if inside.any() else 0.0
    # độ tròn: khớp elip vào các điểm biên quanh đường tròn ước lượng; tỉ số trục nhỏ/
    # trục lớn = 1 khi chụp thẳng từ trên xuống, giảm khi chụp nghiêng (đĩa thành elip)
    yy, xx = np.nonzero(edges)
    near = np.abs(np.hypot(xx - cx, yy - cy) - r) < 0.06 * r
    roundness = 1.0
    if near.sum() >= 20:
        (_, _), (a, b), _ = cv2.fitEllipse(np.stack([xx[near], yy[near]], 1).astype(np.float32))
        roundness = float(min(a, b) / max(a, b))
    half = min(h, w) / 2.0
    return {"cx": cx / scale, "cy": cy / scale, "r": r / scale, "support": support,
            "roundness": roundness,
            "offset": float(math.hypot(cx / scale - w / 2, cy / scale - h / 2) / half),
            "radius_ratio": float(r / scale / half),
            "inside": float(inside.mean())}


def normalize_layout(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Chuẩn hóa bố cục ảnh mới như mục 1.2: cắt hình vuông ngoại tiếp đường tròn
    đĩa/bát đã phát hiện (tâm đĩa về tâm ảnh) rồi resize 840 × 840.

    Kèm trạng thái kiểm tra OK/WARN và lý do cảnh báo như quality.csv của YC1.
    """
    h, w = img.shape[:2]
    info = {"orig_size": [int(w), int(h)], "reasons": []}
    plate = detect_plate(img)
    if plate is not None:
        info.update(method="hough", **plate)
        cx, cy, r = plate["cx"], plate["cy"], plate["r"]
        x0, y0 = int(round(cx - r)), int(round(cy - r))
        x1, y1 = int(round(cx + r)), int(round(cy + r))
        if plate["inside"] < 1.0:
            info["reasons"].append("đĩa bị cắt khỏi khung")
    else:
        info["method"] = "center_crop"
        info["reasons"].append("không phát hiện đĩa/bát tròn – cắt vuông giữa ảnh")
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        x1, y1 = x0 + side, y0 + side
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:   # khung vuông vượt biên ảnh: đệm bằng cách lặp pixel biên
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    out = cv2.resize(img[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    info["status"] = "WARN" if info["reasons"] else "OK"
    return out, info


# ----------------------------------------------------------------------------
# 2. Tách vùng món ăn khỏi vành đĩa/bát (mục 1.4)
# ----------------------------------------------------------------------------
def _circle(n: int, plate: dict, frac: float) -> np.ndarray:
    """Hình tròn đồng tâm với đĩa/bát, bán kính frac·r."""
    yy, xx = np.mgrid[0:n, 0:n]
    return (xx - plate["cx"]) ** 2 + (yy - plate["cy"]) ** 2 <= (frac * plate["r"]) ** 2


def _local_std(gray: np.ndarray, k: int = 7) -> np.ndarray:
    g = gray.astype(np.float32)
    m = cv2.blur(g, (k, k))
    return np.sqrt(np.maximum(cv2.blur(g * g, (k, k)) - m * m, 0))


def plate_of_normalized(img: np.ndarray) -> dict:
    """Đường tròn đĩa/bát trên ảnh đã chuẩn hóa (dò lại bằng Hough như YC1)."""
    p = detect_plate(img)
    n = img.shape[0]
    if p is None:
        return {"cx": (n - 1) / 2, "cy": (n - 1) / 2, "r": 0.94 * n / 2}
    return {"cx": p["cx"], "cy": p["cy"], "r": min(p["r"], n / 2)}


def food_mask(img: np.ndarray, plate: dict) -> tuple[np.ndarray, dict]:
    """Mặt nạ vùng món dựa trên độ tương phản MÀU và KẾT CẤU giữa phần giữa đĩa với
    phần vành (mục 1.4). Khi phương pháp chính thất bại, dùng mặt nạ dự phòng là hình
    tròn đồng tâm với bán kính ước lượng (mask_fallback = True).

    Trả về mask và các thuộc tính mô tả của YC1:
      food_ratio – tỉ lệ diện tích món ăn trên diện tích đĩa,
      vanh_bat   – bề rộng tương đối của vành đĩa/bát (tính từ mép đĩa vào tới món),
      edge_density – mật độ cạnh trong vùng món (thêm ở prepare()).
    """
    n = img.shape[0]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inside = _circle(n, plate, 0.97)
    rim = inside & ~_circle(n, plate, 0.85)            # dải vành 0,85r–0,97r
    # tương phản màu so với màu vành; kênh L lấy trọng số 0,5 để bóng đổ trên mặt đĩa
    # (chủ yếu làm tối đi) không bị coi là món
    diff = (lab - np.median(lab[rim], axis=0)) * np.array([0.5, 1.0, 1.0], np.float32)
    de = np.linalg.norm(diff, axis=2)
    tex = _local_std(gray)                                           # kết cấu cục bộ 7×7
    contrast = inside & ((de > 22) | (tex > np.percentile(tex[rim], 75) + 12))
    food = cv2.morphologyEx(contrast.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    food = cv2.morphologyEx(food, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(bool) & inside
    plate_area = float(np.pi * plate["r"] ** 2)
    ratio = float(food.sum() / plate_area)
    # thất bại: gần như không tách được gì, hoặc “món” phủ kín cả vành
    fallback = ratio < 0.05 or ratio > 0.85
    if fallback:
        food = _circle(n, plate, R_FALLBACK)
        ratio = float(food.sum() / plate_area)
    # vanh_bat: 24 tia từ mép đĩa vào tâm, mỗi tia 10 bước; đếm số bước còn là vành
    # (chưa gặp điểm tương phản với vành) – trung bình trên các tia, thang 0–1
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    steps = plate["r"] * (0.97 - 0.97 * np.arange(10) / 10)
    xs = np.clip(np.round(plate["cx"] + steps[None, :] * np.cos(th)[:, None]).astype(int), 0, n - 1)
    ys = np.clip(np.round(plate["cy"] + steps[None, :] * np.sin(th)[:, None]).astype(int), 0, n - 1)
    hit = cv2.morphologyEx(contrast.astype(np.uint8), cv2.MORPH_OPEN,
                           np.ones((7, 7), np.uint8)).astype(bool)[ys, xs]
    first = np.where(hit.any(1), hit.argmax(1), 10)
    vanh_bat = float(first.mean() / 10)
    return food, {"food_ratio": ratio, "mask_fallback": bool(fallback), "vanh_bat": vanh_bat}


# ----------------------------------------------------------------------------
# 3. Các bộ trích thuộc tính (mục 2.3)
# ----------------------------------------------------------------------------
def _hsv_hist(hsv: np.ndarray, mask: np.ndarray, bins: tuple[int, int, int]) -> np.ndarray:
    hist = cv2.calcHist([hsv], [0, 1, 2], mask.astype(np.uint8), list(bins),
                        [0, 180, 0, 256, 0, 256]).ravel().astype(np.float64)
    return hist / max(hist.sum(), 1e-9)               # chuẩn hóa L1


def f_A1_hsv_hist(ctx) -> np.ndarray:
    """A1: lượng tử hóa HSV thành lưới 16 × 4 × 4, đếm điểm ảnh mỗi ô, chuẩn hóa L1."""
    return _hsv_hist(ctx.hsv, ctx.mask, (16, 4, 4))


def f_A2_color_moments(ctx) -> np.ndarray:
    """A2: trung bình, độ lệch chuẩn và độ xiên của từng kênh H, S, V (thang 0–1)."""
    px = ctx.hsv[ctx.mask].astype(np.float64) / np.array([180.0, 255.0, 255.0])
    mean = px.mean(0)
    std = px.std(0)
    skew = np.cbrt(((px - mean) ** 3).mean(0))
    return np.concatenate([mean, std, skew])


def f_A3_dominant_colors(ctx) -> np.ndarray:
    """A3: K-means 5 cụm trong không gian Lab; mỗi cụm lưu L, a, b (thang 0–1, 0,5 là
    trung tính với a, b) và tỉ trọng diện tích; xếp theo tỉ trọng giảm dần."""
    px = ctx.lab[ctx.mask].astype(np.float32)
    if len(px) > 6000:
        px = px[np.random.default_rng(0).choice(len(px), 6000, replace=False)]
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, centers = cv2.kmeans(px, 5, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lbl.ravel(), minlength=5).astype(np.float64)
    out = []
    for k in np.argsort(-counts):
        L, a, b = centers[k] / 255.0
        out += [L, a, b, counts[k] / counts.sum()]
    return np.array(out)


def f_A4_ring_hist(ctx) -> np.ndarray:
    """A4: chia vùng món thành 3 vành đồng tâm, mỗi vành histogram HSV 4 × 4 × 4."""
    n = ctx.hsv.shape[0]
    edges = np.array([0, 1 / 3, 2 / 3, 1]) * 0.97
    parts = []
    for i in range(3):
        ring = _circle(n, ctx.plate, edges[i + 1])
        if i:
            ring &= ~_circle(n, ctx.plate, edges[i])
        m = ring & ctx.mask
        parts.append(_hsv_hist(ctx.hsv, m if m.sum() >= 50 else ring, (4, 4, 4)))
    return np.concatenate(parts)


def f_B1_glcm(ctx) -> np.ndarray:
    """B1: GLCM ở khoảng cách d = 1 và d = 3 (trung bình 4 hướng), mỗi khoảng cách lấy
    4 thống kê Haralick: contrast, correlation, energy, homogeneity."""
    g = (ctx.gray_s // 8).astype(np.uint8) + 1                # mức 1..32, 0 dành cho nền
    g = np.where(ctx.mask_s, g, 0).astype(np.uint8)
    glcm = graycomatrix(g, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=33, symmetric=True, normed=False).astype(np.float64)
    glcm = glcm[1:, 1:]                                       # chỉ cặp điểm cùng thuộc vùng món
    glcm /= np.maximum(glcm.sum(axis=(0, 1), keepdims=True), 1e-9)
    out = []
    for prop in ("contrast", "correlation", "energy", "homogeneity"):
        out += list(graycoprops(glcm, prop).mean(axis=1))
    return np.array(out)


def f_B2_lbp(ctx) -> np.ndarray:
    """B2: histogram LBP dạng uniform ở hai bán kính (P = 8, R = 1) và (P = 16, R = 2)."""
    out = []
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(ctx.gray_s, P, R, method="uniform")
        h = np.bincount(lbp[ctx.mask_s].astype(int), minlength=P + 2)[:P + 2].astype(np.float64)
        out.append(h / max(h.sum(), 1e-9))
    return np.concatenate(out)


_GABOR_BANK = None


def _gabor_bank():
    """Ngân hàng lọc 4 tần số (bước sóng 4, 8, 16, 32 px) × 6 hướng (0°–150°)."""
    global _GABOR_BANK
    if _GABOR_BANK is None:
        bank = {}
        for lam in (4, 8, 16, 32):
            for o in range(6):
                sigma = 0.56 * lam
                ks = int(min(6 * sigma, 61)) | 1
                k = cv2.getGaborKernel((ks, ks), sigma, o * math.pi / 6, lam, 0.5, 0,
                                       ktype=cv2.CV_32F)
                bank[(lam, o)] = k / np.abs(k).sum()
        _GABOR_BANK = bank
    return _GABOR_BANK


def f_B3_gabor(ctx) -> np.ndarray:
    """B3: mỗi đáp ứng Gabor lấy trung bình và độ lệch chuẩn trên vùng món."""
    g = ctx.gray_s.astype(np.float32) / 255.0
    means, stds = [], []
    for lam in (4, 8, 16, 32):
        for o in range(6):
            resp = np.abs(cv2.filter2D(g, cv2.CV_32F, _gabor_bank()[(lam, o)]))[ctx.mask_s]
            means.append(resp.mean())
            stds.append(resp.std())
    return np.array(means + stds)


def f_C1_edge_orient(ctx) -> np.ndarray:
    """C1: gradient Sobel, lượng tử góc thành 18 bin (10°/bin), trọng số là biên độ."""
    gx = cv2.Sobel(ctx.gray_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ctx.gray_s, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    m = ctx.mask_s
    h, _ = np.histogram(ang[m], bins=18, range=(0, 180), weights=mag[m])
    return h / max(h.sum(), 1e-9)


def f_C2_shape(ctx) -> np.ndarray:
    """C2: mật độ cạnh, số cụm thành phần, tỉ lệ phủ đĩa (food_ratio), độ đặc, bề rộng
    vành bát (vanh_bat) và 7 mô-men Hu của vùng món (−sign·log10|h|)."""
    m = ctx.mask_s
    plate_area = np.pi * (ctx.plate["r"] * WORK / SIZE) ** 2
    g = cv2.GaussianBlur(ctx.gray_s, (5, 5), 0)
    thr, _ = cv2.threshold(g[m], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    comp = cv2.morphologyEx(((g > thr) & m).astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(comp)
    n_clusters = max(1, int((stats[1:, cv2.CC_STAT_AREA] > 0.01 * plate_area).sum()))
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = 0.0
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        solidity = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1e-9)
    hu = cv2.HuMoments(cv2.moments(m.astype(np.uint8), binaryImage=True)).ravel()
    hu = np.clip(-np.sign(hu) * np.log10(np.abs(hu) + 1e-30), -30, 30)
    mi = ctx.mask_info
    return np.array([mi["edge_density"], n_clusters, mi["food_ratio"], solidity,
                     mi["vanh_bat"], *hu])


# ---- D1: ORB + Bag-of-Visual-Words (TF-IDF) ---------------------------------
_ORB = None


def orb_descriptors(ctx) -> np.ndarray:
    """Phát hiện điểm đặc trưng ORB (tối đa 500) trong vùng món."""
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=500, fastThreshold=10)
    g = cv2.resize(ctx.gray, (420, 420), interpolation=cv2.INTER_AREA)
    m = cv2.resize(ctx.mask.astype(np.uint8), (420, 420), interpolation=cv2.INTER_NEAREST)
    _, des = _ORB.detectAndCompute(g, m)
    return np.zeros((0, 32), np.uint8) if des is None else des


def orb_to_bits(des: np.ndarray) -> np.ndarray:
    return np.unpackbits(des, axis=1).astype(np.float32)        # 256 bit / mô tả


def train_codebook(all_des: list[np.ndarray], k: int = 200, seed: int = 0) -> np.ndarray:
    """Phân cụm toàn bộ mô tả ORB của kho ảnh thành k = 200 “từ thị giác”."""
    from sklearn.cluster import MiniBatchKMeans
    X = np.vstack([orb_to_bits(d) for d in all_des if len(d)])
    if len(X) > 60000:
        X = X[np.random.default_rng(seed).choice(len(X), 60000, replace=False)]
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3,
                         max_iter=200)
    km.fit(X)
    return km.cluster_centers_.astype(np.float32)


def save_codebook(path, codebook: np.ndarray, idf: np.ndarray):
    """Lưu từ điển ORB và IDF thành tệp mô hình (dùng để tính D1 cho ảnh truy vấn)."""
    np.savez_compressed(path, codebook=codebook.astype(np.float32), idf=idf.astype(np.float32))


def load_codebook(path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        return z["codebook"].astype(np.float32), z["idf"].astype(np.float64)


def bovw_counts(des: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Gán mỗi mô tả vào từ gần nhất (khoảng cách Hamming) và đếm tần suất."""
    k = codebook.shape[0]
    if len(des) == 0:
        return np.zeros(k)
    bits = orb_to_bits(des)
    cb = (codebook > 0.5).astype(np.float32)
    d = bits.sum(1, keepdims=True) + cb.sum(1)[None, :] - 2 * bits @ cb.T
    return np.bincount(d.argmin(1), minlength=k).astype(np.float64)


def compute_idf(all_counts: np.ndarray) -> np.ndarray:
    """IDF của từng từ trên kho ảnh: log((1 + N) / (1 + df)) + 1."""
    N = len(all_counts)
    df = (all_counts > 0).sum(0)
    return np.log((1.0 + N) / (1.0 + df)) + 1.0


def bovw_tfidf(counts: np.ndarray, idf: np.ndarray) -> np.ndarray:
    """Histogram tần suất từ có trọng số TF-IDF, chuẩn hóa L1."""
    if counts.sum() == 0:
        return np.full(len(idf), 1.0 / len(idf))
    v = counts / counts.sum() * idf
    return v / v.sum()


# ---- E1: ResNet-50 ----------------------------------------------------------
class ResNetExtractor:
    """ResNet-50 tiền huấn luyện ImageNet; vector tại tầng global average pooling
    (2 048 chiều), chuẩn hóa L2."""

    def __init__(self):
        import os
        import torch
        import torchvision
        self.torch = torch
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = torch.nn.Identity()
        self.net = net.eval()
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    def __call__(self, imgs_bgr: list[np.ndarray]) -> np.ndarray:
        batch = []
        for img in imgs_bgr:
            rgb = cv2.cvtColor(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch.append(((rgb - self.mean) / self.std).transpose(2, 0, 1))
        with self.torch.inference_mode():
            out = self.net(self.torch.from_numpy(np.stack(batch))).numpy().astype(np.float64)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# 4. Ngữ cảnh ảnh & hàm trích tổng
# ----------------------------------------------------------------------------
@dataclass
class ImageContext:
    bgr: np.ndarray
    hsv: np.ndarray
    lab: np.ndarray
    gray: np.ndarray
    mask: np.ndarray
    mask_info: dict
    gray_s: np.ndarray       # ảnh xám ở độ phân giải làm việc 280 × 280
    mask_s: np.ndarray
    layout_info: dict
    plate: dict              # đường tròn đĩa/bát trên ảnh 840 × 840: cx, cy, r


def prepare(img_bgr: np.ndarray, already_normalized: bool, plate: dict | None = None) -> ImageContext:
    """Ảnh trong kho (đã chuẩn hóa ở YC1) dùng trực tiếp, đường tròn đĩa lấy từ
    metadata YC1 (cx, cy, r); ảnh mới thì chuẩn hóa bố cục rồi dò lại đường tròn đĩa."""
    if already_normalized and img_bgr.shape[:2] == (SIZE, SIZE):
        img, layout = img_bgr, {"method": "da_chuan_hoa_YC1", "status": "OK", "reasons": []}
    else:
        img, layout = normalize_layout(img_bgr)
    plate = plate or plate_of_normalized(img)
    mask, minfo = food_mask(img, plate)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_s = cv2.resize(gray, (WORK, WORK), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(mask.astype(np.uint8), (WORK, WORK),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    edges_s = cv2.Canny(cv2.GaussianBlur(gray_s, (3, 3), 0), 60, 150) > 0
    minfo["edge_density"] = float(edges_s[mask_s].mean())
    return ImageContext(img, cv2.cvtColor(img, cv2.COLOR_BGR2HSV),
                        cv2.cvtColor(img, cv2.COLOR_BGR2LAB), gray, mask, minfo,
                        gray_s, mask_s, layout, plate)


HANDCRAFTED = {
    "A1_hsv_hist": f_A1_hsv_hist,
    "A2_color_moments": f_A2_color_moments,
    "A3_dominant_colors": f_A3_dominant_colors,
    "A4_ring_hist": f_A4_ring_hist,
    "B1_glcm": f_B1_glcm,
    "B2_lbp": f_B2_lbp,
    "B3_gabor": f_B3_gabor,
    "C1_edge_orient": f_C1_edge_orient,
    "C2_shape": f_C2_shape,
}


def extract_handcrafted(ctx: ImageContext) -> dict[str, np.ndarray]:
    """9 bộ thuộc tính thủ công A1–C2 (D1 cần từ điển, E1 cần mạng – tính riêng)."""
    out = {}
    for name, fn in HANDCRAFTED.items():
        v = np.asarray(fn(ctx), dtype=np.float64)
        assert v.shape == (FEATURE_DIM[name],), (name, v.shape)
        out[name] = np.nan_to_num(v)
    return out
