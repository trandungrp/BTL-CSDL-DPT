"""
Module trích rút đặc trưng (Yêu cầu 3) cho hệ CBIR ảnh món ăn.

Triển khai đúng 11 họ đặc trưng đã xác định ở Yêu cầu 2 (tổng 2.839 chiều):
  A1 HSV histogram (256)      A2 Color moments (9)     A3 Dominant colors (20)
  A4 Ring histogram (192)     B1 GLCM (8)              B2 LBP (28)
  B3 Gabor (48)               C1 Edge orientation (18) C2 Shape (12)
  D1 ORB Bag-of-Visual-Words (200)                     E1 ResNet-50 (2048)

Quy trình cho một ảnh:
  ảnh gốc -> chuẩn hóa bố cục (dò bát/đĩa, crop vuông, resize 840x840)
          -> tách vùng món (food mask) -> trích 11 vector đặc trưng.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

SIZE = 840          # kích thước canvas chuẩn hóa (giống Yêu cầu 1)
WORK = 280          # kích thước làm việc cho kết cấu/hình dạng (tăng tốc)

# ----------------------------------------------------------------------------
# Danh mục đặc trưng: mã, tên đầy đủ, số chiều, độ đo khoảng cách, nhóm
# ----------------------------------------------------------------------------
FEATURES = [
    # code, name,               dim,  metric,  group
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
FEATURE_DIM = {f[1]: f[2] for f in FEATURES}
FEATURE_METRIC = {f[1]: f[3] for f in FEATURES}
FEATURE_GROUP = {f[1]: f[4] for f in FEATURES}


def feature_columns(name: str) -> list[str]:
    """Tên từng chiều – trùng quy ước cột của features_handcrafted.csv."""
    if name == "A1_hsv_hist":
        return [f"A1_H{h}_S{s}_V{v}" for h in range(16) for s in range(4) for v in range(4)]
    if name == "A2_color_moments":
        return [f"A2_{m}_{c}" for m in ("mean", "std", "skew") for c in "HSV"]
    if name == "A3_dominant_colors":
        return [f"A3_mau{i}_{c}" for i in range(1, 6) for c in ("L", "a", "b", "tile")]
    if name == "A4_ring_hist":
        return [f"A4_vong{r}_H{h}_S{s}_V{v}" for r in (1, 2, 3)
                for h in range(8) for s in range(4) for v in range(2)]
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
# 1. Đọc & chuẩn hóa bố cục
# ----------------------------------------------------------------------------
def read_image(path: str) -> np.ndarray:
    """Đọc ảnh (hỗ trợ đường dẫn Unicode trên Windows), trả về BGR uint8."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return img


def normalize_layout(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Chuẩn hóa ảnh truy vấn mới về cùng bố cục với CSDL.

    Dò vật đựng tròn bằng Hough Circle trên ảnh thu nhỏ; crop hình vuông bao
    quanh vòng tròn (pad nếu chạm biên) rồi resize 840x840. Nếu không dò được
    vòng tròn đủ lớn thì crop vuông ở tâm ảnh.
    """
    h, w = img.shape[:2]
    info = {"orig_size": [int(w), int(h)], "method": "center_crop"}
    scale = 400.0 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 5)
    sh, sw = gray.shape
    min_r = int(0.30 * min(sh, sw))
    max_r = int(0.62 * max(sh, sw))
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min(sh, sw),
                               param1=120, param2=40, minRadius=min_r, maxRadius=max_r)
    if circles is not None:
        cx, cy, r = circles[0][0] / scale
        info.update(method="hough", cx=float(cx), cy=float(cy), r=float(r))
        half = r * 1.04
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        x1, y1 = int(round(cx + half)), int(round(cy + half))
    else:
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        x1, y1 = x0 + side, y0 + side
    # đệm biên (lặp pixel biên – BORDER_REPLICATE) khi khung crop vượt biên
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = img[y0:y1, x0:x1]
    out = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return out, info


# ----------------------------------------------------------------------------
# 2. Tách vùng món ăn (food mask)
# ----------------------------------------------------------------------------
def _disk(n: int, frac: float) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2.0
    return ((xx - c) ** 2 + (yy - c) ** 2) <= (frac * n / 2.0) ** 2


def food_mask(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mặt nạ vùng món: đĩa tâm bán kính 0,80R, loại pixel giống vành/đĩa.

    Màu vật đựng được ước lượng từ vành (0,86R..0,98R); pixel trong vùng tâm
    có màu Lab gần màu vành (ΔE < 18) hoặc trắng/xám ít bão hòa được coi là
    nền đĩa. Nếu mask còn < 25% vùng tâm thì dùng toàn bộ vùng tâm.
    """
    n = img.shape[0]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    inner = _disk(n, 0.80)
    ring = _disk(n, 0.98) & ~_disk(n, 0.86)
    rim_color = np.median(lab[ring], axis=0)
    de = np.linalg.norm(lab - rim_color, axis=2)
    plate_like = (de < 18) | ((hsv[..., 1] < 30) & (hsv[..., 2] > 200))
    m = inner & ~plate_like
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                         np.ones((7, 7), np.uint8)).astype(bool)
    ratio = float(m.sum() / inner.sum())
    fallback = ratio < 0.25
    if fallback:
        m = inner
    # tỉ lệ pixel "giống vật đựng" trên vành – mô tả độ lộ vành bát/đĩa
    rim_visible = float(((de < 18) & ring).sum() / ring.sum())
    return m, {"food_ratio": ratio, "mask_fallback": fallback, "rim_visible": rim_visible}


# ----------------------------------------------------------------------------
# 3. Các bộ trích đặc trưng
# ----------------------------------------------------------------------------
def _hsv_hist(hsv: np.ndarray, mask: np.ndarray, bins: tuple[int, int, int]) -> np.ndarray:
    m = mask.astype(np.uint8)
    hist = cv2.calcHist([hsv], [0, 1, 2], m, list(bins), [0, 180, 0, 256, 0, 256])
    hist = hist.ravel().astype(np.float64)
    return hist / max(hist.sum(), 1e-9)


def f_A1_hsv_hist(ctx) -> np.ndarray:
    return _hsv_hist(ctx.hsv, ctx.mask, (16, 4, 4))


def f_A2_color_moments(ctx) -> np.ndarray:
    px = ctx.hsv[ctx.mask].astype(np.float64) / np.array([180.0, 255.0, 255.0])
    mean = px.mean(0)
    std = px.std(0)
    third = ((px - mean) ** 3).mean(0)
    skew = np.cbrt(third)                  # moment bậc 3 (Stricker & Orengo)
    return np.concatenate([mean, std, skew])


def f_A3_dominant_colors(ctx) -> np.ndarray:
    px = ctx.lab[ctx.mask].astype(np.float32)
    rng = np.random.default_rng(0)
    if len(px) > 6000:
        px = px[rng.choice(len(px), 6000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, lbl, centers = cv2.kmeans(px, 5, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lbl.ravel(), minlength=5).astype(np.float64)
    order = np.argsort(-counts)
    out = []
    for k in order:
        L, a, b = centers[k] / 255.0
        out += [L, a, b, counts[k] / counts.sum()]
    return np.array(out)


def f_A4_ring_hist(ctx) -> np.ndarray:
    n = ctx.hsv.shape[0]
    parts = []
    r_edges = (0.0, 0.80 / 3, 0.80 * 2 / 3, 0.80)
    for i in range(3):
        ring = _disk(n, r_edges[i + 1]) & ~_disk(n, r_edges[i]) if i else _disk(n, r_edges[1])
        m = ring & ctx.mask
        if m.sum() < 50:
            m = ring
        parts.append(_hsv_hist(ctx.hsv, m, (8, 4, 2)))
    return np.concatenate(parts)


def f_B1_glcm(ctx) -> np.ndarray:
    g = (ctx.gray_s // 8).astype(np.uint8)            # 32 mức xám
    g = np.where(ctx.mask_s, g, 0).astype(np.uint8)
    glcm = graycomatrix(g, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=False).astype(np.float64)
    glcm[0, 0] = 0                                     # bỏ cặp nền-nền
    glcm /= np.maximum(glcm.sum(axis=(0, 1), keepdims=True), 1e-9)
    out = []
    for prop in ("contrast", "correlation", "energy", "homogeneity"):
        v = graycoprops(glcm, prop).mean(axis=1)       # trung bình 4 hướng
        out += list(v)
    return np.array(out)


def f_B2_lbp(ctx) -> np.ndarray:
    out = []
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(ctx.gray_s, P, R, method="uniform")
        h = np.bincount(lbp[ctx.mask_s].astype(int), minlength=P + 2)[:P + 2].astype(np.float64)
        out.append(h / max(h.sum(), 1e-9))
    return np.concatenate(out)


_GABOR_BANK = None


def _gabor_bank():
    global _GABOR_BANK
    if _GABOR_BANK is None:
        bank = {}
        for lam in (4, 8, 16, 32):
            for o in range(6):
                theta = o * math.pi / 6
                sigma = 0.56 * lam
                ks = int(min(6 * sigma, 61)) | 1
                bank[(lam, o)] = cv2.getGaborKernel((ks, ks), sigma, theta, lam, 0.5, 0,
                                                    ktype=cv2.CV_32F)
                bank[(lam, o)] /= np.abs(bank[(lam, o)]).sum()
        _GABOR_BANK = bank
    return _GABOR_BANK


def f_B3_gabor(ctx) -> np.ndarray:
    g = ctx.gray_s.astype(np.float32) / 255.0
    means, stds = [], []
    for lam in (4, 8, 16, 32):
        for o in range(6):
            resp = np.abs(cv2.filter2D(g, cv2.CV_32F, _gabor_bank()[(lam, o)]))[ctx.mask_s]
            means.append(resp.mean())
            stds.append(resp.std())
    return np.array(means + stds)


def f_C1_edge_orient(ctx) -> np.ndarray:
    gx = cv2.Sobel(ctx.gray_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ctx.gray_s, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    sel = ctx.edges_s & ctx.mask_s
    h, _ = np.histogram(ang[sel], bins=18, range=(0, 180), weights=mag[sel])
    return h / max(h.sum(), 1e-9)


def f_C2_shape(ctx) -> np.ndarray:
    m = ctx.mask_s
    inner_area = _disk(m.shape[0], 0.80).sum()
    edge_density = ctx.edges_s[m].mean()
    # các cụm thành phần món (nhị phân hóa Otsu trong vùng món)
    g = cv2.GaussianBlur(ctx.gray_s, (5, 5), 0)
    _, th = cv2.threshold(g[m], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(_)
    comp = ((g > thr) & m).astype(np.uint8)
    comp = cv2.morphologyEx(comp, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(comp)
    n_clusters = int((stats[1:, cv2.CC_STAT_AREA] > 0.01 * inner_area).sum())
    cover = m.sum() / inner_area
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        solidity = cv2.contourArea(c) / max(cv2.contourArea(hull), 1e-9)
    else:
        solidity = 0.0
    hu = cv2.HuMoments(cv2.moments(m.astype(np.uint8), binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    hu = np.clip(hu, -30, 30)
    return np.array([edge_density, n_clusters, cover, solidity, ctx.mask_info["rim_visible"],
                     *hu])


# ---- D1: ORB + Bag of Visual Words -----------------------------------------
_ORB = None


def orb_descriptors(ctx) -> np.ndarray:
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=500, fastThreshold=10)
    g = cv2.resize(ctx.gray, (420, 420), interpolation=cv2.INTER_AREA)
    m = cv2.resize(ctx.mask.astype(np.uint8), (420, 420), interpolation=cv2.INTER_NEAREST)
    _, des = _ORB.detectAndCompute(g, m)
    if des is None:
        return np.zeros((0, 32), np.uint8)
    return des


def orb_to_bits(des: np.ndarray) -> np.ndarray:
    return np.unpackbits(des, axis=1).astype(np.float32)        # 256 bit / mô tả


def bovw_histogram(des: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Lượng hóa mỗi mô tả ORB vào từ gần nhất (Hamming = L1 trên bit)."""
    k = codebook.shape[0]
    if len(des) == 0:
        return np.full(k, 1.0 / k)
    bits = orb_to_bits(des)
    cb = (codebook > 0.5).astype(np.float32)
    # khoảng cách Hamming = |x| + |c| - 2 x·c
    d = bits.sum(1, keepdims=True) + cb.sum(1)[None, :] - 2 * bits @ cb.T
    words = d.argmin(1)
    h = np.bincount(words, minlength=k).astype(np.float64)
    return h / h.sum()


def train_codebook(all_des: list[np.ndarray], k: int = 200, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import MiniBatchKMeans
    X = np.vstack([orb_to_bits(d) for d in all_des if len(d)])
    rng = np.random.default_rng(seed)
    if len(X) > 60000:
        X = X[rng.choice(len(X), 60000, replace=False)]
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3,
                         max_iter=200)
    km.fit(X)
    return km.cluster_centers_.astype(np.float32)


# ---- E1: ResNet-50 ----------------------------------------------------------
class ResNetExtractor:
    """ResNet-50 (ImageNet) bỏ lớp FC; đầu ra global-average-pool 2048 chiều."""

    def __init__(self):
        import torch
        import torchvision
        self.torch = torch
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        net = torchvision.models.resnet50(weights=w)
        net.fc = torch.nn.Identity()
        self.net = net.eval()
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        torch.set_num_threads(max(1, (__import__("os").cpu_count() or 2) - 1))

    def __call__(self, imgs_bgr: list[np.ndarray]) -> np.ndarray:
        batch = []
        for img in imgs_bgr:
            rgb = cv2.cvtColor(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch.append(((rgb - self.mean) / self.std).transpose(2, 0, 1))
        with self.torch.inference_mode():
            out = self.net(self.torch.from_numpy(np.stack(batch)))
        return out.numpy().astype(np.float64)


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
    gray_s: np.ndarray       # gray ở độ phân giải làm việc 280
    mask_s: np.ndarray
    edges_s: np.ndarray
    layout_info: dict


def prepare(img_bgr: np.ndarray, already_normalized: bool) -> ImageContext:
    if already_normalized and img_bgr.shape[:2] == (SIZE, SIZE):
        img, layout = img_bgr, {"method": "da_chuan_hoa"}
    else:
        img, layout = normalize_layout(img_bgr)
    mask, minfo = food_mask(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_s = cv2.resize(gray, (WORK, WORK), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(mask.astype(np.uint8), (WORK, WORK),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    edges_s = cv2.Canny(cv2.GaussianBlur(gray_s, (3, 3), 0), 60, 150) > 0
    return ImageContext(img, cv2.cvtColor(img, cv2.COLOR_BGR2HSV),
                        cv2.cvtColor(img, cv2.COLOR_BGR2LAB), gray, mask, minfo,
                        gray_s, mask_s, edges_s, layout)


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
    out = {}
    for name, fn in HANDCRAFTED.items():
        v = np.asarray(fn(ctx), dtype=np.float64)
        assert v.shape == (FEATURE_DIM[name],), (name, v.shape)
        out[name] = np.nan_to_num(v)
    return out
