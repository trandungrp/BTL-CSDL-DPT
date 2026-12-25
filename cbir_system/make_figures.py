"""Sinh hình minh họa và các truy vấn demo cho báo cáo Phần 3–4 (ghi vào output/)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import (Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon,  # noqa: E402
                                Rectangle)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from database import _TYPES, IMAGE_COLUMNS  # noqa: E402
from engine import CONFIGS, SearchEngine  # noqa: E402
from search import GROUP_COLORS, plot_top5, rgb, to_json  # noqa: E402

ROOT = HERE.parent
OUT = HERE / "output"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

# Truy vấn demo: một ảnh mới ngoài kho và ba ảnh truy vấn đã minh họa ở Hình 2.4–2.6
DEMOS = [
    ("vi_du_food_452_moi", ROOT / "anh_truy_van" / "vi_du_food_452_moi.jpg", {"food_452"},
     "pad_thai"),
    ("food_7", ROOT / "normalized" / "food_7.jpg", {"food_7"}, None),
    ("food_143", ROOT / "normalized" / "food_143.jpg", {"food_143"}, None),
    ("food_405", ROOT / "normalized" / "food_405.jpg", {"food_405"}, None),
]


def _box(ax, x, y, w, h, text, fc, ec="#33415c", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal")


def _arrow(ax, x0, y0, x1, y1, color="#33415c"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                                 color=color, lw=1.3))


def block_diagram():
    fig, ax = plt.subplots(figsize=(15.5, 7.4))
    ax.set_xlim(0, 15.5); ax.set_ylim(0, 7.4); ax.axis("off")
    off, on, db, out = "#e7f0fb", "#fdf0e3", "#e6f4ea", "#f3e8fd"
    ax.text(0.2, 7.1, "PHA 1 – TRÍCH RÚT VÀ LƯU TRỮ THUỘC TÍNH (Phần 3, chạy một lần)",
            fontsize=11, weight="bold", color="#1c4f8a")
    ax.text(0.2, 3.55, "PHA 2 – TÌM KIẾM (Phần 4, mỗi ảnh truy vấn)", fontsize=11,
            weight="bold", color="#a3520c")
    y, bw, gap = 5.4, 2.15, 0.45
    xs = [0.2 + i * (bw + gap) for i in range(5)]
    texts = ["K1. Kho ảnh (Phần 1)\n529 ảnh 840×840\nlabels.csv, metadata.csv",
             "K2. Tách vùng món\nđường tròn đĩa (cx,cy,r)\ntương phản màu + kết cấu\n→ food mask",
             "K3. Trích 9 bộ A1–C2\n+ mô tả ORB\n(trên vùng món)",
             "K4. Từ điển ORB 200 từ\n+ IDF → D1 (TF-IDF)\nResNet-50 → E1",
             "K5. Tham số chuẩn hóa\nz-score (bộ Euclid)\ntrung vị khoảng cách"]
    for x, t in zip(xs, texts):
        _box(ax, x, y, bw, 1.3, t, off, fs=8.6)
    for x in xs[:-1]:
        _arrow(ax, x + bw, y + .65, x + bw + gap, y + .65)
    dbx = xs[-1] + bw + gap
    _box(ax, dbx, 3.0, 2.0, 3.7, "CSDL SQLite\nfood_features.db\n\nimages\n(529 dòng)\n\n"
         "features\n(529 × 11 vector)\n\ntham_so", db, ec="#2f7d46", fs=8.8)
    _arrow(ax, xs[-1] + bw, y + .65, dbx, y + .65)
    y2, bw2, gap2 = 1.5, 1.75, 0.38
    xs2 = [0.2 + i * (bw2 + gap2) for i in range(6)]
    t2 = ["T1. Ảnh mới\nkích thước bất kỳ",
          "T2. Chuẩn hóa bố cục\nHough circle → kiểm\nđịnh → cắt vuông\nngoại tiếp → 840²",
          "T3. Tách vùng món\n+ trích 11 bộ\nthuộc tính (như K2–K4)",
          "T4. Khoảng cách\ntừng bộ: χ² / Euclid\n(z-score) / cosine",
          "T5. Chia trung vị;\nTB theo nhóm;\nghép nhóm theo\ncấu hình (A–D + E)",
          "T6. Sắp xếp D\ntăng dần\n→ lấy 5 ảnh đầu"]
    for x, t in zip(xs2, t2):
        _box(ax, x, y2, bw2, 1.35, t, on, fs=8.3)
    for x in xs2[:-1]:
        _arrow(ax, x + bw2, y2 + .67, x + bw2 + gap2, y2 + .67)
    _box(ax, dbx, 0.2, 2.0, 1.1, "KẾT QUẢ\n5 ảnh giống nhất\n+ tên món, D", out, fs=8.8, bold=True)
    _arrow(ax, xs2[-1] + bw2, y2 + 0.4, dbx, 0.75)
    g = "#2f7d46"
    bus = 3.15
    ax.plot([dbx + 1.0, dbx + 1.0], [3.0, bus], color=g, lw=1.3)
    ax.plot([xs2[2] + bw2 / 2, dbx + 1.0], [bus, bus], color=g, lw=1.3)
    for k, lab in ((2, "từ điển ORB, IDF"), (3, "vector 529 ảnh, z-score"), (4, "trung vị, trọng số")):
        xc = xs2[k] + bw2 / 2
        _arrow(ax, xc, bus, xc, y2 + 1.35, color=g)
        ax.text(xc + 0.05, bus + 0.08, lab, ha="center", va="bottom", fontsize=7.8, color=g,
                style="italic")
    fig.savefig(FIG / "so_do_khoi.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def schema_diagram():
    tables = {
        "images": ["id (PK)", "file_path, original_file, nguon",
                   "ten_mon, ten_mon_clip, clip_conf", "nhom_mon, do_dung, co_nuoc",
                   "status, reasons, method", "cx, cy, r, support",
                   "roundness, offset, radius_ratio", "brightness, saturation",
                   "mau_chu_dao, mau_phu, ti_le_mau_chu_dao",
                   "food_ratio, edge_density", "glcm_homogeneity, vanh_bat, mask_fallback"],
        "features": ["id (PK, FK → images.id)", "feature (PK)", "metric", "dim",
                     "vector (BLOB float32)"],
        "tham_so": ["ten (PK)", "kieu, shape", "gia_tri (BLOB / JSON)", "mo_ta"],
    }
    pos = {"images": (0.2, 0.3), "features": (4.6, 2.0), "tham_so": (8.6, 2.3)}
    widths = {"images": 3.7, "features": 3.3, "tham_so": 3.0}
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(0, 11.8); ax.set_ylim(0, 4.6); ax.axis("off")
    for t, cols in tables.items():
        x, y = pos[t]; w = widths[t]
        h = 0.33 * (len(cols) + 1)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc="#f7f9fc", ec="#33415c"))
        ax.add_patch(FancyBboxPatch((x, y + h - 0.33), w, 0.33, boxstyle="round,pad=0.02",
                                    fc="#33415c", ec="#33415c"))
        ax.text(x + w / 2, y + h - 0.165, t, color="white", ha="center", va="center", weight="bold")
        for i, c in enumerate(cols):
            ax.text(x + 0.1, y + h - 0.5 - 0.33 * i, c, va="center", fontsize=8.8)
    _arrow(ax, 4.6, 3.6, 3.95, 3.6)
    ax.text(4.27, 3.7, "1 – n", ha="center", fontsize=8)
    ax.text(10.1, 1.95, "từ điển ORB, IDF, z-score,\ntrung vị khoảng cách, mAP nhóm",
            ha="center", va="top", fontsize=8, style="italic", color="#555")
    fig.savefig(FIG / "so_do_csdl.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def intermediate_figure(q_img, out, name):
    ctx, feats = out["ctx"], out["features"]
    li, pl = ctx.layout_info, ctx.plate
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(3, 5, hspace=0.55, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    vis = rgb(q_img).copy()
    if li.get("method") == "hough":
        th = max(2, int(max(vis.shape[:2]) / 250))
        cv2.circle(vis, (int(li["cx"]), int(li["cy"])), int(li["r"]), (0, 255, 0), th)
    ax.imshow(vis); ax.axis("off")
    ax.set_title(f"(1) Ảnh truy vấn {q_img.shape[1]}×{q_img.shape[0]}\n+ đường tròn Hough",
                 fontsize=10)
    ax = fig.add_subplot(gs[0, 1]); ax.imshow(rgb(ctx.bgr)); ax.axis("off")
    ttl = "(2) Chuẩn hóa 840×840"
    if li.get("method") == "hough":
        ttl += (f"\nđộ tròn {li['roundness']:.3f} · lệch tâm {li['offset']:.3f}\n"
                f"tỉ lệ bán kính {li['radius_ratio']:.3f} · {li['status']}")
    ax.set_title(ttl, fontsize=9.5)
    ax = fig.add_subplot(gs[0, 2])
    vis = rgb(ctx.bgr).copy(); vis[~ctx.mask] = (vis[~ctx.mask] * 0.25).astype(np.uint8)
    for fr in (0.97 / 3, 0.97 * 2 / 3, 0.97):
        cv2.circle(vis, (int(pl["cx"]), int(pl["cy"])), int(fr * pl["r"]), (255, 255, 255), 3)
    ax.imshow(vis); ax.axis("off")
    mi = ctx.mask_info
    ax.set_title(f"(3) Vùng món + 3 vành (A4)\nfood_ratio {mi['food_ratio']:.2f} · vanh_bat "
                 f"{mi['vanh_bat']:.2f}{' · dự phòng' if mi['mask_fallback'] else ''}", fontsize=9.5)
    ax = fig.add_subplot(gs[0, 3])
    left = 0
    for L, a, b, p in feats["A3_dominant_colors"].reshape(5, 4):
        c = cv2.cvtColor(np.uint8([[[L * 255, a * 255, b * 255]]]), cv2.COLOR_LAB2RGB)[0, 0] / 255
        ax.barh(0, p, left=left, color=c, edgecolor="k")
        ax.text(left + p / 2, 0, f"{p:.2f}", ha="center", va="center", fontsize=8,
                color="white" if L < 0.5 else "black")
        left += p
    ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_title("A3 – 5 màu trội (tỉ trọng)", fontsize=10)
    ax = fig.add_subplot(gs[0, 4])
    g = cv2.resize(ctx.gray, (420, 420))
    m = cv2.resize(ctx.mask.astype(np.uint8), (420, 420), interpolation=cv2.INTER_NEAREST)
    kp = cv2.ORB_create(nfeatures=500, fastThreshold=10).detect(g, m)
    ax.imshow(cv2.drawKeypoints(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), kp, None, (255, 60, 60)))
    ax.axis("off"); ax.set_title(f"D1 – {len(kp)} điểm ORB", fontsize=10)

    def bar(pos, v, title, color, xl=None):
        a = fig.add_subplot(pos)
        a.bar(range(len(v)), v, color=color, width=1.0)
        a.set_title(title, fontsize=10); a.tick_params(labelsize=7)
        if xl:
            a.set_xlabel(xl, fontsize=8)
    bar(gs[1, 0:2], feats["A1_hsv_hist"], "A1 – Histogram HSV 256 bin (16H × 4S × 4V)",
        GROUP_COLORS["A"], "chỉ số bin = 16·H + 4·S + V")
    bar(gs[1, 2:4], feats["A4_ring_hist"], "A4 – Histogram HSV 4×4×4 theo 3 vành (3 × 64 bin)",
        GROUP_COLORS["A"], "vành 1 | vành 2 | vành 3")
    ax = fig.add_subplot(gs[1, 4], projection="polar")
    v = feats["C1_edge_orient"]; th = np.deg2rad(np.arange(18) * 10 + 5)
    ax.bar(np.concatenate([th, th + np.pi]), np.concatenate([v, v]), width=np.deg2rad(10),
           color=GROUP_COLORS["C"])
    ax.set_title("C1 – Hướng cạnh (18 bin)", fontsize=10); ax.set_yticklabels([])
    bar(gs[2, 0], feats["B2_lbp"], "B2 – LBP (10 + 18 bin)", GROUP_COLORS["B"])
    ax = fig.add_subplot(gs[2, 1])
    ax.imshow(feats["B3_gabor"][:24].reshape(4, 6), cmap="Oranges")
    ax.set_yticks(range(4), ["λ4", "λ8", "λ16", "λ32"])
    ax.set_xticks(range(6), [f"{o * 30}°" for o in range(6)], fontsize=8)
    ax.set_title("B3 – Gabor (mean)", fontsize=10)
    bar(gs[2, 2], feats["D1_orb_bovw"], "D1 – BoVW TF-IDF 200 từ", GROUP_COLORS["D"])
    bar(gs[2, 3], feats["E1_resnet50"], "E1 – ResNet-50 (2048, L2)", GROUP_COLORS["E"])
    ax = fig.add_subplot(gs[2, 4]); ax.axis("off")
    b1, a2, c2 = feats["B1_glcm"], feats["A2_color_moments"], feats["C2_shape"]
    ax.text(0, 1, "B1 GLCM (d=1 / d=3)\n"
            f" contrast    {b1[0]:.2f} / {b1[1]:.2f}\n correlation {b1[2]:.3f} / {b1[3]:.3f}\n"
            f" energy      {b1[4]:.3f} / {b1[5]:.3f}\n homogeneity {b1[6]:.3f} / {b1[7]:.3f}\n"
            f"A2 mean H,S,V {a2[0]:.2f} {a2[1]:.2f} {a2[2]:.2f}\n"
            f"   std  H,S,V {a2[3]:.2f} {a2[4]:.2f} {a2[5]:.2f}\n"
            f"C2 mật độ cạnh {c2[0]:.3f}\n   số cụm {c2[1]:.0f}, phủ đĩa {c2[2]:.2f}\n"
            f"   độ đặc {c2[3]:.2f}, vành {c2[4]:.2f}", family="DejaVu Sans Mono", fontsize=8.6,
            va="top")
    fig.suptitle(f"Kết quả trung gian của ảnh truy vấn {name}", fontsize=13)
    fig.savefig(FIG / f"trung_gian_{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def eval_figure():
    rep = json.load(open(OUT / "eval_report.json", encoding="utf-8"))
    keys = list(CONFIGS)
    new = [rep["ket_qua"][k]["mAP"] for k in keys]
    old = [rep["ket_qua_bao_cao_1"][k]["mAP"] for k in keys]
    fig, ax = plt.subplots(figsize=(12.5, 4.3))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, old, 0.4, label="Phần 2 (Bảng 2.10)", color="#9db7d5")
    ax.bar(x + 0.2, new, 0.4, label="Phần 3 (CSDL food_features.db)", color="#2a78b5")
    ax.axhline(rep["giao_thuc"]["muc_ngau_nhien"], color="#c92a2a", ls="--", lw=1,
               label="mức ngẫu nhiên 0,045")
    ax.set_xticks(x, keys, rotation=50, ha="right", fontsize=8.5)
    ax.set_ylabel("mAP"); ax.legend(fontsize=9); ax.grid(axis="y", alpha=.3)
    ax.set_title("mAP của 21 cấu hình thuộc tính (402 ảnh, 32 món)")
    fig.savefig(FIG / "danh_gia_map.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def _underline(ax, txt, dashed=False):
    """Gạch chân thuộc tính khóa (nét đứt: khóa bộ phận của thực thể yếu)."""
    fig = ax.figure
    fig.canvas.draw()
    bb = txt.get_window_extent().transformed(ax.transData.inverted())
    ax.plot([bb.x0, bb.x1], [bb.y0 - 0.03] * 2, color="#1b2a41", lw=1.2, zorder=5,
            ls=(0, (3, 2)) if dashed else "-")


def _erd_chen(ax):
    """Mức khái niệm, ký hiệu Chen."""
    ec = "#33415c"
    ax.set_xlim(0, 16); ax.set_ylim(0, 7.2); ax.axis("off")
    ax.text(0.1, 6.95, "(a) ERD – mô hình thực thể – liên kết (mức khái niệm)", fontsize=13,
            weight="bold", color="#1c4f8a", va="center")

    def link(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=ec, lw=1.2, zorder=1)

    def entity(x, y, text, weak=False, w=2.3, h=0.85):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#dbe8f8", ec=ec, lw=1.5, zorder=3))
        if weak:
            ax.add_patch(Rectangle((x - w / 2 + .08, y - h / 2 + .08), w - .16, h - .16,
                                   fc="none", ec=ec, lw=1.2, zorder=4))
        ax.text(x, y, text, ha="center", va="center", fontsize=10.5, weight="bold", zorder=5)

    def attr(x, y, name, w=1.55, h=0.62, sub=None, key=None):
        ax.add_patch(Ellipse((x, y), w, h, fc="#fdf6e3" if sub is None else "#eaf5ec", ec=ec,
                             lw=1.1, zorder=3))
        t = ax.text(x, y + (0.0 if sub is None else h * 0.27), name, ha="center", va="center",
                    fontsize=10, weight="bold" if sub or key else "normal", zorder=5)
        if sub:
            ax.text(x, y - h * 0.1, sub, ha="center", va="center", fontsize=8.3, zorder=5,
                    linespacing=1.25)
        if key:
            _underline(ax, t, dashed=key == "partial")

    E, V, P = (4.3, 3.55), (11.0, 3.55), (11.0, 0.62)
    for x, y in ((4.3, 5.9), (1.75, 5.3), (6.75, 5.45), (1.95, 1.7), (6.1, 1.45)):
        link(*E, x, y)
    attr(4.3, 5.9, "id", key="full")
    attr(1.75, 5.3, "Nguồn ảnh", 3.0, 1.35, "file_path, original_file,\nnguon")
    attr(6.75, 5.45, "Nhãn món ăn", 3.1, 1.5,
         "ten_mon, ten_mon_clip,\nclip_conf, nhom_mon,\ndo_dung, co_nuoc")
    attr(1.95, 1.7, "Kiểm định bố cục", 3.6, 1.75,
         "status, reasons, method,\ncx, cy, r, support,\nroundness, offset, radius_ratio")
    attr(6.1, 1.45, "Mô tả cấp cao", 4.0, 2.15,
         "brightness, saturation, mau_chu_dao,\nmau_phu, ti_le_mau_chu_dao,\n"
         "food_ratio, edge_density, vanh_bat,\nglcm_homogeneity, mask_fallback")
    link(*E, *V)
    for k, z in ((1.0, 3), (0.84, 4)):
        ax.add_patch(Polygon([(7.75 - .95 * k, 3.55), (7.75, 3.55 + .55 * k), (7.75 + .95 * k, 3.55),
                              (7.75, 3.55 - .55 * k)], fc="#fbe3e0" if z == 3 else "none", ec=ec,
                             lw=1.2, zorder=z))
    ax.text(7.75, 3.55, "có", ha="center", va="center", fontsize=10.5, weight="bold", zorder=5)
    ax.text(6.1, 3.68, "1", fontsize=12, weight="bold", ha="center")
    ax.text(9.2, 3.68, "N", fontsize=12, weight="bold", ha="center")
    entity(*E, "ẢNH")
    for x, name, key in ((9.4, "feature", "partial"), (11.0, "metric", None), (12.6, "dim", None),
                         (14.2, "vector", None)):
        link(*V, x, 5.2)
        attr(x, 5.2, name, 1.45, key=key)
    entity(*V, "VECTOR\nTHUỘC TÍNH", weak=True)
    for x, name, key in ((9.0, "ten", "full"), (10.4, "kieu", None), (11.8, "shape", None),
                         (13.2, "gia_tri", None), (14.6, "mo_ta", None)):
        link(*P, x, 1.95)
        attr(x, 1.95, name, 1.3, key=key)
    entity(*P, "THAM SỐ")


def _erm_tables(ax):
    """Mức quan hệ: bảng, kiểu dữ liệu, khóa; liên kết ký hiệu chân quạ."""
    ec, rh = "#33415c", 0.36
    ax.set_xlim(0, 16); ax.set_ylim(0, 7.4); ax.axis("off")
    ax.text(0.1, 7.15, "(b) ERM – mô hình quan hệ (bảng, khóa và kiểu dữ liệu trong SQLite)",
            fontsize=13, weight="bold", color="#1c4f8a", va="center")

    def table(x, top, w, name, cols, ncol=1):
        n = -(-len(cols) // ncol)
        ax.add_patch(Rectangle((x, top - rh * (n + 1.2)), w, rh * (n + 1.2), fc="#f7f9fc", ec=ec,
                               lw=1.4))
        ax.add_patch(Rectangle((x, top - rh * 1.2), w, rh * 1.2, fc=ec, ec=ec, lw=1.4))
        ax.text(x + w / 2, top - rh * .6, name, color="white", ha="center", va="center",
                fontsize=11.5, weight="bold")
        cw = w / ncol
        for i, (key, col, typ) in enumerate(cols):
            cx, y = x + cw * (i // n), top - rh * (1.7 + i % n)
            if i % n % 2:
                ax.add_patch(Rectangle((cx, y - rh / 2), cw, rh, fc="#e9eff7", ec="none"))
            ax.text(cx + .1, y, key, va="center", fontsize=8.5, weight="bold", color="#b3541e")
            ax.text(cx + .78, y, col, va="center", fontsize=9.3, weight="bold" if key else "normal")
            ax.text(cx + cw - .1, y, typ, va="center", ha="right", fontsize=8.3, color="#5b6b82")
        for k in range(1, ncol):
            ax.plot([x + cw * k] * 2, [top - rh * 1.2, top - rh * (n + 1.2)], color="#b9c5d6", lw=1)
        return top - rh * (n + 1.2)

    images = [("PK" if c == "id" else "", c, _TYPES.get(c, "TEXT")) for c in IMAGE_COLUMNS]
    table(0.2, 6.7, 7.6, "images", images, ncol=2)
    table(10.6, 6.7, 5.1, "features", [("PK, FK", "id", "TEXT"), ("PK", "feature", "TEXT"),
          ("", "metric", "TEXT"), ("", "dim", "INTEGER"), ("", "vector", "BLOB float32")])
    table(10.6, 3.3, 5.1, "tham_so", [("PK", "ten", "TEXT"), ("", "kieu", "TEXT"),
          ("", "shape", "TEXT"), ("", "gia_tri", "BLOB / JSON"), ("", "mo_ta", "TEXT")])
    y, x0, x1 = 6.7 - rh * 1.7, 7.8, 10.6
    ax.plot([x0, x1], [y, y], color=ec, lw=1.5)
    for d in (.15, .25):                                   # đúng một ảnh
        ax.plot([x0 + d] * 2, [y - .13, y + .13], color=ec, lw=1.5)
    for s in (-1, 1):                                      # nhiều vector
        ax.plot([x1 - .28, x1], [y, y + s * .15], color=ec, lw=1.5)
    ax.add_patch(Ellipse((x1 - .37, y), .18, .18, fc="white", ec=ec, lw=1.5, zorder=3))
    ax.text((x0 + x1) / 2, y + .14, "1 – N", ha="center", va="bottom", fontsize=10, weight="bold")
    ax.text((x0 + x1) / 2, y - .14, "features.id → images.id\nON DELETE CASCADE", ha="center",
            va="top", fontsize=8, color="#5b6b82")
    ax.text(13.15, 0.68, "Bảng độc lập: từ điển ORB, IDF, z-score,\ntrung vị khoảng cách, mAP nhóm",
            ha="center", va="top", fontsize=8.8, style="italic", color="#555")


def erd_diagram():
    fig, (a, b) = plt.subplots(2, 1, figsize=(15, 13.6), gridspec_kw={"hspace": 0.04})
    _erd_chen(a)
    _erm_tables(b)
    fig.savefig(FIG / "so_do_erd_erm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    block_diagram()
    schema_diagram()
    erd_diagram()
    eng = SearchEngine(str(HERE / "food_features.db"))
    qdir = OUT / "queries"; qdir.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, path, excl, truth in DEMOS:
        q = F.read_image(str(path))
        out = eng.search(q, top_k=5, exclude=excl)
        truth = truth or eng.meta[name]["ten_mon"]
        plot_top5(q, out, f"Truy vấn {name} (nhãn thật: {truth}) – 5 ảnh giống nhất",
                  FIG / f"truy_van_{name}.png")
        intermediate_figure(q, out, name)
        js = to_json(out, path.relative_to(ROOT).as_posix())
        js["nhan_that"] = truth
        with open(qdir / f"{name}_top5.json", "w", encoding="utf-8") as f:
            json.dump(js, f, ensure_ascii=False, indent=1, default=float)
        e1 = eng.rank(out["features"], "E1_resnet50", excl, 5)[0]
        summary.append({"query": name, "nhan_that": truth, "timing": out["timing"],
                        "layout": out["ctx"].layout_info, "plate": out["ctx"].plate,
                        "mask": out["ctx"].mask_info, "top5": out["results"],
                        "top5_E1": [{k: r[k] for k in ("hang", "id", "ten_mon", "khoang_cach")}
                                    for r in e1]})
    with open(OUT / "demo_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    if (OUT / "eval_report.json").exists():
        eval_figure()
    print("Đã sinh hình vào", FIG)


if __name__ == "__main__":
    main()
