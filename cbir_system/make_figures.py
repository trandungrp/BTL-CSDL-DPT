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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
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
    ax.bar(x - 0.2, old, 0.4, label="Báo cáo lần 1 (Bảng 2.10)", color="#9db7d5")
    ax.bar(x + 0.2, new, 0.4, label="CSDL Phần 3 (trích rút lại)", color="#2a78b5")
    ax.axhline(rep["giao_thuc"]["muc_ngau_nhien"], color="#c92a2a", ls="--", lw=1,
               label="mức ngẫu nhiên 0,045")
    ax.set_xticks(x, keys, rotation=50, ha="right", fontsize=8.5)
    ax.set_ylabel("mAP"); ax.legend(fontsize=9); ax.grid(axis="y", alpha=.3)
    ax.set_title("mAP của 21 cấu hình thuộc tính (402 ảnh, 32 món)")
    fig.savefig(FIG / "danh_gia_map.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    block_diagram()
    schema_diagram()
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
