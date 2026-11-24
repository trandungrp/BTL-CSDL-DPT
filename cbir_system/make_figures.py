"""Sinh hình minh họa & bảng số cho báo cáo Yêu cầu 3–4 (ghi vào output/figures)."""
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
from engine import SearchEngine  # noqa: E402
from evaluate import TRANSFORMS  # noqa: E402
from search import GROUP_COLORS, plot_top5, rgb, to_json  # noqa: E402

ROOT = HERE.parent
OUT = HERE / "output"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc, ec="#33415c", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", wrap=True)


def _arrow(ax, x0, y0, x1, y1, text=None, color="#33415c", rad=0.0, tx=None, ty=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                                 color=color, lw=1.3, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text(tx if tx is not None else (x0 + x1) / 2,
                ty if ty is not None else (y0 + y1) / 2 + 0.2, text, ha="center",
                fontsize=7.5, color=color if color != "#33415c" else "#555", style="italic")


def block_diagram():
    fig, ax = plt.subplots(figsize=(15.5, 7.6))
    ax.set_xlim(0, 15.5); ax.set_ylim(0, 7.6); ax.axis("off")
    off, on, db, out = "#e7f0fb", "#fdf0e3", "#e6f4ea", "#f3e8fd"
    ax.text(0.2, 7.25, "PHA OFFLINE – LẬP CHỈ MỤC (Yêu cầu 3)", fontsize=11, weight="bold",
            color="#1c4f8a")
    ax.text(0.2, 3.75, "PHA ONLINE – TRUY VẤN (Yêu cầu 4)", fontsize=11, weight="bold",
            color="#a3520c")
    y, bw, gap = 5.6, 2.15, 0.45
    xs = [0.2 + i * (bw + gap) for i in range(5)]
    texts = ["M0. Kho ảnh\nnormalized/ 529 JPEG\n840×840 + labels.csv",
             "M1. Tiền xử lý\nđọc ảnh, tách\nvùng món (mask)",
             "M2. Trích đặc trưng\nA1–A4 màu · B1–B3 kết cấu\nC1–C2 hình dạng\nD1 ORB · E1 ResNet-50",
             "M3. Từ điển BoVW\nk-means 200 từ\n(mô tả ORB → D1)",
             "M4. Thống kê chuẩn hóa\nμ,σ vector; μ,σ và\nphân vị khoảng cách"]
    for x, t in zip(xs, texts):
        _box(ax, x, y, bw, 1.15, t, off, fs=8.6)
    for x in xs[:-1]:
        _arrow(ax, x + bw, y + .57, x + bw + gap, y + .57)
    dbx = xs[-1] + bw + gap
    _box(ax, dbx, 3.3, 2.0, 3.45,
         "CSDL SQLite\nfood_features.db\n\nimages · dishes\nfeature_types\nfeatures (BLOB)\n"
         "feature_stats\ncodebooks\nsearch_config\nquery_log\ndataset_info", db, ec="#2f7d46", fs=8.6)
    _arrow(ax, xs[-1] + bw, y + .57, dbx, y + .57)
    ax.text(0.2, y - 0.35, "Dữ liệu: ảnh → (ảnh 840², mask) → 11 vector / mô tả ORB → "
            "histogram BoVW → vector + thống kê → ghi CSDL", fontsize=8.2, color="#555",
            style="italic")
    # online
    y2, bw2, gap2 = 1.6, 1.75, 0.38
    xs2 = [0.2 + i * (bw2 + gap2) for i in range(6)]
    t2 = ["Q0. Ảnh mới\n(món ăn bất kỳ,\nkích thước bất kỳ)",
          "Q1. Chuẩn hóa bố cục\nHough → crop vuông\n840² → mask món",
          "Q2. Trích 11 họ\nđặc trưng (dùng\nchung M2 và M3)",
          "Q3. Chuẩn hóa\nvector: z-score\n(euclid) / L2 (cos)",
          "Q4. Khoảng cách\ncác họ có w > 0\ntới 529 ảnh (χ²/L2/cos)",
          "Q5. Hợp nhất\nzᵢ = (dᵢ−μᵢ)/σᵢ\nD = Σwᵢzᵢ / Σwᵢ"]
    for x, t in zip(xs2, t2):
        _box(ax, x, y2, bw2, 1.15, t, on, fs=8.4)
    for x in xs2[:-1]:
        _arrow(ax, x + bw2, y2 + .57, x + bw2 + gap2, y2 + .57)
    x6 = xs2[-1]
    _box(ax, x6, 0.1, bw2, 1.1, "Q6. Xếp hạng\nS = 1 − Φ((D−μ)/σ)\nsắp S giảm dần", on, fs=8.4)
    _box(ax, dbx, 0.1, 2.0, 1.1, "KẾT QUẢ\nTop-5 ảnh, tên món,\nđộ tương đồng S", out, fs=8.6,
         bold=True)
    _arrow(ax, x6 + bw2 / 2, y2, x6 + bw2 / 2, 1.2)
    _arrow(ax, x6 + bw2, 0.65, dbx, 0.65)
    ax.text(0.2, 1.3, "Dữ liệu: ảnh BGR → ảnh 840² + mask → 2.839 giá trị → vector chuẩn "
            "→ k×529 khoảng cách (k họ có w > 0; mặc định 4) → 529 điểm D → top-5", fontsize=8.2, color="#555",
            style="italic")
    # đọc CSDL: đường trục chung y = 3.1 rồi rẽ xuống từng khối
    g = "#2f7d46"
    bus = 3.1
    x_first = xs2[2] + bw2 / 2
    ax.plot([dbx + 1.0, dbx + 1.0], [3.3, bus], color=g, lw=1.3)
    ax.plot([x_first, dbx + 1.0], [bus, bus], color=g, lw=1.3)
    for k, lab in ((2, "từ điển BoVW"), (3, "μ, σ vector"), (4, "ma trận đặc trưng 529 ảnh"),
                   (5, "μ,σ khoảng cách; trọng số w")):
        xc = xs2[k] + bw2 / 2
        _arrow(ax, xc, bus, xc, y2 + 1.15, color=g)
        ax.text(xc + 0.05, bus + 0.08, lab, ha="center", va="bottom", fontsize=7.6, color=g,
                style="italic")
    ax.text(dbx + 1.05, bus + 0.02, "đọc CSDL", fontsize=7.6, color=g, style="italic", va="top")
    _arrow(ax, dbx + 1.6, 1.2, dbx + 1.6, 3.3, "ghi query_log", color="#7b52ab",
           tx=dbx + 1.6, ty=2.2)
    fig.savefig(FIG / "so_do_khoi.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def schema_diagram():
    tables = {
        "dishes": ["ten_mon (PK)", "nhom_mon", "so_anh"],
        "images": ["id (PK)", "file_path", "ten_mon (FK)", "nhom_mon, do_dung", "clip_conf, status",
                   "width, height", "food_ratio, mask_fallback", "n_orb, added_at"],
        "feature_types": ["name (PK)", "code, grp", "dim, metric", "description", "columns (JSON)"],
        "features": ["image_id (PK, FK)", "feature_name (PK, FK)", "vector BLOB float32",
                     "l2norm"],
        "feature_stats": ["feature_name (PK, FK)", "vec_mean, vec_std", "dist_mean, dist_std",
                          "dist_q (101 phân vị)"],
        "codebooks": ["name (PK)", "k, dim", "data BLOB"],
        "search_config": ["name (PK)", "weights (JSON)", "note"],
        "query_log": ["qid (PK)", "ts, query_path", "config, top5", "elapsed_ms"],
        "dataset_info": ["key (PK)", "value"],
    }
    pos = {"dishes": (0.2, 3.6), "images": (3.3, 2.7), "features": (6.4, 3.3),
           "feature_types": (9.5, 3.3), "feature_stats": (9.5, 0.6), "codebooks": (0.2, 0.3),
           "search_config": (3.3, 0.2), "query_log": (6.4, 0.4), "dataset_info": (0.2, 2.0)}
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(0, 12.6); ax.set_ylim(0, 6); ax.axis("off")
    for t, cols in tables.items():
        x, y = pos[t]
        h = 0.32 * (len(cols) + 1)
        ax.add_patch(FancyBboxPatch((x, y), 2.7, h, boxstyle="round,pad=0.02", fc="#f7f9fc",
                                    ec="#33415c"))
        ax.add_patch(FancyBboxPatch((x, y + h - 0.32), 2.7, 0.32, boxstyle="round,pad=0.02",
                                    fc="#33415c", ec="#33415c"))
        ax.text(x + 1.35, y + h - 0.16, t, color="white", ha="center", va="center",
                weight="bold")
        for i, c in enumerate(cols):
            ax.text(x + 0.1, y + h - 0.48 - 0.32 * i, c, va="center", fontsize=8.8)
    # quan hệ khóa ngoại (mũi tên từ bảng con -> bảng cha)
    _arrow(ax, 3.3, 4.3, 2.9, 4.3)
    _arrow(ax, 6.4, 3.75, 6.0, 3.75)
    _arrow(ax, 9.1, 3.75, 9.5, 3.75)
    _arrow(ax, 10.85, 2.3, 10.85, 3.3)
    fig.savefig(FIG / "so_do_csdl.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def intermediate_figure(eng, q_img, out, name):
    ctx, feats = out["ctx"], out["features"]
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(3, 5, hspace=0.55, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(rgb(q_img)); ax.axis("off")
    ax.set_title(f"(1) Ảnh truy vấn {q_img.shape[1]}×{q_img.shape[0]}", fontsize=10)
    ax = fig.add_subplot(gs[0, 1]); ax.imshow(rgb(ctx.bgr)); ax.axis("off")
    li = ctx.layout_info
    ax.set_title(f"(2) Chuẩn hóa 840×840\n{li['method']}" +
                 (f" r={li['r']:.0f}px" if "r" in li else ""), fontsize=10)
    ax = fig.add_subplot(gs[0, 2])
    vis = rgb(ctx.bgr).copy(); vis[~ctx.mask] = (vis[~ctx.mask] * 0.25).astype(np.uint8)
    for fr in (0.8 / 3, 1.6 / 3, 0.8):
        cv2.circle(vis, (420, 420), int(fr * 420), (255, 255, 255), 3)
    ax.imshow(vis); ax.axis("off")
    ax.set_title(f"(3) Mask vùng món ({ctx.mask_info['food_ratio']:.2f})\n+ 3 vành A4",
                 fontsize=10)
    # A3 dominant colors
    ax = fig.add_subplot(gs[0, 3])
    a3 = feats["A3_dominant_colors"].reshape(5, 4)
    left = 0
    for L, a, b, p in a3:
        c = cv2.cvtColor(np.uint8([[[L * 255, a * 255, b * 255]]]), cv2.COLOR_LAB2RGB)[0, 0] / 255
        ax.barh(0, p, left=left, color=c, edgecolor="k")
        ax.text(left + p / 2, 0, f"{p:.2f}", ha="center", va="center", fontsize=8,
                color="white" if L < 0.5 else "black")
        left += p
    ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_title("A3 – 5 màu trội (tỉ lệ)", fontsize=10)
    # ORB
    ax = fig.add_subplot(gs[0, 4])
    g = cv2.resize(ctx.gray, (420, 420))
    m = cv2.resize(ctx.mask.astype(np.uint8), (420, 420), interpolation=cv2.INTER_NEAREST)
    kp = cv2.ORB_create(nfeatures=500, fastThreshold=10).detect(g, m)
    ax.imshow(cv2.drawKeypoints(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), kp, None, (255, 60, 60)))
    ax.axis("off"); ax.set_title(f"D1 – {len(kp)} điểm ORB", fontsize=10)
    # histograms
    def bar(axpos, v, title, color, xl=None):
        ax = fig.add_subplot(axpos)
        ax.bar(range(len(v)), v, color=color, width=1.0)
        ax.set_title(title, fontsize=10); ax.tick_params(labelsize=7)
        if xl: ax.set_xlabel(xl, fontsize=8)
        return ax
    bar(gs[1, 0:2], feats["A1_hsv_hist"], "A1 – Histogram HSV 256 bin (16H×4S×4V)",
        GROUP_COLORS["A"], "chỉ số bin = 16·H + 4·S + V")
    bar(gs[1, 2:4], feats["A4_ring_hist"], "A4 – Histogram theo 3 vành (3×64 bin)",
        GROUP_COLORS["A"], "vành 1 | vành 2 | vành 3")
    ax = fig.add_subplot(gs[1, 4], projection="polar")
    v = feats["C1_edge_orient"]
    th = np.deg2rad(np.arange(18) * 10 + 5)
    ax.bar(np.concatenate([th, th + np.pi]), np.concatenate([v, v]), width=np.deg2rad(10),
           color=GROUP_COLORS["C"])
    ax.set_title("C1 – Hướng biên (18 bin)", fontsize=10); ax.set_yticklabels([])
    bar(gs[2, 0], feats["B2_lbp"], "B2 – LBP (10 + 18 bin)", GROUP_COLORS["B"])
    ax = fig.add_subplot(gs[2, 1])
    gb = feats["B3_gabor"][:24].reshape(4, 6)
    im = ax.imshow(gb, cmap="Oranges"); ax.set_yticks(range(4), ["λ4", "λ8", "λ16", "λ32"])
    ax.set_xticks(range(6), [f"{o*30}°" for o in range(6)], fontsize=8)
    ax.set_title("B3 – năng lượng Gabor (mean)", fontsize=10)
    bar(gs[2, 2], feats["D1_orb_bovw"], "D1 – BoVW 200 từ", GROUP_COLORS["D"])
    bar(gs[2, 3], feats["E1_resnet50"], "E1 – ResNet-50 (2048)", GROUP_COLORS["E"])
    ax = fig.add_subplot(gs[2, 4]); ax.axis("off")
    b1 = feats["B1_glcm"]; a2 = feats["A2_color_moments"]; c2 = feats["C2_shape"]
    txt = ("B1 GLCM (d=1 / d=3)\n"
           f" contrast    {b1[0]:.2f} / {b1[1]:.2f}\n correlation {b1[2]:.3f} / {b1[3]:.3f}\n"
           f" energy      {b1[4]:.3f} / {b1[5]:.3f}\n homogeneity {b1[6]:.3f} / {b1[7]:.3f}\n"
           f"A2 mean HSV  {a2[0]:.2f} {a2[1]:.2f} {a2[2]:.2f}\n"
           f"   std HSV   {a2[3]:.2f} {a2[4]:.2f} {a2[5]:.2f}\n"
           f"C2 mật độ cạnh {c2[0]:.3f}\n   số cụm {c2[1]:.0f}, phủ {c2[2]:.2f}\n"
           f"   độ đặc {c2[3]:.2f}, hu1 {c2[5]:.2f}")
    ax.text(0, 1, txt, family="DejaVu Sans Mono", fontsize=8.6, va="top")
    fig.suptitle(f"Giá trị đặc trưng trung gian của ảnh truy vấn ({name})", fontsize=13)
    fig.savefig(FIG / f"trung_gian_dac_trung_{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def distance_figure(eng, out, name):
    """Heatmap z-score khoảng cách từng họ × top-5 + đóng góp trọng số."""
    res = out["results"]
    names = list(res[0]["chi_tiet"].keys())
    Zm = np.array([[r["chi_tiet"][n]["z"] for r in res] for n in names])
    W = np.array([res[0]["chi_tiet"][n]["w"] for n in names])
    contrib = Zm * W[:, None] / W.sum()
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    im = axs[0].imshow(Zm, cmap="RdYlGn_r", vmin=-3, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(res)):
            axs[0].text(j, i, f"{Zm[i, j]:.2f}", ha="center", va="center", fontsize=9)
    axs[0].set_yticks(range(len(names)), [f"{n} (w={w:g})" for n, w in zip(names, W)])
    axs[0].set_xticks(range(len(res)), [f"#{r['hang']} {r['id']}" for r in res], fontsize=8.5)
    axs[0].set_title("z-score khoảng cách từng họ (âm = gần hơn trung bình CSDL)", fontsize=10)
    palette = ["#2a78b5", "#74b3e0", "#e07b18", "#2f9e44", "#c92a2a", "#7b52ab", "#888888",
               "#b5832a", "#2ab5a5", "#a52ab5", "#555555"]
    neg = np.zeros(len(res))
    pos = np.zeros(len(res))
    for i, n in enumerate(names):
        v = contrib[i]
        base = np.where(v < 0, neg, pos)
        axs[1].bar(range(len(res)), v, bottom=base, color=palette[i % len(palette)], label=n,
                   edgecolor="white", lw=0.5)
        neg = np.where(v < 0, neg + v, neg)
        pos = np.where(v >= 0, pos + v, pos)
    for j, r in enumerate(res):
        axs[1].text(j, r["khoang_cach_hop_nhat"] - 0.15,
                    f"D={r['khoang_cach_hop_nhat']:.2f}\nS={r['do_tuong_dong']:.3f}",
                    ha="center", va="top", fontsize=8.5)
    axs[1].set_xticks(range(len(res)), [f"#{r['hang']}" for r in res])
    axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_ylim(min(min(r["khoang_cach_hop_nhat"] for r in res), neg.min()) - 0.8,
                    max(0.2, pos.max() + 0.2))
    axs[1].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axs[1].set_title("Đóng góp wᵢzᵢ/Σw vào D hợp nhất", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"trung_gian_khoang_cach_{name}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


LABELS = {
    "Nhom A": "Nhóm A (màu)", "Nhom B": "Nhóm B (kết cấu)", "Nhom C": "Nhóm C (hình dạng)",
    "Nhom D": "Nhóm D (ORB)", "Nhom E": "Nhóm E (CNN)", "A–D (deu)": "A–D trọng số đều",
    "A–E (deu)": "A–E trọng số đều", "E1+A1+A4+B1 (de xuat YC2)": "E1+A1+A4+B1 (mặc định)",
    "Toi uu (coord. search, toan bo)": "Tối ưu toàn bộ (lạc quan)",
    "He thong (default)": "Hệ thống (mặc định)", "A1 HSV": "A1 HSV",
    "goc (pipeline day du)": "không biến đổi", "lat ngang": "lật ngang", "xoay 90°": "xoay 90°",
    "xoay 30°": "xoay 30°", "sang +25%": "tăng sáng 25%", "toi -25%": "giảm sáng 25%",
    "zoom 85%": "phóng to (crop 85%)", "JPEG q=30": "nén JPEG q=30",
    "anh nho 300px": "ảnh nhỏ 300×300", "dat tren nen 1200x900": "đặt trên nền 1200×900",
}


def eval_figures():
    L = lambda k: LABELS.get(k, k)  # noqa: E731
    rep = json.load(open(OUT / "eval_report.json", encoding="utf-8"))
    ab = rep["ablation"]
    keys = list(ab.keys())
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [ab[k]["mAP"] for k in keys], 0.4, label="mAP", color="#2a78b5")
    ax.bar(x + 0.2, [ab[k]["P@5"] for k in keys], 0.4, label="P@5", color="#e07b18")
    ax.set_xticks(x, [L(k) for k in keys], rotation=50, ha="right", fontsize=8.5)
    ax.legend(); ax.set_title("Hiệu quả truy hồi (LOO, nhãn ten_mon) theo cấu hình đặc trưng")
    ax.grid(axis="y", alpha=.3)
    fig.savefig(FIG / "danh_gia_ablation.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for nm, c in rep["pk_curves"].items():
        axs[0].plot(range(1, 21), c, marker="o", ms=3, label=L(nm))
    axs[0].axvline(5, color="gray", ls="--", lw=.8)
    axs[0].set_xticks(range(1, 21, 2)); axs[0].set_xlabel("k"); axs[0].set_ylabel("P@k"); axs[0].legend(fontsize=8)
    axs[0].set_title("Độ chính xác P@k"); axs[0].grid(alpha=.3)
    rob = rep["robustness"]
    ks = list(rob.keys())
    y = np.arange(len(ks))
    axs[1].barh(y + 0.2, [rob[k]["top1_tim_lai_anh_goc"] for k in ks], 0.4,
                label="Top-1 = ảnh gốc", color="#2f9e44")
    axs[1].barh(y - 0.2, [rob[k]["HR@5"] for k in ks], 0.4, label="HR@5 (loại ảnh gốc)",
                color="#7b52ab")
    axs[1].set_yticks(y, [L(k) for k in ks], fontsize=8.5); axs[1].invert_yaxis(); axs[1].set_xlim(0, 1.0)
    axs[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2); axs[1].set_title("Kiểm thử ảnh mới biến đổi (80 ảnh/phép)")
    fig.tight_layout(); fig.savefig(FIG / "danh_gia_pk_robust.png", dpi=130, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------
DEMOS = [  # (id ảnh gốc, phép biến đổi mô phỏng ảnh mới)
    ("food_452", "dat tren nen 1200x900"),   # trường hợp tốt
    ("food_281", "xoay 30°"),                # trường hợp trung bình
    ("food_7", "sang +25%"),                 # trường hợp sai món (cùng nhóm)
]


def main():
    block_diagram()
    schema_diagram()
    eng = SearchEngine(str(HERE / "food_features.db"))
    summary = []
    for iid, tname in DEMOS:
        src = F.read_image(str(ROOT / eng.meta[iid]["file_path"]))
        q = TRANSFORMS[tname](src)
        qname = f"{iid}_moi"
        qpath = OUT / "queries" / f"{qname}.jpg"
        qpath.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(qpath), q)
        out = eng.search(q, top_k=5, exclude={iid}, query_path=str(qpath))
        plot_top5(q, out, f"Truy vấn ảnh mới ({iid}, {tname}; ảnh gốc đã loại khỏi CSDL) – "
                          f"nhãn thật: {eng.meta[iid]['ten_mon']}", FIG / f"truy_van_{qname}.png")
        intermediate_figure(eng, q, out, qname)
        distance_figure(eng, out, qname)
        js = to_json(out, qpath)
        js["nhan_that"] = eng.meta[iid]["ten_mon"]
        with open(OUT / "queries" / f"{qname}.json", "w", encoding="utf-8") as f:
            json.dump(js, f, ensure_ascii=False, indent=1)
        summary.append({"query": qname, "nhan_that": eng.meta[iid]["ten_mon"],
                        "bien_doi": tname, "timing": out["timing"],
                        "layout": out["ctx"].layout_info, "mask": out["ctx"].mask_info,
                        "top5": [{k: r[k] for k in ("hang", "id", "ten_mon", "nhom_mon",
                                                    "khoang_cach_hop_nhat", "do_tuong_dong",
                                                    "chi_tiet")} for r in out["results"]]})
    with open(OUT / "demo_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    if (OUT / "eval_report.json").exists():
        eval_figures()
    print("Đã sinh hình vào", FIG)


if __name__ == "__main__":
    main()
