"""
Tìm 5 ảnh món ăn tương đồng nhất với một ảnh mới (Yêu cầu 4).

  python search.py duong_dan_anh.jpg                # top-5, cấu hình "default"
  python search.py anh.jpg --top 5 --config chi_resnet --out ket_qua/
  python search.py ../normalized/food_7.jpg --exclude-self   # demo với ảnh đã có trong CSDL

Đầu ra: bảng top-5 (in ra màn hình), ảnh minh họa <ten>_top5.png và tệp JSON chứa
toàn bộ giá trị trung gian (đặc trưng truy vấn, khoảng cách, z-score, trọng số, độ tương đồng).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from engine import SearchEngine  # noqa: E402

ROOT = HERE.parent
GROUP_COLORS = {"A": "#2a78b5", "B": "#e07b18", "C": "#2f9e44", "D": "#c92a2a", "E": "#7b52ab"}


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plot_top5(q_img, out, title, path):
    ctx, res = out["ctx"], out["results"]
    k = len(res)
    fig = plt.figure(figsize=(3.0 * (k + 2), 6.4))
    gs = fig.add_gridspec(2, k + 2, height_ratios=[1.0, 0.75], hspace=0.35, wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rgb(q_img)); ax.set_title("Ảnh truy vấn", color="#c92a2a", fontsize=11); ax.axis("off")
    ax = fig.add_subplot(gs[0, 1])
    vis = rgb(ctx.bgr).copy()
    vis[~ctx.mask] = (vis[~ctx.mask] * 0.3).astype(np.uint8)
    ax.imshow(vis); ax.set_title("Chuẩn hóa + vùng món", fontsize=10); ax.axis("off")
    names = list(res[0]["chi_tiet"].keys())
    for j, r in enumerate(res):
        ax = fig.add_subplot(gs[0, j + 2])
        ax.imshow(rgb(F.read_image(str(ROOT / r["file_path"]))))
        ax.set_title(f"#{r['hang']} {r['id']}\n{r['ten_mon']}\nS = {r['do_tuong_dong']:.3f}",
                     fontsize=9.5)
        ax.axis("off")
        ax = fig.add_subplot(gs[1, j + 2])
        vals = [r["chi_tiet"][n]["percentile"] for n in names]
        ax.bar(range(len(names)), vals,
               color=[GROUP_COLORS[F.FEATURE_GROUP[n]] for n in names])
        ax.set_xticks(range(len(names)), [n[:2] for n in names], fontsize=8)
        ax.set_ylim(0, 100); ax.tick_params(axis="y", labelsize=7)
        ax.set_title(f"D = {r['khoang_cach_hop_nhat']:.2f}", fontsize=9)
    ax = fig.add_subplot(gs[1, :2]); ax.axis("off")
    ax.text(0.0, 0.5, "Cột: percentile khoảng cách\ntừng họ đặc trưng so với mọi cặp\n"
            "ảnh trong CSDL (thấp = giống).\nD: khoảng cách hợp nhất (z-score)\n"
            "S: độ tương đồng ∈ (0,1)", fontsize=9.5, va="center")
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def to_json(out, query_path):
    feats = {n: np.round(np.asarray(v, float), 6).tolist() for n, v in out["features"].items()}
    return {"query": str(query_path), "timing_ms": out["timing"],
            "chuan_hoa": out["ctx"].layout_info, "mat_na": out["ctx"].mask_info,
            "dac_trung_truy_van": feats, "top5": out["results"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--config", default="default")
    ap.add_argument("--db", default=str(HERE / "food_features.db"))
    ap.add_argument("--out", default=str(HERE / "output" / "queries"))
    ap.add_argument("--exclude-self", action="store_true",
                    help="loại ảnh cùng id khỏi kết quả (khi demo bằng ảnh đã có trong CSDL)")
    ap.add_argument("--loai", default="",
                    help="các id ảnh cần loại khỏi kết quả, cách nhau bằng dấu phẩy (vd: food_452)")
    ap.add_argument("--bo-warn", action="store_true",
                    help="loại các ảnh có trạng thái WARN (YC1) khỏi kết quả")
    args = ap.parse_args()

    eng = SearchEngine(args.db, config=args.config)
    img = F.read_image(args.query)
    stem = Path(args.query).stem
    exclude = {stem} if args.exclude_self else set()
    exclude |= {s.strip() for s in args.loai.split(",") if s.strip()}
    if args.bo_warn:
        exclude |= {i for i, m in eng.meta.items() if m["status"] == "WARN"}
    exclude = exclude or None
    out = eng.search(img, top_k=args.top, exclude=exclude, query_path=args.query)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    print(f"\nTruy vấn: {args.query}   (cấu hình: {args.config})")
    print(f"Thời gian: " + ", ".join(f"{k}={v:.0f}" for k, v in out["timing"].items()))
    print(f"{'Hạng':<5}{'Ảnh':<11}{'Món':<22}{'D hợp nhất':>11}{'Độ tương đồng':>15}")
    for r in out["results"]:
        print(f"{r['hang']:<5}{r['id']:<11}{r['ten_mon']:<22}{r['khoang_cach_hop_nhat']:>11.3f}"
              f"{r['do_tuong_dong']:>15.4f}")
    plot_top5(img, out, f"Truy vấn {stem} – top {args.top}", Path(args.out) / f"{stem}_top5.png")
    with open(Path(args.out) / f"{stem}_top5.json", "w", encoding="utf-8") as f:
        json.dump(to_json(out, args.query), f, ensure_ascii=False, indent=1)
    print(f"Đã lưu: {Path(args.out) / (stem + '_top5.png')} và .json")


if __name__ == "__main__":
    main()
