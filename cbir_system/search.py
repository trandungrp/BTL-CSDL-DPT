"""
Phần 4 – Tìm 5 ảnh món ăn giống nhất với một ảnh mới.

  python search.py duong_dan_anh.jpg                       # cấu hình mặc định A–D + E
  python search.py anh.jpg --config E1_resnet50            # một trong 21 cấu hình (Bảng 2.10)
  python search.py ../normalized/food_7.jpg --exclude-self # thử bằng ảnh có sẵn trong kho
  python search.py --list-configs

Kết quả: bảng 5 ảnh xếp theo khoảng cách tăng dần (= độ tương đồng giảm dần), hình
<ten>_top5.png và tệp <ten>_top5.json chứa mọi giá trị trung gian (thông số chuẩn hóa,
mặt nạ, 11 vector thuộc tính của ảnh truy vấn, khoảng cách từng bộ và từng nhóm).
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
from engine import CONFIGS, DEFAULT_CONFIG, SearchEngine  # noqa: E402

ROOT = HERE.parent
GROUP_COLORS = {"A": "#2a78b5", "B": "#e07b18", "C": "#2f9e44", "D": "#c92a2a", "E": "#7b52ab"}
plt.rcParams.update({"font.family": "DejaVu Sans"})


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plot_top5(q_img, out, title, path):
    ctx, res = out["ctx"], out["results"]
    k = len(res)
    fig = plt.figure(figsize=(3.0 * (k + 2), 6.2))
    gs = fig.add_gridspec(2, k + 2, height_ratios=[1.0, 0.7], hspace=0.38, wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rgb(q_img)); ax.set_title("Ảnh truy vấn", color="#c92a2a", fontsize=11); ax.axis("off")
    ax = fig.add_subplot(gs[0, 1])
    vis = rgb(ctx.bgr).copy()
    vis[~ctx.mask] = (vis[~ctx.mask] * 0.3).astype(np.uint8)
    ax.imshow(vis); ax.set_title("Chuẩn hóa 840×840\n+ vùng món", fontsize=10); ax.axis("off")
    groups = list(res[0]["khoang_cach_nhom"].keys())
    for j, r in enumerate(res):
        ax = fig.add_subplot(gs[0, j + 2])
        ax.imshow(rgb(F.read_image(str(ROOT / r["file_path"]))))
        ax.set_title(f"#{r['hang']}  {r['id']}\n{r['ten_mon']}\nD = {r['khoang_cach']:.3f}",
                     fontsize=9.5)
        ax.axis("off")
        if groups:
            ax = fig.add_subplot(gs[1, j + 2])
            vals = [r["khoang_cach_nhom"][g] for g in groups]
            ax.bar(range(len(groups)), vals, color=[GROUP_COLORS[g] for g in groups])
            ax.set_xticks(range(len(groups)), groups)
            ax.set_ylim(0, 1.3); ax.axhline(1, color="gray", lw=0.7, ls="--")
            ax.tick_params(labelsize=8)
    ax = fig.add_subplot(gs[1, :2]); ax.axis("off")
    ax.text(0.0, 0.5, f"Cấu hình: {out['config']}\nD: khoảng cách (nhỏ = giống hơn)\n"
            "Cột: khoảng cách từng nhóm thuộc tính,\nđã chia trung vị CSDL (đường 1,0 =\n"
            "một cặp ảnh ở mức trung vị)", fontsize=9.5, va="center")
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def to_json(out, query_path):
    feats = {n: np.round(np.asarray(v, float), 6).tolist() for n, v in out["features"].items()}
    return {"anh_truy_van": str(query_path), "cau_hinh": out["config"],
            "thoi_gian_ms": out["timing"], "chuan_hoa": out["ctx"].layout_info,
            "duong_tron_dia": out["ctx"].plate, "mat_na": out["ctx"].mask_info,
            "thuoc_tinh_truy_van": feats, "top5": out["results"]}


def main():
    ap = argparse.ArgumentParser(description="Tìm ảnh món ăn tương đồng")
    ap.add_argument("query", nargs="?")
    ap.add_argument("-k", "--top", type=int, default=5, help="số ảnh trả về (mặc định 5)")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help=f"một trong 21 cấu hình của Bảng 2.10 (mặc định: {DEFAULT_CONFIG})")
    ap.add_argument("--db", default=str(HERE / "food_features.db"))
    ap.add_argument("--out", default=str(HERE / "output" / "queries"))
    ap.add_argument("--exclude-self", action="store_true",
                    help="loại ảnh cùng tên khỏi kết quả (khi thử bằng ảnh đã có trong kho)")
    ap.add_argument("--loai", default="", help="các id cần loại khỏi kết quả, vd: food_452")
    ap.add_argument("--list-configs", action="store_true", help="liệt kê các cấu hình")
    args = ap.parse_args()
    if args.list_configs or not args.query:
        print("Các cấu hình:", *CONFIGS, sep="\n  ")
        return

    eng = SearchEngine(args.db, config=args.config)
    img = F.read_image(args.query)
    stem = Path(args.query).stem
    exclude = {stem} if args.exclude_self else set()
    exclude |= {s.strip() for s in args.loai.split(",") if s.strip()}
    out = eng.search(img, top_k=args.top, exclude=exclude or None)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    li = out["ctx"].layout_info
    print(f"\nẢnh truy vấn: {args.query}   (cấu hình: {args.config})")
    print(f"Chuẩn hóa: {li['method']}, trạng thái {li['status']}"
          + (f" ({'; '.join(li['reasons'])})" if li["reasons"] else ""))
    print("Thời gian (ms): " + ", ".join(f"{k}={v:.0f}" for k, v in out["timing"].items()))
    print(f"{'Hạng':<6}{'Ảnh':<11}{'Món':<24}{'Khoảng cách D':>14}")
    for r in out["results"]:
        print(f"{r['hang']:<6}{r['id']:<11}{r['ten_mon']:<24}{r['khoang_cach']:>14.4f}")
    plot_top5(img, out, f"Truy vấn {stem} – {args.top} ảnh giống nhất",
              Path(args.out) / f"{stem}_top5.png")
    with open(Path(args.out) / f"{stem}_top5.json", "w", encoding="utf-8") as f:
        json.dump(to_json(out, args.query), f, ensure_ascii=False, indent=1, default=float)
    print(f"Đã lưu: {Path(args.out) / (stem + '_top5.png')} và .json")


if __name__ == "__main__":
    main()
