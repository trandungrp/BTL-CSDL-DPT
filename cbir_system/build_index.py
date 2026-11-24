"""
Xây dựng CSDL đặc trưng cho toàn bộ ảnh (Yêu cầu 3).

  python build_index.py                  # dùng ../normalized, ../labels.csv, ../metadata.csv
  python build_index.py --db food_features.db

Các bước: (1) trích đặc trưng thủ công song song nhiều tiến trình; (2) huấn luyện
từ điển ORB 200 từ và lập histogram BoVW; (3) trích ResNet-50 theo lô; (4) ghi
SQLite; (5) tính thống kê chuẩn hóa (mean/std vector, phân bố khoảng cách cặp).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from database import FeatureDB  # noqa: E402
from engine import DEFAULT_WEIGHTS, distance_stats, pairwise, transform  # noqa: E402

ROOT = HERE.parent


def _work(path: str):
    img = F.read_image(path)
    ctx = F.prepare(img, already_normalized=True)
    feats = F.extract_handcrafted(ctx)
    des = F.orb_descriptors(ctx)
    return path, feats, des, ctx.mask_info


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def dish_groups(labels: dict, ids: list[str]) -> dict[str, str]:
    """Nhóm chuẩn của từng món, lấy từ mo_ta_mon_an.csv (YC1).

    Trong labels.csv, nhom_mon là thuộc tính của TỪNG ẢNH (cùng một món có thể mang
    nhiều nhóm), nên bảng dishes không được lấy nhóm của một ảnh bất kỳ. Món không có
    trong mo_ta_mon_an.csv thì lấy nhóm xuất hiện nhiều nhất trong các ảnh của món đó.
    """
    from collections import Counter
    ref = {}
    p = ROOT / "mo_ta_mon_an.csv"
    if p.exists():
        ref = {r["ten_mon"]: r["nhom"] for r in read_csv(p)}
    votes: dict[str, Counter] = {}
    for i in ids:
        votes.setdefault(labels[i]["ten_mon"], Counter())[labels[i]["nhom_mon"]] += 1
    return {m: ref.get(m) or c.most_common(1)[0][0] for m, c in votes.items()}


def extract_all(paths: list[str], workers: int):
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (p, feats, des, minfo) in enumerate(ex.map(_work, paths, chunksize=4), 1):
            out[p] = (feats, des, minfo)
            if i % 50 == 0 or i == len(paths):
                print(f"  thủ công: {i}/{len(paths)}", flush=True)
    return out


def cnn_all(paths: list[str], batch: int = 16) -> np.ndarray:
    net = F.ResNetExtractor()
    vecs = []
    for s in range(0, len(paths), batch):
        imgs = [F.read_image(p) for p in paths[s:s + batch]]
        vecs.append(net(imgs))
        print(f"  ResNet-50: {min(s + batch, len(paths))}/{len(paths)}", flush=True)
    return np.vstack(vecs)


def compute_stats(db: FeatureDB, ids: list[str]):
    """Thống kê chuẩn hóa – và trả về ma trận khoảng cách cặp (để tính σ hợp nhất)."""
    Ds = {}
    for n in F.FEATURE_NAMES:
        X = db.matrix(n, ids)
        st = {"vec_mean": X.mean(0), "vec_std": X.std(0)}
        D = pairwise(n, transform(n, X, st))
        mu, sd, q = distance_stats(D)
        db.put_stats(n, st["vec_mean"], st["vec_std"], mu, sd, q)
        Ds[n] = (D - mu) / sd
    db.commit()
    return Ds


def fused_moments(Ds: dict, weights: dict) -> tuple[float, float]:
    used = [n for n in F.FEATURE_NAMES if weights.get(n, 0) > 0]
    wsum = sum(weights[n] for n in used)
    Fz = sum(weights[n] * Ds[n] for n in used) / wsum
    iu = np.triu_indices(len(Fz), 1)
    return float(Fz[iu].mean()), float(Fz[iu].std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "normalized"))
    ap.add_argument("--db", default=str(HERE / "food_features.db"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    labels = {r["id"]: r for r in read_csv(ROOT / "labels.csv")}
    meta = {r["id"]: r for r in read_csv(ROOT / "metadata.csv")}
    img_dir = Path(args.images)
    paths = sorted((str(p) for p in img_dir.glob("*.jpg")),
                   key=lambda p: int(Path(p).stem.split("_")[1]))
    ids = [Path(p).stem for p in paths]
    print(f"Ảnh: {len(paths)}  ->  {args.db}")

    t0 = time.time()
    hand = extract_all(paths, args.workers)
    t1 = time.time()
    print(f"Đặc trưng thủ công: {t1 - t0:.1f}s")

    codebook = F.train_codebook([hand[p][1] for p in paths], k=200)
    bovw = {p: F.bovw_histogram(hand[p][1], codebook) for p in paths}
    t2 = time.time()
    print(f"Từ điển ORB + BoVW: {t2 - t1:.1f}s")

    E = cnn_all(paths)
    t3 = time.time()
    print(f"ResNet-50: {t3 - t2:.1f}s")

    db = FeatureDB(args.db)
    db.create(reset=True)
    # bảng dishes
    counts = {}
    for i in ids:
        counts[labels[i]["ten_mon"]] = counts.get(labels[i]["ten_mon"], 0) + 1
    for mon, nhom in dish_groups(labels, ids).items():
        db.upsert_dish(mon, nhom, counts[mon])
    for k, (p, iid) in enumerate(zip(paths, ids)):
        feats, des, minfo = hand[p]
        lb, md = labels[iid], meta.get(iid, {})
        db.upsert_image({
            "id": iid, "file_path": os.path.relpath(p, ROOT).replace("\\", "/"),
            "ten_mon": lb["ten_mon"], "nhom_mon": lb["nhom_mon"], "do_dung": lb["do_dung"],
            "clip_conf": float(lb["clip_conf"]), "status": md.get("status"),
            "width": F.SIZE, "height": F.SIZE, "food_ratio": minfo["food_ratio"],
            "mask_fallback": int(minfo["mask_fallback"]), "n_orb": int(len(des)),
        })
        for n, v in feats.items():
            db.put_feature(iid, n, v)
        db.put_feature(iid, "D1_orb_bovw", bovw[p])
        db.put_feature(iid, "E1_resnet50", E[k])
    db.put_codebook("orb_bovw_200", codebook)
    db.set_info("so_anh", len(ids))
    db.set_info("tong_so_chieu", sum(F.FEATURE_DIM.values()))
    db.set_info("ngay_tao", time.strftime("%Y-%m-%d %H:%M:%S"))
    db.set_info("thu_muc_anh", os.path.relpath(img_dir, ROOT))
    db.commit()

    Ds = compute_stats(db, ids)
    w = dict(DEFAULT_WEIGHTS)
    w["_fused_mean"], w["_fused_std"] = fused_moments(Ds, w)
    db.put_config("default", w, "E1 + A1 + A4 + B1 (chọn thủ công theo hướng YC2)")
    db.commit()
    np.savez_compressed(HERE / "output" / "features_v2.npz", ids=np.array(ids),
                        **{n: db.matrix(n, ids).astype(np.float32) for n in F.FEATURE_NAMES})
    print(f"Hoàn tất trong {time.time() - t0:.1f}s; DB = {os.path.getsize(args.db)/1e6:.1f} MB")


if __name__ == "__main__":
    (HERE / "output").mkdir(exist_ok=True)
    main()
