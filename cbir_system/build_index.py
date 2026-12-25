"""
Phần 3 – Trích rút thuộc tính cho toàn bộ 529 ảnh và lưu vào CSDL.

  python build_index.py                 # ../normalized, ../labels.csv, ../metadata.csv
  python build_index.py --workers 4

Các bước:
  1. Với mỗi ảnh chuẩn hóa: tách vùng món (đường tròn đĩa lấy từ metadata YC1) và tính
     9 bộ thủ công A1–C2 cùng các mô tả ORB (song song nhiều tiến trình).
  2. Học từ điển 200 từ thị giác từ mô tả ORB của cả kho, tính IDF, lập vector D1 TF-IDF.
  3. Trích vector ResNet-50 (E1) theo lô.
  4. Ghi bảng images và features vào CSDL; lưu từ điển ORB + IDF vào orb_codebook.npz
     (cần để tính D1 cho ảnh truy vấn) và thời gian chạy vào output/build_info.json.
"""
from __future__ import annotations

import argparse
import csv
import json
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
from engine import CODEBOOK_PATH  # noqa: E402

ROOT = HERE.parent


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _work(args):
    path, plate = args
    ctx = F.prepare(F.read_image(path), already_normalized=True, plate=plate)
    return path, F.extract_handcrafted(ctx), F.orb_descriptors(ctx), ctx.mask_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "normalized"))
    ap.add_argument("--db", default=str(HERE / "food_features.db"))
    ap.add_argument("--codebook", default=str(CODEBOOK_PATH))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    labels = {r["id"]: r for r in read_csv(ROOT / "labels.csv")}
    meta = {r["id"]: r for r in read_csv(ROOT / "metadata.csv")}
    paths = sorted((str(p) for p in Path(args.images).glob("*.jpg")),
                   key=lambda p: int(Path(p).stem.split("_")[1]))
    ids = [Path(p).stem for p in paths]
    print(f"Ảnh: {len(paths)}  ->  {args.db}", flush=True)

    t0 = time.time()
    jobs = [(p, {"cx": float(meta[i]["cx"]), "cy": float(meta[i]["cy"]), "r": float(meta[i]["r"])})
            for p, i in zip(paths, ids)]
    hand = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (p, feats, des, minfo) in enumerate(ex.map(_work, jobs, chunksize=4), 1):
            hand[p] = (feats, des, minfo)
            if k % 50 == 0 or k == len(paths):
                print(f"  A1–C2 + ORB: {k}/{len(paths)}", flush=True)
    t1 = time.time()

    codebook = F.train_codebook([hand[p][1] for p in paths], k=200)
    counts = np.stack([F.bovw_counts(hand[p][1], codebook) for p in paths])
    idf = F.compute_idf(counts)
    D1 = np.stack([F.bovw_tfidf(c, idf) for c in counts])
    t2 = time.time()

    net = F.ResNetExtractor()
    E = []
    for s in range(0, len(paths), 16):
        E.append(net([F.read_image(p) for p in paths[s:s + 16]]))
        print(f"  ResNet-50: {min(s + 16, len(paths))}/{len(paths)}", flush=True)
    E = np.vstack(E)
    t3 = time.time()

    db = FeatureDB(args.db)
    db.create(reset=True)
    for k, (p, iid) in enumerate(zip(paths, ids)):
        feats, des, minfo = hand[p]
        row = {**meta[iid], **labels[iid]}
        row.update({
            "file_path": os.path.relpath(p, ROOT).replace("\\", "/"),
            # bốn thuộc tính tính lại cùng mặt nạ vùng món của Phần 3
            "food_ratio": minfo["food_ratio"], "vanh_bat": minfo["vanh_bat"],
            "edge_density": minfo["edge_density"], "mask_fallback": int(minfo["mask_fallback"]),
        })
        db.put_image(row)
        feats["D1_orb_bovw"] = D1[k]
        feats["E1_resnet50"] = E[k]
        for n in F.FEATURE_NAMES:
            db.put_feature(iid, n, F.FEATURE_METRIC[n], feats[n])
    db.commit()

    F.save_codebook(args.codebook, codebook, idf)
    out = HERE / "output"
    out.mkdir(exist_ok=True)
    with open(out / "build_info.json", "w", encoding="utf-8") as f:
        json.dump({"so_anh": len(ids), "tong_so_chieu": sum(F.FEATURE_DIM.values()),
                   "ngay_tao": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "thoi_gian_s": {"A1_C2_ORB": round(t1 - t0, 1), "tu_dien_D1": round(t2 - t1, 1),
                                   "E1": round(t3 - t2, 1)}}, f, ensure_ascii=False, indent=1)
    print(f"Hoàn tất {time.time() - t0:.0f}s (A–C+ORB {t1 - t0:.0f}s, D1 {t2 - t1:.0f}s, "
          f"E1 {t3 - t2:.0f}s); CSDL {os.path.getsize(args.db) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
