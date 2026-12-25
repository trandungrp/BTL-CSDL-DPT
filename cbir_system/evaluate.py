"""
Phần 4 – Đánh giá hệ thống tìm kiếm theo đúng giao thức mục 2.6 báo cáo lần 1.

Giao thức (tái lập chính xác Bảng 2.10 từ features.npz – xem tai_lap_bang_2_10.csv):
  • Tập đánh giá: các món có từ 5 ảnh trở lên (402 ảnh, 32 món) – ở tập này mức ngẫu
    nhiên của P@K đúng bằng 0,045 như báo cáo nêu.
  • Mỗi ảnh lần lượt làm truy vấn, xếp hạng các ảnh còn lại của tập theo khoảng cách;
    kết quả đúng nếu cùng món (ten_mon).
  • Chỉ số: P@5, P@10, mAP, kNN acc (bỏ phiếu đa số của 5 ảnh gần nhất) và tỉ số khoảng
    cách trung bình trong lớp / giữa lớp (càng nhỏ càng tốt).
  • 21 cấu hình: 11 bộ riêng lẻ, 5 nhóm, A+B, A+B+C, A+B+C+D đều / có trọng số, A–D + E.
  • Giá trị thông tin từng bộ thủ công: Fisher score TB/max và Mutual Information TB.

  python evaluate.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from database import FeatureDB  # noqa: E402
from engine import (CHANCE, CONFIGS, MAP_NHOM, config_distance, group_weights, median_pair,  # noqa: E402
                    pairwise, transform)

ROOT = HERE.parent
OUT = HERE / "output"
GROUP_CFG = {"A": "A_mau", "B": "B_ket_cau", "C": "C_hinh_dang", "D": "D_cuc_bo", "E": "E_cnn"}


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def eval_subset(labels: np.ndarray, min_images: int = 5) -> np.ndarray:
    _, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    return np.where(cnt[inv] >= min_images)[0]


def chance_level(y: np.ndarray) -> float:
    _, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
    return float(((cnt[inv] - 1) / (len(y) - 1)).mean())


def metrics(D: np.ndarray, y: np.ndarray) -> dict:
    """D: ma trận khoảng cách trên tập đánh giá; y: nhãn món."""
    n = len(y)
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="stable")[:, :n - 1]
    rel = y[order] == y[:, None]
    n_rel = rel.sum(1)
    ap = (np.cumsum(rel, 1) / np.arange(1, n) * rel).sum(1) / n_rel
    knn = np.mean([Counter(y[order[i, :5]]).most_common(1)[0][0] == y[i] for i in range(n)])
    np.fill_diagonal(D, np.nan)
    same = y[:, None] == y[None, :]
    np.fill_diagonal(same, False)
    diff = y[:, None] != y[None, :]
    return {"P5": float(rel[:, :5].mean()), "P10": float(rel[:, :10].mean()),
            "mAP": float(ap.mean()), "kNN_acc": float(knn),
            "trong/giua": float(np.nanmean(D[same]) / np.nanmean(D[diff])),
            "_ap": ap}


def normalized_distances(mats: dict) -> dict:
    """Khoảng cách từng bộ trên toàn bộ ảnh, chia trung vị khoảng cách cặp."""
    nd = {}
    for n, X in mats.items():
        zm = zs = None
        if F.FEATURE_METRIC[n] == "euclid":
            zm, zs = X.mean(0), X.std(0)
        D = pairwise(n, transform(n, X, zm, zs))
        nd[n] = D / median_pair(D)
    return nd


def ablation(nd_full: dict, sub: np.ndarray, y: np.ndarray) -> tuple[dict, dict, dict]:
    nd = {n: D[np.ix_(sub, sub)] for n, D in nd_full.items()}
    res = {}
    singles = [c for c, (kind, arg) in CONFIGS.items()
               if kind == "feat" or (kind == "groups" and len(arg) == 1)]
    for cfg in singles:            # bộ riêng lẻ và từng nhóm trước (để có mAP nhóm)
        res[cfg] = metrics(config_distance(nd, cfg, {}), y)
    map_nhom = {g: res[c]["mAP"] for g, c in GROUP_CFG.items()}
    w = group_weights(map_nhom)
    for cfg in CONFIGS:
        if cfg not in res:
            res[cfg] = metrics(config_distance(nd, cfg, w), y)
    return {c: res[c] for c in CONFIGS}, map_nhom, w


def information_value(mats: dict, sub: np.ndarray, y: np.ndarray) -> dict:
    """Fisher score (phương sai giữa lớp / trong lớp) và Mutual Information từng chiều."""
    from sklearn.feature_selection import mutual_info_classif
    cls, inv = np.unique(y, return_inverse=True)
    out = {}
    for n in F.FEATURE_NAMES[:-1]:
        X = mats[n][sub]
        mu = X.mean(0)
        nb = np.bincount(inv).astype(float)
        mk = np.stack([X[inv == k].mean(0) for k in range(len(cls))])
        vk = np.stack([X[inv == k].var(0) for k in range(len(cls))])
        fisher = (nb[:, None] * (mk - mu) ** 2).sum(0) / ((nb[:, None] * vk).sum(0) + 1e-12)
        mi = mutual_info_classif(X, inv, random_state=0)
        out[n] = {"so_chieu": X.shape[1], "fisher_TB": float(fisher.mean()),
                  "fisher_max": float(fisher.max()), "MI_TB": float(mi.mean())}
    return out


def save_table(path: Path, res: dict):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cau_hinh", "P5", "P10", "mAP", "kNN_acc", "trong/giua"])
        for k, v in res.items():
            w.writerow([k] + [round(v[m], 3) for m in ("P5", "P10", "mAP", "kNN_acc", "trong/giua")])


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    labels = {r["id"]: r["ten_mon"] for r in read_csv(ROOT / "labels.csv")}

    # ---------- (1) tái lập Bảng 2.10 từ vector của báo cáo lần 1 ----------
    z = np.load(ROOT / "features.npz", allow_pickle=True)
    ids_old = [str(i) for i in z["ids"]]
    y_old = np.array([labels[i] for i in ids_old])
    sub_old = eval_subset(y_old)
    nd_old = normalized_distances({n: z[n].astype(np.float64) for n in F.FEATURE_NAMES})
    res_old, map_old, w_old = ablation(nd_old, sub_old, y_old[sub_old])
    save_table(OUT / "tai_lap_bang_2_10.csv", res_old)
    bang_2_10 = {r[""]: r for r in read_csv(ROOT / "ablation.csv")}
    max_diff = 0.0
    cmp_rows = []
    for (k, v), (k2, r) in zip(res_old.items(), bang_2_10.items()):
        d = {m: abs(round(v[m], 3) - float(r[mm])) for m, mm in
             (("P5", "P5"), ("P10", "P10"), ("mAP", "mAP"), ("kNN_acc", "kNN_acc"),
              ("trong/giua", "trong/giua"))}
        max_diff = max(max_diff, *d.values())
        cmp_rows.append({"cau_hinh": k, "bang_2_10": k2, **{m: round(x, 3) for m, x in d.items()}})
    print(f"Tái lập Bảng 2.10: chênh lệch lớn nhất {max_diff:.3f}", flush=True)

    # ---------- (2) đánh giá CSDL của Phần 3 ----------
    db = FeatureDB(HERE / "food_features.db")
    ids = db.image_ids()
    y = np.array([labels[i] for i in ids])
    sub = eval_subset(y)
    mats = {n: db.matrix(n, ids) for n in F.FEATURE_NAMES}
    nd = normalized_distances(mats)
    res, map_nhom, w = ablation(nd, sub, y[sub])
    save_table(OUT / "danh_gia_21_cau_hinh.csv", res)
    if any(abs(map_nhom[g] - MAP_NHOM[g]) > 5e-4 for g in "ABCD"):
        print("Lưu ý: mAP nhóm đã thay đổi, hãy cập nhật MAP_NHOM trong engine.py thành",
              {g: round(v, 5) for g, v in map_nhom.items()}, flush=True)
    info = information_value(mats, sub, y[sub])
    for n in info:
        info[n]["mAP"] = res[n]["mAP"]
        info[n]["trong/giua"] = res[n]["trong/giua"]

    # AP theo món cho cấu hình mặc định và E1
    ys = y[sub]
    ap_mon = {}
    for cfg in ("A–D + E", "E1_resnet50"):
        ap = res[cfg]["_ap"]
        ap_mon[cfg] = {m: float(ap[ys == m].mean()) for m in sorted(set(ys))}

    rep = {
        "giao_thuc": {"so_anh_danh_gia": int(len(sub)), "so_mon": int(len(set(ys))),
                      "so_anh_csdl": len(ids), "muc_ngau_nhien": chance_level(ys)},
        "tai_lap_bang_2_10": {"chenh_lech_lon_nhat": max_diff, "so_sanh": cmp_rows,
                              "map_nhom": map_old, "trong_so": w_old},
        "ket_qua": {k: {m: v[m] for m in ("P5", "P10", "mAP", "kNN_acc", "trong/giua")}
                    for k, v in res.items()},
        "ket_qua_bao_cao_1": {k: {m: v[m] for m in ("P5", "P10", "mAP", "kNN_acc", "trong/giua")}
                              for k, v in res_old.items()},
        "map_nhom": map_nhom, "trong_so_nhom": w, "gia_tri_thong_tin": info,
        "ap_theo_mon": ap_mon, "thoi_gian_s": round(time.time() - t0, 1),
    }
    with open(OUT / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(f"Đánh giá {len(sub)} ảnh / {len(set(ys))} món, mức ngẫu nhiên {chance_level(ys):.4f}")
    for k, v in res.items():
        print(f"  {k:<24} P@5 {v['P5']:.3f}  P@10 {v['P10']:.3f}  mAP {v['mAP']:.3f}  "
              f"kNN {v['kNN_acc']:.3f}  trong/giữa {v['trong/giua']:.3f}")
    print(f"Trọng số nhóm (mAP − {CHANCE}): " + ", ".join(f"{g}={x:.3f}" for g, x in w.items()))
    print(f"Xong trong {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
