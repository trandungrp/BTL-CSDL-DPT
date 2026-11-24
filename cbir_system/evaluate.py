"""
Đánh giá hệ thống tìm kiếm (Yêu cầu 4c).

1. Leave-one-out (LOO): mỗi ảnh làm truy vấn, CSDL = 528 ảnh còn lại; ảnh liên quan =
   cùng nhãn món (ten_mon). Độ đo: P@5, HR@5 (ít nhất 1 ảnh đúng trong top-5), mAP,
   P@5 theo nhóm món (nhom_mon).
2. Ablation từng họ / nhóm / tổ hợp; chọn trọng số bằng tìm kiếm tọa độ với
   kiểm định chéo 2-fold (tối ưu trên nửa này, đo trên nửa kia).
3. Kiểm thử đầu-cuối với "ảnh mới": ảnh truy vấn bị biến đổi (xoay, lật, đổi sáng,
   zoom, nén JPEG, đặt lên nền lớn hơn...) rồi đi qua toàn bộ pipeline chuẩn hóa +
   trích đặc trưng; đo tỉ lệ tìm lại đúng ảnh gốc (top-1) và P@5 khi loại ảnh gốc.
4. Đối chiếu đặc trưng tái triển khai với features.npz của pipeline cũ.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from build_index import fused_moments  # noqa: E402
from engine import SearchEngine, pairwise, transform  # noqa: E402

ROOT = HERE.parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
DB = HERE / "food_features.db"
GROUPS = {g: [n for n in F.FEATURE_NAMES if F.FEATURE_GROUP[n] == g] for g in "ABCDE"}


# ---------------------------------------------------------------------------
def metrics_from_D(D: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                   q_idx: np.ndarray | None = None, k: int = 5) -> dict:
    """D: n×n khoảng cách hợp nhất. LOO – bỏ chính ảnh truy vấn."""
    n = len(D)
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    counts = pd.Series(labels).value_counts()
    valid = np.array([counts[l] > 1 for l in labels])
    q_idx = np.arange(n) if q_idx is None else q_idx
    q_idx = q_idx[valid[q_idx]]
    order = np.argsort(D[q_idx], axis=1, kind="stable")[:, :-1]      # bỏ chính nó (inf)
    rel = labels[order] == labels[q_idx][:, None]
    relg = groups[order[:, :k]] == groups[q_idx][:, None]
    nrel = rel.sum(1)
    cum = np.cumsum(rel, 1)
    prec = cum / np.arange(1, rel.shape[1] + 1)
    ap = (prec * rel).sum(1) / np.maximum(nrel, 1)
    return {"P@1": rel[:, 0].mean(), "P@5": rel[:, :k].mean(), "HR@5": rel[:, :k].any(1).mean(),
            "mAP": ap.mean(), "P@5_nhom": relg.mean(), "so_truy_van": len(q_idx),
            "_ap": ap, "_q": q_idx}


def fuse(Z: dict, w: dict) -> np.ndarray:
    used = [n for n in F.FEATURE_NAMES if w.get(n, 0) > 0]
    return sum(w[n] * Z[n] for n in used) / sum(w[n] for n in used)


def coord_search(Z, labels, groups, q_idx, init, grid=(0, .1, .2, .35, .5, .75, 1, 1.5),
                 passes=2):
    w = dict(init)
    best = metrics_from_D(fuse(Z, w), labels, groups, q_idx)["mAP"]
    for _ in range(passes):
        for n in F.FEATURE_NAMES:
            if n == "E1_resnet50":
                continue
            for g in grid:
                cand = {**w, n: g}
                m = metrics_from_D(fuse(Z, cand), labels, groups, q_idx)["mAP"]
                if m > best + 1e-6:
                    best, w = m, cand
    return w, best


# ---------------------------------------------------------------------------
TRANSFORMS = {
    "goc (pipeline day du)": lambda im: im,
    "lat ngang": lambda im: cv2.flip(im, 1),
    "xoay 90°": lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE),
    "xoay 30°": lambda im: cv2.warpAffine(im, cv2.getRotationMatrix2D((420, 420), 30, 1.0),
                                          (840, 840), borderMode=cv2.BORDER_REFLECT),
    "sang +25%": lambda im: cv2.convertScaleAbs(im, alpha=1.25, beta=0),
    "toi -25%": lambda im: cv2.convertScaleAbs(im, alpha=0.75, beta=0),
    "zoom 85%": lambda im: cv2.resize(im[63:777, 63:777], (840, 840)),
    "JPEG q=30": lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY,
                                                                   30])[1], 1),
    "anh nho 300px": lambda im: cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA),
    "dat tren nen 1200x900": lambda im: _on_canvas(im),
}


def _on_canvas(im):
    bg = np.full((900, 1200, 3), (60, 90, 120), np.uint8)
    noise = np.random.default_rng(1).integers(0, 25, bg.shape, dtype=np.uint8)
    bg = cv2.add(bg, noise)
    small = cv2.resize(im, (700, 700))
    y0, x0 = 100, 330
    disk = F._disk(700, 1.0)
    bg[y0:y0 + 700, x0:x0 + 700][disk] = small[disk]
    return bg


# ---------------------------------------------------------------------------
def main():
    eng = SearchEngine(str(DB), load_cnn=True)
    ids = eng.ids
    labels = np.array([eng.meta[i]["ten_mon"] for i in ids])
    groups = np.array([eng.meta[i]["nhom_mon"] for i in ids])
    report = {}

    # ---------- ma trận khoảng cách chuẩn hóa z ----------
    t0 = time.time()
    Z = {}
    for n in F.FEATURE_NAMES:
        st = eng.stats[n]
        Z[n] = (pairwise(n, eng.T[n]) - st["dist_mean"]) / st["dist_std"]
    print(f"Ma trận khoảng cách: {time.time() - t0:.1f}s")

    # ---------- ablation ----------
    rows = {}
    for n in F.FEATURE_NAMES:
        rows[n] = metrics_from_D(Z[n], labels, groups)
    for g, names in GROUPS.items():
        rows[f"Nhom {g}"] = metrics_from_D(fuse(Z, {n: 1 for n in names}), labels, groups)
    hand = [n for n in F.FEATURE_NAMES if n != "E1_resnet50"]
    rows["A–D (deu)"] = metrics_from_D(fuse(Z, {n: 1 for n in hand}), labels, groups)
    rows["A–E (deu)"] = metrics_from_D(fuse(Z, {n: 1 for n in F.FEATURE_NAMES}), labels, groups)
    w_rec = {"E1_resnet50": 4.0, "A1_hsv_hist": 1.0, "A4_ring_hist": 1.0, "B1_glcm": 0.5}
    rows["E1+A1+A4+B1 (de xuat YC2)"] = metrics_from_D(fuse(Z, w_rec), labels, groups)

    # ---------- chọn trọng số: CV 2-fold ----------
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ids))
    folds = [np.sort(perm[: len(ids) // 2]), np.sort(perm[len(ids) // 2:])]
    init = {n: 0.0 for n in F.FEATURE_NAMES}
    init["E1_resnet50"] = 1.0
    cv = []
    for a, b in ((0, 1), (1, 0)):
        w, m_tr = coord_search(Z, labels, groups, folds[a], init)
        te = metrics_from_D(fuse(Z, w), labels, groups, folds[b])
        te_base = metrics_from_D(Z["E1_resnet50"], labels, groups, folds[b])
        te_rec = metrics_from_D(fuse(Z, w_rec), labels, groups, folds[b])
        cv.append({"fold_train": a, "mAP_train": m_tr, "mAP_test_tuned": te["mAP"],
                   "P@5_test_tuned": te["P@5"], "mAP_test_E1": te_base["mAP"],
                   "P@5_test_E1": te_base["P@5"], "mAP_test_de_xuat": te_rec["mAP"],
                   "P@5_test_de_xuat": te_rec["P@5"],
                   "weights": {k: v for k, v in w.items() if v > 0}})
    report["cv"] = cv
    w_all, _ = coord_search(Z, labels, groups, np.arange(len(ids)), init)
    rows["Toi uu (coord. search, toan bo)"] = metrics_from_D(fuse(Z, w_all), labels, groups)
    report["weights_tuned_all"] = {k: v for k, v in w_all.items() if v > 0}

    # chọn cấu hình mặc định: đề xuất YC2 nếu CV không cho thấy tối ưu tốt hơn rõ rệt
    gain = np.mean([c["mAP_test_tuned"] - c["mAP_test_de_xuat"] for c in cv])
    chosen = w_all if gain > 0.005 else w_rec
    report["chon_cau_hinh"] = "tuned" if chosen is w_all else "de_xuat_YC2"
    report["cv_gain_tuned_vs_de_xuat"] = gain
    Dn = {n: Z[n] for n in F.FEATURE_NAMES}
    for name, w in (("default", chosen), ("tuned", w_all), ("de_xuat_yc2", w_rec),
                    ("chi_resnet", {"E1_resnet50": 1.0}),
                    ("thu_cong_A_D", {n: 1.0 for n in hand})):
        ww = {n: float(w.get(n, 0.0)) for n in F.FEATURE_NAMES}
        ww["_fused_mean"], ww["_fused_std"] = fused_moments(Dn, ww)
        eng.db.put_config(name, ww, "")
    eng.db.commit()
    eng.weights = eng.db.config("default")

    df = pd.DataFrame({k: {m: v for m, v in r.items() if not m.startswith("_")}
                       for k, r in rows.items()}).T
    df.index.name = "cau_hinh"
    df.round(4).to_csv(OUT / "ablation_v2.csv", encoding="utf-8-sig")
    print(df.round(3).to_string())

    # ---------- theo lớp ----------
    best = metrics_from_D(fuse(Z, {n: eng.weights[n] for n in F.FEATURE_NAMES}), labels, groups)
    per = pd.DataFrame({"ten_mon": labels[best["_q"]], "AP": best["_ap"]})
    cls = per.groupby("ten_mon")["AP"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    cls.round(3).to_csv(OUT / "ap_theo_mon.csv", encoding="utf-8-sig")
    report["lop_tot"] = cls.head(8).round(3).reset_index().values.tolist()
    report["lop_kem"] = cls[cls["count"] >= 5].tail(8).round(3).reset_index().values.tolist()

    # P@k curve
    Dd = fuse(Z, {n: eng.weights[n] for n in F.FEATURE_NAMES}).copy()
    curves = {}
    for nm, DD in (("He thong (default)", Dd), ("E1 ResNet-50", Z["E1_resnet50"]),
                   ("A1 HSV", Z["A1_hsv_hist"]), ("A–D (deu)", fuse(Z, {n: 1 for n in hand}))):
        DD = DD.copy()
        np.fill_diagonal(DD, np.inf)
        cnt = pd.Series(labels).value_counts()
        q = np.array([cnt[l] > 1 for l in labels])
        order = np.argsort(DD[q], 1)[:, :20]
        rel = labels[order] == labels[q][:, None]
        curves[nm] = (np.cumsum(rel, 1) / np.arange(1, 21)).mean(0).tolist()
    report["pk_curves"] = curves

    # ---------- đối chiếu với features.npz cũ ----------
    old = np.load(ROOT / "features.npz", allow_pickle=True)
    oid = list(old["ids"])
    idx = [oid.index(i) for i in ids]
    iu = np.triu_indices(len(ids), 1)
    comp = {}
    for n in F.FEATURE_NAMES:
        Xo = old[n][idx].astype(np.float64)
        st = {"vec_mean": Xo.mean(0), "vec_std": Xo.std(0)}
        Do = pairwise(n, transform(n, Xo, st))
        r = np.corrcoef(Do[iu], Z[n][iu])[0, 1]
        mo = metrics_from_D(Do, labels, groups)
        comp[n] = {"tuong_quan_khoang_cach": r, "mAP_cu": mo["mAP"], "mAP_moi": rows[n]["mAP"]}
    pd.DataFrame(comp).T.round(3).to_csv(OUT / "doi_chieu_dac_trung_cu.csv", encoding="utf-8-sig")
    report["doi_chieu"] = comp

    # ---------- kiểm thử đầu-cuối với ảnh biến đổi ----------
    sample = rng.choice(len(ids), 80, replace=False)
    rob = {}
    timings = []
    for tname, fn in TRANSFORMS.items():
        top1_self, p5, hr5 = [], [], []
        for i in sample:
            iid = ids[i]
            img = fn(F.read_image(str(ROOT / eng.meta[iid]["file_path"])))
            ctx, feats, _, tm = eng.extract(img, already_normalized=False)
            timings.append(tm)
            res_in, det = eng.rank(feats, top_k=5)
            top1_self.append(res_in[0]["id"] == iid)
            res_ex, _ = eng.rank(feats, top_k=5, exclude={iid})
            if (labels == labels[i]).sum() > 1:
                hits = [r["ten_mon"] == labels[i] for r in res_ex]
                p5.append(np.mean(hits))
                hr5.append(any(hits))
        rob[tname] = {"top1_tim_lai_anh_goc": float(np.mean(top1_self)),
                      "P@5_loai_anh_goc": float(np.mean(p5)), "HR@5": float(np.mean(hr5))}
        print(tname, rob[tname], flush=True)
    pd.DataFrame(rob).T.round(3).to_csv(OUT / "robustness.csv", encoding="utf-8-sig")
    report["robustness"] = rob
    tdf = pd.DataFrame(timings)
    report["timing_ms"] = tdf.mean().round(1).to_dict()

    # thời gian xếp hạng
    q = eng.raw
    t = time.perf_counter()
    for i in range(50):
        eng.rank({n: q[n][i] for n in F.FEATURE_NAMES})
    report["timing_ms"]["so_khop_xep_hang_ms"] = round((time.perf_counter() - t) / 50 * 1e3, 2)
    report["ablation"] = df.round(4).to_dict(orient="index")
    with open(OUT / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: report[k] for k in ("cv", "weights_tuned_all", "chon_cau_hinh",
                                             "timing_ms")}, ensure_ascii=False, indent=1,
                     default=float))


if __name__ == "__main__":
    main()
