"""Nội dung báo cáo Phần 3–4 (gọi từ make_report.py).

Mọi phương pháp trình bày ở đây đều lấy từ báo cáo lần 1 (Phần 1–2); mỗi bước ghi rõ
mục tương ứng. Số liệu đọc trực tiếp từ CSDL và các tệp kết quả trong output/.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import features as F
from database import FeatureDB
from engine import CONFIGS, DEFAULT_CONFIG

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "output"
FIG = OUT / "figures"
DB_PATH = HERE / "food_features.db"

MEMBERS = [("Trần Mạnh Dũng", "B23DCCN215"), ("Trần Đức Nam", "B23DCCN589"),
           ("Hoàng Minh Tú", "B21DCCN122")]

SHORT = {"A1_hsv_hist": "A1", "A2_color_moments": "A2", "A3_dominant_colors": "A3",
         "A4_ring_hist": "A4", "B1_glcm": "B1", "B2_lbp": "B2", "B3_gabor": "B3",
         "C1_edge_orient": "C1", "C2_shape": "C2", "D1_orb_bovw": "D1", "E1_resnet50": "E1"}
METRIC_VN = {"chi2": "χ²", "euclid": "Euclid (z-score)", "cosine": "cosine"}


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build(R, vn, pct):
    REP = json.load(open(OUT / "eval_report.json", encoding="utf-8"))
    DEMO = json.load(open(OUT / "demo_summary.json", encoding="utf-8"))
    db = FeatureDB(DB_PATH)
    con = sqlite3.connect(DB_PATH)
    q1 = lambda s: con.execute(s).fetchone()  # noqa: E731
    n_img, n_fb, fr_mean, vb_mean, ed_mean = q1(
        "select count(*), sum(mask_fallback), avg(food_ratio), avg(vanh_bat), avg(edge_density) from images")
    n_feat = q1("select count(*) from features")[0]
    n_par = q1("select count(*) from tham_so")[0]
    info_db = db.get_json("thong_tin")
    size_mb = DB_PATH.stat().st_size / 1e6
    res, old = REP["ket_qua"], REP["ket_qua_bao_cao_1"]
    gt = REP["giao_thuc"]
    w = REP["trong_so_nhom"]
    mapn = REP["map_nhom"]
    dims = sum(F.FEATURE_DIM.values())
    d0 = DEMO[0]
    tm = d0["timing"]

    # =========================== BÌA ===========================
    for t in ("HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG", "KHOA CÔNG NGHỆ THÔNG TIN 1"):
        R.p(t, "Eyebrow", align="center")
    R.p("BÁO CÁO BÀI TẬP LỚN MÔN HỆ CƠ SỞ DỮ LIỆU ĐA PHƯƠNG TIỆN", "Title", align="center")
    R.p("Đề tài: Hệ CSDL lưu trữ và tìm kiếm món ăn", "Subtitle", align="center")
    R.p("Báo cáo lần 2 – Phần 3: Trích rút và lưu trữ thuộc tính · Phần 4: Hệ thống tìm kiếm "
        "ảnh món ăn tương đồng", "Cover Note", align="center")
    R.p("Nhóm 25", "Subtitle", align="center")
    R.table(["STT", "Họ và tên", "Mã sinh viên"],
            [[i, a, b] for i, (a, b) in enumerate(MEMBERS, 1)], [1.2, 5.6, 3.2])
    R.p("Hà Nội – 2026", "Caption", align="center")

    # =========================== MỞ ĐẦU ===========================
    R.p("MỞ ĐẦU", "Heading 1")
    R.p("Báo cáo lần 1 đã xây dựng bộ dữ liệu 529 ảnh món ăn (Phần 1) và xác định 5 nhóm thuộc "
        f"tính gồm 11 bộ, tổng {vn(dims, 0)} chiều, dùng để phân biệt các ảnh (Phần 2). Báo cáo "
        "này hoàn thành hai yêu cầu còn lại của đề bài:")
    R.bullet("cài đặt thuật toán trích rút 11 bộ thuộc tính, chạy cho toàn bộ kho ảnh và lưu "
             "vào cơ sở dữ liệu;", "Phần 3 – ")
    R.bullet("xây dựng hệ thống nhận một ảnh món ăn mới và trả về 5 ảnh giống nhất, xếp theo độ "
             "tương đồng giảm dần; trình bày sơ đồ khối, quy trình, kết quả trung gian và đánh giá.",
             "Phần 4 – ")
    R.p("Nguyên tắc thực hiện: không đưa thêm phương pháp mới. Mọi bước xử lý – chuẩn hóa ảnh, "
        "tách vùng món, trích rút thuộc tính, độ đo khoảng cách, cách ghép các bộ thuộc tính, "
        "giao thức và chỉ số đánh giá – đều lấy từ báo cáo lần 1. Với những chi tiết báo cáo lần 1 "
        "không ghi bằng lời (độ đo của từng bộ, cách ghép nhiều bộ, tập ảnh đánh giá), nhóm lấy từ "
        "chính các tệp kết quả của lần 1: cột metric trong food_cbir.db, và cách tính tái tạo đúng "
        "từng con số của Bảng 2.10 (mục 4.2). Bảng 1 đối chiếu từng bước với mục tương ứng.",
        "Callout")
    R.table(["Bước trong Phần 3–4", "Căn cứ trong báo cáo lần 1"], [
        ["Chuẩn hóa ảnh truy vấn: Hough circle, độ tròn, độ lệch tâm, tỉ lệ bán kính, cắt vuông ngoại tiếp, 840 × 840",
         "Mục 1.2 – Tiêu chuẩn chụp và quy trình chuẩn hóa"],
        ["Tách vùng món theo tương phản màu và kết cấu với vành; mặt nạ tròn dự phòng; food_ratio, vanh_bat",
         "Mục 1.4 – Tách vùng món ăn khỏi vành đĩa/bát"],
        ["11 bộ thuộc tính A1–E1, số chiều và tham số", "Mục 2.2–2.3, Bảng 2.1"],
        ["Lưu trữ: bảng images và features trong SQLite", "Mục 1.8 – Lưu trữ cơ sở dữ liệu"],
        ["Độ đo χ² / Euclid (z-score) / cosine cho từng bộ", "Cột metric của bảng features trong food_cbir.db"],
        ["Chuẩn hóa khoảng cách theo trung vị, trung bình theo nhóm, tổ hợp đều / có trọng số / A–D + E",
         "Mục 2.6, Bảng 2.10 (tái lập chính xác, mục 4.2)"],
        ["Đánh giá: P@5, P@10, mAP, kNN acc, tỉ số trong/giữa lớp; mức ngẫu nhiên 0,045", "Mục 2.6, Bảng 2.10"],
        ["Fisher score và Mutual Information của từng bộ", "Mục 2.4, Bảng 2.2"],
    ], [5.6, 4.4], caption="Đối chiếu các bước của Phần 3–4 với báo cáo lần 1.", bold_first_col=True)

    # =========================== PHẦN 3 ===========================
    R.p("PHẦN 3. TRÍCH RÚT VÀ LƯU TRỮ THUỘC TÍNH", "Heading 1")
    R.p("3.1. Môi trường và tổ chức mã nguồn", "Heading 2")
    R.p("Hệ thống viết bằng Python với OpenCV, scikit-image, scikit-learn, NumPy và PyTorch/torchvision "
        "(ResNet-50 tiền huấn luyện ImageNet); cơ sở dữ liệu dùng SQLite như food_cbir.db của lần 1. "
        "Mã nguồn nằm trong thư mục cbir_system/:")
    R.table(["Tệp", "Vai trò"], [
        ["features.py", "Chuẩn hóa bố cục (mục 1.2), tách vùng món (mục 1.4), 11 bộ trích thuộc tính (mục 2.3)"],
        ["database.py", "Lược đồ và hàm đọc/ghi CSDL SQLite (mục 1.8)"],
        ["build_index.py", "Phần 3: trích thuộc tính cho 529 ảnh và ghi CSDL"],
        ["engine.py", "Phần 4: khoảng cách, ghép bộ thuộc tính, xếp hạng (mục 2.6)"],
        ["search.py", "Phần 4: giao diện dòng lệnh – nhận ảnh, in và lưu 5 ảnh giống nhất"],
        ["evaluate.py", "Phần 4: đánh giá 21 cấu hình theo giao thức mục 2.6; tái lập Bảng 2.10"],
        ["make_figures.py, make_report.py", "Sinh hình minh họa và báo cáo này"],
    ], [3.0, 7.0], bold_first_col=True)

    R.p("3.2. Chuẩn hóa bố cục ảnh truy vấn (theo mục 1.2)", "Heading 2")
    R.p("529 ảnh trong kho đã được chuẩn hóa ở Phần 1 nên dùng trực tiếp. Ảnh truy vấn mới có kích "
        "thước và bố cục tùy ý nên phải qua đúng quy trình chuẩn hóa của mục 1.2 để có cùng bố cục "
        "với kho:")
    R.bullet("thu nhỏ cạnh dài về 400 px, chuyển ảnh xám, lọc trung vị làm mờ, dùng biến đổi Hough "
             "circle tìm miệng đĩa/bát; nhận tâm (cx, cy), bán kính r và độ ủng hộ (support) – tỉ lệ "
             "điểm biên nằm trên đường tròn;", "Phát hiện đĩa/bát: ")
    R.bullet("độ tròn (roundness) – khớp elip vào các điểm biên quanh đường tròn ước lượng, lấy tỉ số "
             "trục nhỏ/trục lớn (gần 1 khi chụp thẳng, giảm khi chụp nghiêng); độ lệch tâm (offset) – "
             "khoảng cách tâm đĩa tới tâm ảnh chia nửa cạnh ngắn; tỉ lệ bán kính (radius_ratio) – r "
             "chia nửa cạnh ngắn;", "Kiểm định: ")
    R.bullet("cắt hình vuông ngoại tiếp đường tròn (tâm đĩa về tâm ảnh; nếu khung vượt biên ảnh thì "
             "đệm bằng pixel biên và gắn cảnh báo “đĩa bị cắt khỏi khung” như Bảng 1.4), resize 840 × 840. "
             "Không tìm được đường tròn thì cắt vuông giữa ảnh và gắn trạng thái WARN.",
             "Chuẩn hóa: ")

    R.p("3.3. Tách vùng món ăn khỏi vành đĩa/bát (theo mục 1.4)", "Heading 2")
    R.p("Đề bài yêu cầu mô tả chính món ăn, nên mọi thuộc tính A–D chỉ tính trên vùng món. Như mục "
        "1.4, mặt nạ được dựng từ độ tương phản màu và kết cấu giữa phần giữa đĩa với phần vành:")
    R.bullet("đường tròn đĩa (cx, cy, r): với ảnh trong kho lấy từ metadata của Phần 1; với ảnh mới, "
             "dò lại bằng Hough trên ảnh đã chuẩn hóa;")
    R.bullet("màu vành = trung vị Lab của dải 0,85r–0,97r; kết cấu vành = phân vị 75% độ lệch chuẩn "
             "xám cục bộ (cửa sổ 7 × 7) trên dải đó;")
    R.bullet("điểm ảnh trong 0,97r là món nếu khác màu vành (ΔE > 22, kênh L lấy trọng số 0,5 để bóng "
             "đổ trên mặt đĩa không bị coi là món) hoặc kết cấu cao hơn vành 12 đơn vị; làm sạch bằng "
             "phép mở 7 × 7 và phép đóng 15 × 15;")
    R.bullet("nếu mặt nạ chiếm dưới 5% hoặc trên 85% diện tích đĩa (không tách được), dùng mặt nạ dự "
             "phòng là hình tròn đồng tâm bán kính 0,842r – đúng bán kính ứng với food_ratio = 0,709 "
             "của mọi ảnh dự phòng ở Phần 1 (mask_fallback = True).")
    R.p(f"Đi kèm mặt nạ là ba thuộc tính mô tả của mục 1.4 và 1.8: food_ratio (diện tích món / diện "
        f"tích đĩa), vanh_bat (bề rộng tương đối của vành: trên 24 tia từ mép đĩa vào tâm, mỗi tia 10 "
        f"bước, đếm số bước còn là vành) và edge_density (tỉ lệ điểm cạnh Canny trong vùng món). Trên "
        f"529 ảnh: {n_fb} ảnh dùng mặt nạ dự phòng ({pct(n_fb / n_img)}; Phần 1: 200 ảnh, 37,8%), "
        f"food_ratio trung bình {vn(fr_mean, 3)}, vanh_bat trung bình {vn(vb_mean, 3)}, mật độ cạnh "
        f"trung bình {vn(ed_mean, 3)}. Các giá trị này khác số liệu Phần 1 (0,505; 0,609; 0,134) vì mã "
        "tách vùng của lần 1 không được lưu lại, nên ngưỡng phải chọn lại; cách làm vẫn theo đúng mô tả "
        "của mục 1.4.", "Source Note")

    R.p("3.4. Thuật toán trích rút 11 bộ thuộc tính (theo mục 2.3)", "Heading 2")
    R.p("Mỗi bộ có đúng số chiều và cách tính như Bảng 2.1 và mục 2.3; tên từng chiều theo quy ước cột "
        "của features_handcrafted.csv (ví dụ A3_mau1_a, B1_homogeneity_d3, C2_so_cum). Độ đo khoảng cách "
        "của từng bộ lấy từ cột metric của bảng features trong food_cbir.db.")
    R.table(["Bộ · chiều", "Cách tính (mục 2.3)", "Độ đo"], [
        ["A1 · 256", "Lượng tử hóa HSV thành lưới 16 × 4 × 4, đếm điểm ảnh mỗi ô trong vùng món, chuẩn hóa L1", "χ²"],
        ["A2 · 9", "Trung bình, độ lệch chuẩn, độ xiên (căn bậc ba mô-men bậc 3) của H, S, V (thang 0–1)", "Euclid (z-score)"],
        ["A3 · 20", "K-means 5 cụm trong Lab; mỗi cụm 3 thành phần Lab (thang 0–1, 0,5 = trung tính) và tỉ trọng diện tích, xếp tỉ trọng giảm dần", "Euclid (z-score)"],
        ["A4 · 192", "Chia vùng món thành 3 vành đồng tâm; mỗi vành histogram HSV 4 × 4 × 4", "χ²"],
        ["B1 · 8", "GLCM (32 mức xám, trung bình 4 hướng) ở d = 1 và d = 3; mỗi khoảng cách 4 thống kê Haralick: contrast, correlation, energy, homogeneity; chỉ đếm cặp điểm cùng thuộc vùng món", "Euclid (z-score)"],
        ["B2 · 28", "Histogram LBP uniform ở P = 8, R = 1 (10 bin) và P = 16, R = 2 (18 bin)", "χ²"],
        ["B3 · 48", "Ngân hàng Gabor 4 tần số (bước sóng 4, 8, 16, 32 px) × 6 hướng; mỗi đáp ứng lấy trung bình và độ lệch chuẩn", "Euclid (z-score)"],
        ["C1 · 18", "Gradient Sobel, lượng tử góc thành 18 bin (10°/bin), trọng số là biên độ", "χ²"],
        ["C2 · 12", "Mật độ cạnh, số cụm thành phần (ngưỡng Otsu + thành phần liên thông), tỉ lệ phủ đĩa (food_ratio), độ đặc, bề rộng vành bát (vanh_bat), 7 mô-men Hu (−sign·log10|h|)", "Euclid (z-score)"],
        ["D1 · 200", "Điểm đặc trưng ORB (≤ 500/ảnh) trong vùng món; phân cụm toàn bộ mô tả của kho thành 200 từ thị giác (k-means); histogram tần suất từ có trọng số TF-IDF", "χ²"],
        ["E1 · 2048", "ResNet-50 tiền huấn luyện ImageNet, vector tầng global average pooling, chuẩn hóa L2", "cosine"],
    ], [1.5, 6.6, 1.9], caption="Cách tính và độ đo khoảng cách của 11 bộ thuộc tính.",
        bold_first_col=True, font_size=8.5)

    R.p("3.5. Lưu trữ thuộc tính trong cơ sở dữ liệu (theo mục 1.8)", "Heading 2")
    R.p(f"CSDL SQLite cbir_system/food_features.db ({vn(size_mb, 1)} MB) giữ đúng hai bảng chính của "
        "mục 1.8 và thêm một bảng phụ để lưu các tham số mà ảnh truy vấn phải dùng lại (Hình 1).")
    R.figure(FIG / "so_do_csdl.png", "Lược đồ CSDL food_features.db.", 15.5)
    R.table(["Bảng", "Số bản ghi", "Nội dung"], [
        ["images", n_img, "Mỗi dòng một ảnh: id, đường dẫn tệp gốc và tệp chuẩn hóa, nhãn (ten_mon, nhom_mon, do_dung, co_nuoc, clip_conf), chỉ số kiểm định bố cục (cx, cy, r, roundness, offset, radius_ratio, status, reasons) và thuộc tính mô tả cấp cao (brightness, saturation, mau_chu_dao, mau_phu, food_ratio, edge_density, glcm_homogeneity, vanh_bat) – như mục 1.8"],
        ["features", vn(n_feat, 0), f"Vector của từng ảnh theo từng bộ: id, feature, metric, dim, vector (BLOB float32); {n_img} ảnh × 11 bộ. Cho phép nạp riêng một loại thuộc tính mà không cần nạp toàn bộ"],
        ["tham_so", n_par, "Từ điển ORB 200 × 256 bit và IDF (D1); trung bình, độ lệch chuẩn z-score của 5 bộ dùng Euclid; trung vị khoảng cách cặp của 11 bộ; mAP từng nhóm (để tính trọng số); thông tin lập chỉ mục"],
    ], [1.6, 1.4, 7.0], caption="Các bảng của CSDL.", bold_first_col=True, font_size=8.5)
    R.p("Nhãn, chỉ số kiểm định và thuộc tính mô tả lấy từ metadata.csv của Phần 1; riêng food_ratio, "
        "vanh_bat, edge_density, mask_fallback được ghi bằng giá trị tính lại cùng mặt nạ của mục 3.3, "
        "để khớp với vector C2.", "Source Note")
    R.p("Ví dụ truy vấn SQL:", "Normal")
    R.code("""-- số ảnh của các món nhiều ảnh nhất
SELECT ten_mon, COUNT(*) AS so_anh FROM images GROUP BY ten_mon ORDER BY so_anh DESC LIMIT 3;
-- nạp riêng bộ GLCM của các ảnh món cháo
SELECT f.id, f.dim, f.vector FROM features f JOIN images i ON i.id = f.id
WHERE f.feature = 'B1_glcm' AND i.ten_mon = 'chao';""")
    top3 = con.execute("SELECT ten_mon, COUNT(*) FROM images GROUP BY ten_mon ORDER BY 2 DESC LIMIT 3").fetchall()
    n_chao = q1("SELECT COUNT(*) FROM features f JOIN images i ON i.id=f.id "
                "WHERE f.feature='B1_glcm' AND i.ten_mon='chao'")[0]
    R.p("Kết quả: " + "; ".join(f"{a} – {b} ảnh" for a, b in top3)
        + f". Truy vấn thứ hai trả về {n_chao} vector 8 chiều.", "Source Note")

    R.p("3.6. Kết quả trích rút", "Heading 2")
    ts = info_db["thoi_gian_s"]
    R.p(f"Trích rút cho {n_img} ảnh trên CPU mất khoảng {vn(sum(ts.values()) / 60, 1)} phút: "
        f"{vn(ts['A1_C2_ORB'], 0)} giây cho 9 bộ A1–C2 và mô tả ORB (chạy song song), {vn(ts['tu_dien_D1'], 0)} "
        f"giây học từ điển và lập D1, {vn(ts['E1'], 0)} giây cho ResNet-50. Để kiểm tra bộ thuộc tính "
        "trích rút lại vẫn mang đúng đặc điểm đã phân tích ở mục 2.4, Bảng 4 tính lại bốn chỉ số của "
        "Bảng 2.2 trên CSDL mới, cùng giao thức.")
    old22 = {r[""]: r for r in read_csv(ROOT / "feature_information_summary.csv")}
    iv = REP["gia_tri_thong_tin"]
    R.table(["Bộ", "Chiều", "Fisher TB (lần 1 → mới)", "MI TB (lần 1 → mới)", "mAP (lần 1 → mới)",
             "Trong/giữa (lần 1 → mới)"],
            [[SHORT[n], iv[n]["so_chieu"],
              f"{vn(float(old22[SHORT[n]]['fisher_TB']))} → {vn(iv[n]['fisher_TB'])}",
              f"{vn(float(old22[SHORT[n]]['MI_TB']))} → {vn(iv[n]['MI_TB'])}",
              f"{vn(float(old22[SHORT[n]]['mAP']))} → {vn(iv[n]['mAP'])}",
              f"{vn(float(old22[SHORT[n]]['trong/giua']))} → {vn(iv[n]['trong/giua'])}"]
             for n in F.FEATURE_NAMES[:-1]],
            [0.9, 0.9, 2.1, 2.0, 2.0, 2.1],
            caption="Giá trị thông tin của 10 bộ thủ công: Bảng 2.2 (lần 1) so với CSDL Phần 3.",
            bold_first_col=True, font_size=8.5)
    best_f = max(iv, key=lambda n: iv[n]["fisher_TB"])
    R.p(f"Các bộ giữ đặc điểm đã nêu ở mục 2.4: {SHORT[best_f]} có Fisher trung bình cao nhất "
        f"({vn(iv[best_f]['fisher_TB'])}) dù chỉ {iv[best_f]['so_chieu']} chiều; A1 và A4 có mAP cao nhất trong "
        f"nhóm thủ công ({vn(iv['A1_hsv_hist']['mAP'])} và {vn(iv['A4_ring_hist']['mAP'])}); C1 vẫn yếu nhất "
        f"(mAP {vn(iv['C1_edge_orient']['mAP'])}). Các chênh lệch nhỏ đến từ mặt nạ vùng món tính lại (mục "
        "3.3) và hai chỗ cài đặt theo đúng lời văn của mục 2.3 (A4 dùng lưới 4 × 4 × 4, D1 có trọng số "
        "TF-IDF).")

    # =========================== PHẦN 4 ===========================
    R.p("PHẦN 4. HỆ THỐNG TÌM KIẾM ẢNH MÓN ĂN TƯƠNG ĐỒNG", "Heading 1")
    R.p("4.1. Sơ đồ khối và quy trình", "Heading 2")
    R.p("Hệ thống gồm hai pha dùng chung bộ trích thuộc tính và CSDL (Hình 2). Pha 1 (K1–K5) là Phần 3, "
        "chạy một lần; pha 2 (T1–T6) chạy cho mỗi ảnh truy vấn.")
    R.figure(FIG / "so_do_khoi.png", "Sơ đồ khối hệ thống tìm kiếm ảnh món ăn.", 17.0)
    R.table(["Khối", "Chức năng", "Vào → ra"], [
        ["K1 Kho ảnh", "529 ảnh chuẩn hóa và nhãn của Phần 1", "normalized/, labels.csv, metadata.csv"],
        ["K2 Tách vùng món", "Mặt nạ theo tương phản màu + kết cấu với vành (mục 3.3)", "ảnh 840², (cx, cy, r) → mask, food_ratio, vanh_bat"],
        ["K3 Trích A1–C2", "9 bộ thủ công trên vùng món + mô tả ORB", "ảnh, mask → 9 vector, mô tả ORB"],
        ["K4 D1, E1", "Từ điển 200 từ + IDF → D1; ResNet-50 → E1", "mô tả ORB cả kho, ảnh → D1, E1"],
        ["K5 Tham số", "z-score của bộ Euclid; trung vị khoảng cách cặp từng bộ", "ma trận 529 × dim → tham_so"],
        ["CSDL", "Lưu images, features, tham_so (mục 3.5)", "—"],
        ["T1 Ảnh mới", "Ảnh món ăn bất kỳ", "tệp ảnh"],
        ["T2 Chuẩn hóa", "Hough, kiểm định, cắt vuông ngoại tiếp, 840² (mục 3.2)", "ảnh h × w → ảnh 840², chỉ số bố cục"],
        ["T3 Trích thuộc tính", "Như K2–K4, dùng từ điển và IDF trong CSDL", f"ảnh 840² → 11 vector, {vn(dims, 0)} giá trị"],
        ["T4 Khoảng cách", "Từng bộ tới 529 ảnh: χ², Euclid (z-score), cosine", "11 × 529 khoảng cách"],
        ["T5 Ghép", "Chia trung vị; trung bình theo nhóm; ghép nhóm theo cấu hình", "529 khoảng cách D"],
        ["T6 Xếp hạng", "Sắp D tăng dần (độ tương đồng giảm dần), lấy 5 ảnh đầu", "5 ảnh, tên món, D"],
    ], [2.0, 4.4, 3.6], caption="Chức năng và dữ liệu vào/ra của từng khối.", bold_first_col=True,
        font_size=8.5)
    R.p("Quy trình sử dụng:", "Normal").runs[0].bold = True
    for i, (a, b) in enumerate([
        ("Lập CSDL (một lần): ", "python build_index.py – Phần 3."),
        ("Đánh giá: ", "python evaluate.py – đo 21 cấu hình theo giao thức mục 2.6, ghi mAP từng nhóm vào CSDL để tính trọng số."),
        ("Tìm kiếm: ", "python search.py anh_mon_an.jpg – in 5 ảnh giống nhất, lưu hình <tên>_top5.png và tệp <tên>_top5.json chứa mọi giá trị trung gian. Tùy chọn --config chọn một trong 21 cấu hình của Bảng 2.10."),
    ], 1):
        R.bullet(b, f"Bước {i}. {a}")

    R.p("4.2. Phương pháp so khớp – tái lập từ Bảng 2.10", "Heading 2")
    R.p("Mục 2.6 báo cáo lần 1 xếp hạng ảnh “theo khoảng cách trong không gian thuộc tính” cho 21 cấu "
        "hình. Để hệ thống dùng đúng cách đó, nhóm cài đặt lại cách tính và chạy trên chính các vector "
        "của lần 1 (features.npz); cách tính dưới đây tái tạo toàn bộ 105 con số của Bảng 2.10:")
    R.bullet("χ² = ½ Σ (x − y)² / (x + y) cho histogram (A1, A4, B2, C1, D1); Euclid trên giá trị "
             "z-score (chuẩn hóa từng chiều theo trung bình và độ lệch chuẩn của kho) cho A2, A3, B1, B3, "
             "C2; 1 − cos cho E1 – đúng cột metric của food_cbir.db.", "Khoảng cách từng bộ: ")
    R.bullet("khoảng cách của mỗi bộ chia cho trung vị khoảng cách mọi cặp ảnh trong kho, để các bộ "
             "cùng thang đo.", "Chuẩn hóa: ")
    R.bullet("khoảng cách nhóm = trung bình khoảng cách các bộ trong nhóm (A_mau, B_ket_cau, …).", "Nhóm: ")
    R.bullet("“đều” – trung bình các nhóm; “có trọng số” – trọng số nhóm w = mAP của nhóm − 0,045 "
             "(mức ngẫu nhiên); “A–D + E” – trung bình của khoảng cách A–D có trọng số và khoảng cách E.",
             "Tổ hợp: ")
    rows = [[k, vn(old[k]["P5"]), vn(old[k]["P10"]), vn(old[k]["mAP"]), vn(old[k]["kNN_acc"]),
             vn(old[k]["trong/giua"])] for k in CONFIGS]
    R.table(["Cấu hình", "P@5", "P@10", "mAP", "kNN acc", "Trong/giữa"], rows,
            [3.8, 1.2, 1.2, 1.2, 1.3, 1.3],
            caption="Chạy lại cách so khớp trên features.npz của lần 1 (so với Bảng 2.10).",
            bold_first_col=True, font_size=8.5)
    R.p(f"Mọi giá trị trùng với Bảng 2.10 (chênh lệch lớn nhất {vn(REP['tai_lap_bang_2_10']['chenh_lech_lon_nhat'])}, "
        "do làm tròn). Lưu ý về tập đánh giá: mục 2.6 viết “xếp hạng 528 ảnh còn lại”, nhưng các con số "
        "của Bảng 2.10 – kể cả mức ngẫu nhiên 0,045 – chỉ tái tạo được khi đánh giá trên 402 ảnh của 32 "
        "món có từ 5 ảnh trở lên, mỗi truy vấn xếp hạng 401 ảnh còn lại của tập đó. Phần 4 dùng đúng "
        "giao thức này.", "Callout")
    R.p(f"Cấu hình mặc định của hệ thống là “{DEFAULT_CONFIG}”: đây là cấu hình duy nhất trong Bảng 2.10 "
        "dùng đủ 11 bộ thuộc tính của Phần 2. Trọng số nhóm tính theo đúng quy tắc trên từ mAP đo trên "
        f"CSDL mới: A = {vn(w['A'])}, B = {vn(w['B'])}, C = {vn(w['C'])}, D = {vn(w['D'])}. Theo Bảng 2.10, "
        "riêng E1 có mAP cao hơn A–D + E; người dùng có thể chọn --config E1_resnet50 (mục 4.4 so sánh hai "
        "cấu hình).")

    # ---- 4.3 trung gian ----
    R.p("4.3. Kết quả trung gian của một truy vấn", "Heading 2")
    lay = d0["layout"]
    R.p("Ảnh truy vấn vi_du_food_452_moi.jpg (thư mục anh_truy_van/) là ảnh nằm ngoài kho: tạo từ ảnh "
        "food_452 (món pad_thai) bằng cách thu nhỏ và đặt lên nền 1200 × 900, giống một ảnh chụp chưa căn "
        "chỉnh; ảnh gốc food_452 bị loại khỏi tập kết quả nên hệ thống phải tìm các ảnh pad_thai khác. "
        f"Khối T2 tìm được đĩa bằng Hough (tâm ({vn(lay['cx'], 0)}, {vn(lay['cy'], 0)}), r = {vn(lay['r'], 0)} px, "
        f"độ tròn {vn(lay['roundness'])}, độ lệch tâm {vn(lay['offset'])}, tỉ lệ bán kính "
        f"{vn(lay['radius_ratio'])}, trạng thái {lay['status']}); khối T3 cho food_ratio "
        f"{vn(d0['mask']['food_ratio'], 2)} và vanh_bat {vn(d0['mask']['vanh_bat'], 2)}. Hình 3 thể hiện giá trị các "
        "vector thuộc tính.")
    R.figure(FIG / "trung_gian_vi_du_food_452_moi.png",
             "Kết quả trung gian T1–T3: chuẩn hóa, vùng món và giá trị 11 bộ thuộc tính của ảnh truy vấn.",
             17.0)
    top1 = d0["top5"][0]
    med = {n: float(db.get_array(f"trung_vi:{n}")[0]) for n in F.FEATURE_NAMES}
    rows = []
    for n in F.FEATURE_NAMES:
        c = top1["chi_tiet"][n]
        rows.append([SHORT[n], METRIC_VN[F.FEATURE_METRIC[n]], vn(c["d"], 4), vn(med[n], 4),
                     vn(c["d_chuan_hoa"], 3), F.FEATURE_GROUP[n]])
    R.table(["Bộ", "Độ đo", "Khoảng cách d", "Trung vị CSDL", "d / trung vị", "Nhóm"], rows,
            [1.0, 2.2, 1.8, 1.8, 1.7, 1.0],
            caption=f"Khoảng cách từng bộ giữa ảnh truy vấn và ảnh hạng 1 ({top1['id']}, {top1['ten_mon']}).",
            bold_first_col=True, font_size=8.5)
    gd = top1["khoang_cach_nhom"]
    dw = sum(w[g] * gd[g] for g in "ABCD") / sum(w[g] for g in "ABCD")
    R.p("Khoảng cách nhóm (trung bình các bộ trong nhóm): "
        + ", ".join(f"{g} = {vn(gd[g])}" for g in "ABCDE")
        + f". A–D có trọng số = ({' + '.join(f'{vn(w[g])}·{vn(gd[g])}' for g in 'ABCD')}) / "
        f"{vn(sum(w.values()))} = {vn(dw)}. Khoảng cách cuối D = ({vn(dw)} + {vn(gd['E'])}) / 2 = "
        f"{vn(top1['khoang_cach'])}. Mọi nhóm đều dưới 1, tức cặp ảnh này gần nhau hơn một cặp ảnh ở mức "
        "trung vị của kho theo cả năm nhóm thuộc tính.")
    R.figure(FIG / "truy_van_vi_du_food_452_moi.png",
             "Kết quả cuối: 5 ảnh giống nhất theo D tăng dần; cột dưới là khoảng cách từng nhóm (đã chia trung vị).",
             17.0)
    R.table(["Hạng", "Ảnh", "Món", "Nhóm món", "D", "Đúng món?"],
            [[r["hang"], r["id"], r["ten_mon"], r["nhom_mon"], vn(r["khoang_cach"]),
              "✓" if r["ten_mon"] == d0["nhan_that"] else "✗"] for r in d0["top5"]],
            [0.9, 1.5, 2.6, 2.0, 1.2, 1.4],
            caption=f"5 ảnh giống nhất cho vi_du_food_452_moi (nhãn thật: {d0['nhan_that']}).")
    R.p(f"Thời gian xử lý một truy vấn trên CPU: chuẩn hóa và tách vùng món {vn(tm['chuan_hoa_va_mat_na_ms'], 0)} ms, "
        f"thuộc tính A–D {vn(tm['thuoc_tinh_A_D_ms'], 0)} ms, ResNet-50 {vn(tm['resnet50_ms'], 0)} ms, so khớp và "
        f"xếp hạng {vn(tm['so_khop_xep_hang_ms'], 0)} ms; tổng {vn(tm['tong_ms'] / 1000, 1)} giây.", "Source Note")

    R.p("Ba truy vấn của Hình 2.4–2.6", "Heading 3")
    R.p("Ba ảnh food_7, food_143, food_405 đã dùng minh họa ở mục 2.6.1 được đưa lại vào hệ thống như "
        "ảnh mới (đi qua toàn bộ T1–T6, chính ảnh đó bị loại khỏi kết quả).")
    for d in DEMO[1:]:
        R.figure(FIG / f"truy_van_{d['query']}.png",
                 f"Truy vấn {d['query']} (nhãn thật: {d['nhan_that']}).", 17.0)
        hit = sum(r["ten_mon"] == d["nhan_that"] for r in d["top5"])
        hit_e = sum(r["ten_mon"] == d["nhan_that"] for r in d["top5_E1"])
        R.p(f"{d['query']}: {hit}/5 kết quả đúng món {d['nhan_that']} với cấu hình A–D + E, "
            f"{hit_e}/5 với E1 đơn. Kết quả A–D + E: "
            + "; ".join(f"{r['id']} ({r['ten_mon']}, D = {vn(r['khoang_cach'])})" for r in d["top5"]) + ".",
            "Source Note")

    # ---- 4.4 đánh giá ----
    R.p("4.4. Đánh giá kết quả", "Heading 2")
    R.p(f"Giao thức như mục 2.6 (đã xác định ở mục 4.2): {gt['so_anh_danh_gia']} ảnh của {gt['so_mon']} món "
        "có từ 5 ảnh trở lên lần lượt làm truy vấn, xếp hạng các ảnh còn lại của tập; kết quả đúng nếu cùng "
        f"món. Mức ngẫu nhiên của P@K là {vn(gt['muc_ngau_nhien'], 4)}. Chỉ số: P@5, P@10, mAP, kNN acc (bỏ phiếu "
        "đa số của 5 ảnh gần nhất) và tỉ số khoảng cách trung bình trong lớp / giữa lớp.")
    rows = [[k, vn(res[k]["P5"]), vn(res[k]["P10"]), f"{vn(res[k]['mAP'])} ({vn(old[k]['mAP'])})",
             vn(res[k]["kNN_acc"]), vn(res[k]["trong/giua"])] for k in CONFIGS]
    R.table(["Cấu hình", "P@5", "P@10", "mAP (lần 1)", "kNN acc", "Trong/giữa"], rows,
            [3.6, 1.1, 1.1, 1.9, 1.2, 1.3],
            caption="Kết quả tìm kiếm của 21 cấu hình trên CSDL Phần 3 (trong ngoặc: mAP ở Bảng 2.10).",
            bold_first_col=True, font_size=8.5)
    R.figure(FIG / "danh_gia_map.png", "So sánh mAP của 21 cấu hình: Bảng 2.10 và CSDL Phần 3.", 16.5)
    e1, de = res["E1_resnet50"], res[DEFAULT_CONFIG]
    order = sorted("ABCD", key=lambda g: -mapn[g])
    R.p("Nhận xét:", "Normal").runs[0].bold = True
    R.bullet(f"mọi cấu hình đều vượt mức ngẫu nhiên; thấp nhất C1 (mAP {vn(res['C1_edge_orient']['mAP'])}), cao "
             f"nhất E1 (mAP {vn(e1['mAP'])}, P@5 {vn(e1['P5'])}, kNN {vn(e1['kNN_acc'])}) – như Bảng 2.10 (E1: 0,153).",
             "Khớp báo cáo lần 1: ")
    R.bullet("E (" + vn(mapn["E"]) + ") ≫ " + " > ".join(f"{g} ({vn(mapn[g])})" for g in order)
             + ". Bảng 2.10: E (0,153) ≫ A (0,090) > B (0,076) > D (0,069) > C (0,065).", "Thứ tự các nhóm: ")
    R.bullet(f"A–D + E đạt mAP {vn(de['mAP'])}, thấp hơn E1 đơn {pct(1 - de['mAP'] / e1['mAP'])} (lần 1: thấp hơn "
             "16,3%) – các bộ thủ công yếu hơn kéo tín hiệu của E1 xuống, đúng nhận xét của mục 2.6.",
             "Ghép bộ không luôn tốt hơn: ")
    R.bullet(f"A+B+C+D có trọng số đạt mAP {vn(res['A+B+C+D (có trọng số)']['mAP'])}, cao hơn trọng số đều "
             f"({vn(res['A+B+C+D (đều)']['mAP'])}) – như Bảng 2.10 (0,086 so với 0,081).", "Gán trọng số có tác dụng: ")
    ap = REP["ap_theo_mon"][DEFAULT_CONFIG]
    srt = sorted(ap.items(), key=lambda kv: -kv[1])
    R.p("AP theo món (cấu hình A–D + E): tốt nhất "
        + ", ".join(f"{m} ({vn(v)})" for m, v in srt[:4]) + "; kém nhất "
        + ", ".join(f"{m} ({vn(v)})" for m, v in srt[-4:])
        + ". Các món có màu và cách bày đặc trưng được tìm tốt; các món có tông vàng–cam–nâu giống nhau "
        "(mục 1.5.2) dễ bị nhầm với nhau.", "Source Note")

    # =========================== KẾT LUẬN ===========================
    R.p("KẾT LUẬN", "Heading 1")
    R.p("Các kết quả đã đạt được", "Heading 2")
    R.bullet(f"Đã cài đặt 11 bộ thuộc tính của Phần 2 ({vn(dims, 0)} chiều), trích rút cho {n_img} ảnh và lưu "
             f"trong CSDL SQLite gồm bảng images, features (mục 1.8) và bảng tham số ({vn(n_feat, 0)} vector, "
             f"{vn(size_mb, 1)} MB).")
    R.bullet("Đã xây dựng hệ thống nhận ảnh món ăn bất kỳ, chuẩn hóa như mục 1.2, tách vùng món như mục 1.4, "
             "so khớp đúng cách đã tạo ra Bảng 2.10 và trả về 5 ảnh giống nhất trong khoảng "
             f"{vn(tm['tong_ms'] / 1000, 1)} giây.")
    R.bullet("Đã chứng minh hệ thống dùng đúng phương pháp của lần 1: chạy trên vector của lần 1 tái tạo "
             f"Bảng 2.10 với chênh lệch tối đa {vn(REP['tai_lap_bang_2_10']['chenh_lech_lon_nhat'])}; trên CSDL mới, "
             f"E1 đạt mAP {vn(e1['mAP'])} và A–D + E đạt {vn(de['mAP'])} (lần 1: 0,153 và 0,128).")
    R.p("Hạn chế", "Heading 2")
    R.bullet("Nhãn món vẫn là nhãn CLIP chưa duyệt toàn bộ (Bảng 1.1); 57 món có dưới 5 ảnh nên không tham gia "
             "đánh giá.")
    R.bullet("Mã tách vùng món của lần 1 không được lưu, nên mặt nạ được cài đặt lại theo mô tả của mục 1.4; "
             f"tỉ lệ dùng mặt nạ dự phòng là {pct(n_fb / n_img)} thay vì 37,8%.")
    R.bullet("Hai chỗ lời văn mục 2.3 khác tệp dữ liệu của lần 1: A4 được mô tả là lưới 4 × 4 × 4 còn tên cột "
             "trong features_handcrafted.csv ứng với 8 × 4 × 2; D1 được mô tả có trọng số TF-IDF còn "
             "features.npz chỉ lưu tần suất. Phần 3 cài đặt theo lời văn của báo cáo.")
    R.bullet("Mới thử với một ảnh mô phỏng ngoài kho và các ảnh trong kho; cần thêm ảnh chụp thực tế.")
