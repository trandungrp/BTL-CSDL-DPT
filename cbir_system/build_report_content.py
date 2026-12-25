"""Nội dung báo cáo Phần 3–4 (gọi từ make_report.py).

Số liệu đọc trực tiếp từ CSDL và các tệp kết quả trong output/.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import features as F
from database import FeatureDB
from engine import CONFIGS, DEFAULT_CONFIG, corpus_stats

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
TEN_MON_VN = {"bun_bo_hue": "bún bò Huế", "paella": "cơm paella", "banh_xeo": "bánh xèo",
              "pad_thai": "pad thai"}


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build(R, vn, pct):
    REP = json.load(open(OUT / "eval_report.json", encoding="utf-8"))
    DEMO = json.load(open(OUT / "demo_summary.json", encoding="utf-8"))
    db = FeatureDB(DB_PATH)
    con = sqlite3.connect(DB_PATH)
    q1 = lambda s, a=(): con.execute(s, a).fetchone()  # noqa: E731
    n_img, n_fb, fr_mean, vb_mean, ed_mean = q1(
        "select count(*), sum(mask_fallback), avg(food_ratio), avg(vanh_bat), avg(edge_density) from images")
    n_feat = q1("select count(*) from features")[0]
    so_anh_mon = lambda m: q1("select count(*) from images where ten_mon=?", (m,))[0]  # noqa: E731
    info_db = json.load(open(OUT / "build_info.json", encoding="utf-8"))
    size_mb = DB_PATH.stat().st_size / 1e6
    res, old = REP["ket_qua"], REP["ket_qua_bao_cao_1"]
    gt = REP["giao_thuc"]
    w = REP["trong_so_nhom"]
    mapn = REP["map_nhom"]
    dims = sum(F.FEATURE_DIM.values())
    d0 = DEMO[0]
    tm = d0["timing"]
    e1, de = res["E1_resnet50"], res[DEFAULT_CONFIG]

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
    R.p("Ở báo cáo lần 1, nhóm đã xây dựng bộ dữ liệu 529 ảnh món ăn (Phần 1) và đề xuất 5 nhóm "
        f"thuộc tính gồm 11 bộ, tổng cộng {vn(dims, 0)} chiều, dùng để phân biệt các ảnh món ăn "
        "(Phần 2). Báo cáo lần 2 trình bày hai phần tiếp theo của đề tài:")
    R.bullet("cài đặt thuật toán trích rút 11 bộ thuộc tính, áp dụng cho toàn bộ kho ảnh và lưu "
             "kết quả vào cơ sở dữ liệu;", "Phần 3 – ")
    R.bullet("xây dựng hệ thống nhận một ảnh món ăn mới và trả về 5 ảnh giống nhất, xếp theo độ "
             "tương đồng giảm dần; trình bày sơ đồ khối, quy trình, kết quả trung gian và đánh giá "
             "kết quả.", "Phần 4 – ")
    R.p("Hệ thống sử dụng đúng bộ dữ liệu, các bộ thuộc tính, cách so khớp và cách đánh giá đã "
        "trình bày ở Phần 1–2. Bảng 1 tóm tắt căn cứ của từng bước.")
    R.table(["Bước thực hiện ở Phần 3–4", "Căn cứ ở báo cáo lần 1"], [
        ["Chuẩn hóa ảnh truy vấn: phát hiện đĩa/bát bằng Hough circle, kiểm định độ tròn, độ lệch tâm, tỉ lệ bán kính, cắt vuông ngoại tiếp, đưa về 840 × 840",
         "Mục 1.2 – Tiêu chuẩn chụp và quy trình chuẩn hóa ảnh"],
        ["Tách vùng món ăn theo tương phản màu và kết cấu với vành; mặt nạ tròn dự phòng; food_ratio, vanh_bat",
         "Mục 1.4 – Tách vùng món ăn khỏi vành đĩa/bát"],
        ["Trích rút 11 bộ thuộc tính A1–E1", "Mục 2.2–2.3, Bảng 2.1"],
        ["Lưu trữ vào CSDL SQLite: bảng images và bảng features", "Mục 1.8 – Lưu trữ cơ sở dữ liệu"],
        ["Khoảng cách từng bộ, ghép các bộ thành nhóm và tổ hợp nhóm", "Mục 2.6, Bảng 2.10"],
        ["Đánh giá: P@5, P@10, mAP, kNN acc, tỉ số khoảng cách trong/giữa lớp", "Mục 2.6, Bảng 2.10"],
        ["Giá trị thông tin: Fisher score, Mutual Information", "Mục 2.4, Bảng 2.2"],
    ], [5.6, 4.4], caption="Các bước thực hiện ở Phần 3–4 và căn cứ ở báo cáo lần 1.",
        bold_first_col=True)

    # =========================== PHẦN 3 ===========================
    R.p("PHẦN 3. TRÍCH RÚT VÀ LƯU TRỮ THUỘC TÍNH", "Heading 1")
    R.p("3.1. Môi trường cài đặt và tổ chức mã nguồn", "Heading 2")
    R.p("Hệ thống được viết bằng ngôn ngữ Python, sử dụng các thư viện OpenCV, scikit-image, "
        "scikit-learn, NumPy và PyTorch/torchvision (mạng ResNet-50 tiền huấn luyện trên ImageNet). "
        "Cơ sở dữ liệu dùng SQLite. Mã nguồn đặt trong thư mục cbir_system/, gồm các module:")
    R.table(["Tệp", "Chức năng"], [
        ["features.py", "Chuẩn hóa bố cục ảnh, tách vùng món ăn, 11 hàm trích rút thuộc tính"],
        ["database.py", "Tạo lược đồ, đọc và ghi cơ sở dữ liệu SQLite"],
        ["build_index.py", "Trích rút thuộc tính cho 529 ảnh trong kho và ghi vào CSDL (Phần 3)"],
        ["engine.py", "Tính khoảng cách, ghép các bộ thuộc tính, xếp hạng kết quả (Phần 4)"],
        ["search.py", "Chương trình tìm kiếm: nhận ảnh, in ra và lưu 5 ảnh giống nhất"],
        ["evaluate.py", "Đánh giá kết quả tìm kiếm trên 21 cấu hình thuộc tính"],
        ["make_figures.py, make_report.py", "Sinh hình minh họa và báo cáo"],
    ], [3.0, 7.0], bold_first_col=True)

    R.p("3.2. Chuẩn hóa bố cục ảnh truy vấn", "Heading 2")
    R.p("529 ảnh trong kho đã được chuẩn hóa ở Phần 1 nên được dùng trực tiếp. Ảnh truy vấn mới có "
        "kích thước và bố cục tùy ý, vì vậy được chuẩn hóa theo đúng quy trình ở mục 1.2 để có cùng "
        "bố cục với ảnh trong kho:")
    R.bullet("thu nhỏ ảnh sao cho cạnh dài còn 400 px, chuyển sang ảnh xám, lọc trung vị để làm mờ, "
             "rồi dùng biến đổi Hough circle tìm miệng đĩa/bát; kết quả gồm tâm (cx, cy), bán kính r "
             "và độ ủng hộ (support) – tỉ lệ điểm biên nằm trên đường tròn;", "Phát hiện đĩa/bát: ")
    R.bullet("độ tròn (roundness) là tỉ số trục nhỏ/trục lớn của elip khớp với các điểm biên quanh "
             "đường tròn, càng gần 1 thì ảnh càng được chụp thẳng từ trên xuống; độ lệch tâm (offset) "
             "là khoảng cách từ tâm đĩa tới tâm ảnh chia cho nửa cạnh ngắn; tỉ lệ bán kính "
             "(radius_ratio) là r chia cho nửa cạnh ngắn;", "Kiểm định bố cục: ")
    R.bullet("cắt ảnh theo hình vuông ngoại tiếp đường tròn đã phát hiện (tâm đĩa trở thành tâm ảnh) "
             "rồi resize về 840 × 840. Nếu khung cắt vượt ra ngoài ảnh, phần thiếu được đệm bằng điểm "
             "ảnh biên và ảnh được gắn cảnh báo “đĩa bị cắt khỏi khung” như Bảng 1.4; nếu không tìm "
             "thấy đường tròn, ảnh được cắt vuông ở giữa và gắn trạng thái WARN.", "Chuẩn hóa: ")

    R.p("3.3. Tách vùng món ăn khỏi vành đĩa/bát", "Heading 2")
    R.p("Đề bài yêu cầu mô tả chính món ăn chứ không phải đồ đựng, nên các thuộc tính nhóm A–D chỉ "
        "được tính trên vùng món ăn. Theo mục 1.4, mặt nạ vùng món được xây dựng dựa trên độ tương "
        "phản màu và kết cấu giữa phần giữa đĩa với phần vành:")
    R.bullet("đường tròn đĩa (cx, cy, r) của ảnh trong kho lấy từ metadata ở Phần 1; với ảnh mới, "
             "đường tròn được phát hiện lại bằng Hough trên ảnh đã chuẩn hóa;")
    R.bullet("màu của vành là trung vị màu Lab trên dải 0,85r–0,97r; kết cấu của vành là phân vị 75% "
             "độ lệch chuẩn mức xám cục bộ (cửa sổ 7 × 7) trên cùng dải;")
    R.bullet("một điểm ảnh nằm trong bán kính 0,97r được xem là món ăn nếu màu khác màu vành "
             "(ΔE > 22, kênh độ sáng L lấy trọng số 0,5 để bóng đổ trên mặt đĩa không bị nhận nhầm là "
             "món) hoặc kết cấu cao hơn kết cấu vành 12 đơn vị; sau đó làm sạch mặt nạ bằng phép mở "
             "7 × 7 và phép đóng 15 × 15;")
    R.bullet("nếu mặt nạ chiếm dưới 5% hoặc trên 85% diện tích đĩa, tức không tách được món khỏi vành, "
             "hệ thống dùng mặt nạ dự phòng là hình tròn đồng tâm bán kính 0,842r (mask_fallback = True).")
    R.p(f"Cùng với mặt nạ, hệ thống tính ba thuộc tính mô tả đã nêu ở mục 1.4 và 1.8: food_ratio – tỉ "
        f"lệ diện tích món ăn trên diện tích đĩa; vanh_bat – bề rộng tương đối của vành, đo trên 24 tia "
        f"từ mép đĩa vào tâm, mỗi tia 10 bước, đếm số bước còn thuộc vành; edge_density – tỉ lệ điểm "
        f"cạnh Canny trong vùng món. Trên {n_img} ảnh của kho, {n_fb} ảnh ({pct(n_fb / n_img)}) dùng mặt nạ "
        f"dự phòng; food_ratio trung bình {vn(fr_mean, 3)}, vanh_bat trung bình {vn(vb_mean, 3)}, mật độ "
        f"cạnh trung bình {vn(ed_mean, 3)}.")

    R.p("3.4. Thuật toán trích rút 11 bộ thuộc tính", "Heading 2")
    R.p("Mỗi bộ thuộc tính có số chiều và cách tính như Bảng 2.1 và mục 2.3. Tên từng chiều đặt theo "
        "quy ước của Phần 2 (ví dụ A3_mau1_a, B1_homogeneity_d3, C2_so_cum). Bảng 2 tóm tắt cách tính "
        "và độ đo khoảng cách dùng cho từng bộ.")
    R.table(["Bộ · số chiều", "Cách tính", "Độ đo"], [
        ["A1 · 256", "Lượng tử hóa HSV thành lưới 16 × 4 × 4, đếm số điểm ảnh của vùng món trong mỗi ô, chuẩn hóa L1", "χ²"],
        ["A2 · 9", "Trung bình, độ lệch chuẩn, độ xiên (căn bậc ba của mô-men bậc 3) của từng kênh H, S, V (thang 0–1)", "Euclid (z-score)"],
        ["A3 · 20", "Phân cụm K-means 5 cụm trong không gian Lab; mỗi cụm lưu 3 thành phần Lab (thang 0–1, 0,5 là màu trung tính) và tỉ trọng diện tích, xếp theo tỉ trọng giảm dần", "Euclid (z-score)"],
        ["A4 · 192", "Chia vùng món thành 3 vành đồng tâm, mỗi vành tính histogram HSV 4 × 4 × 4", "χ²"],
        ["B1 · 8", "Ma trận đồng xuất hiện mức xám (32 mức, trung bình 4 hướng) ở khoảng cách d = 1 và d = 3; mỗi khoảng cách lấy 4 thống kê Haralick: contrast, correlation, energy, homogeneity", "Euclid (z-score)"],
        ["B2 · 28", "Histogram LBP dạng uniform ở P = 8, R = 1 (10 bin) và P = 16, R = 2 (18 bin)", "χ²"],
        ["B3 · 48", "Ngân hàng lọc Gabor 4 tần số (bước sóng 4, 8, 16, 32 px) × 6 hướng; mỗi đáp ứng lấy trung bình và độ lệch chuẩn", "Euclid (z-score)"],
        ["C1 · 18", "Gradient Sobel, lượng tử góc thành 18 bin (10° mỗi bin), trọng số là biên độ gradient", "χ²"],
        ["C2 · 12", "Mật độ cạnh, số cụm thành phần (ngưỡng Otsu và thành phần liên thông), tỉ lệ phủ đĩa, độ đặc, bề rộng vành bát và 7 mô-men Hu (−sign·log10|h|)", "Euclid (z-score)"],
        ["D1 · 200", "Phát hiện tối đa 500 điểm đặc trưng ORB trong vùng món; phân cụm toàn bộ mô tả ORB của kho thành 200 từ thị giác bằng K-means; biểu diễn mỗi ảnh bằng histogram tần suất từ có trọng số TF-IDF", "χ²"],
        ["E1 · 2048", "Vector tại tầng global average pooling của ResNet-50 tiền huấn luyện ImageNet, chuẩn hóa L2", "cosine"],
    ], [1.6, 6.5, 1.9], caption="Cách tính và độ đo khoảng cách của 11 bộ thuộc tính.",
        bold_first_col=True, font_size=8.5)
    R.p("Độ đo được chọn theo dạng của vector: histogram (A1, A4, B2, C1, D1) là phân bố tần suất nên "
        "dùng khoảng cách χ²; vector thống kê (A2, A3, B1, B3, C2) gồm các đại lượng khác thang đo nên "
        "được chuẩn hóa z-score theo từng chiều rồi dùng khoảng cách Euclid; vector học sâu E1 dùng "
        "khoảng cách cosine.")

    R.p("3.5. Lưu trữ thuộc tính trong cơ sở dữ liệu", "Heading 2")
    R.p(f"Thuộc tính được lưu trong CSDL SQLite cbir_system/food_features.db ({vn(size_mb, 1)} MB). Như mục "
        "1.8, CSDL gồm hai bảng: images lưu thông tin ảnh và features lưu các vector thuộc tính "
        "(Hình 1).")
    R.figure(FIG / "so_do_csdl.png", "Lược đồ cơ sở dữ liệu food_features.db.", 15.5)
    R.p("Hình 2 trình bày chi tiết lược đồ ở hai mức. Ở mức khái niệm (ERD), mỗi ảnh có nhiều vector "
        "thuộc tính; vector thuộc tính là thực thể yếu, được xác định bởi id của ảnh và tên bộ thuộc "
        "tính (feature). Ở mức quan hệ (ERM), liên kết 1 – N này trở thành khóa ngoại features.id tham "
        "chiếu images.id, và khóa chính của bảng features là cặp (id, feature).")
    R.figure(FIG / "so_do_erd_erm.png", "Mô hình thực thể – liên kết (ERD) và mô hình quan hệ (ERM) của "
             "cơ sở dữ liệu.", 16.5)
    R.table(["Bảng", "Số bản ghi", "Nội dung"], [
        ["images", n_img, "Mỗi dòng là một ảnh: id, đường dẫn tệp gốc và tệp chuẩn hóa, các trường nhãn (ten_mon, nhom_mon, do_dung, co_nuoc, clip_conf), các chỉ số kiểm định bố cục (cx, cy, r, roundness, offset, radius_ratio, status, reasons) và các thuộc tính mô tả cấp cao (brightness, saturation, mau_chu_dao, mau_phu, food_ratio, edge_density, glcm_homogeneity, vanh_bat)"],
        ["features", vn(n_feat, 0), f"Vector thuộc tính của từng ảnh theo từng bộ: id, feature, metric, dim, vector (BLOB float32); {n_img} ảnh × 11 bộ. Có thể nạp riêng từng loại thuộc tính mà không cần nạp toàn bộ"],
    ], [1.6, 1.4, 7.0], caption="Các bảng trong cơ sở dữ liệu.", bold_first_col=True, font_size=8.5)
    R.p("CSDL không lưu các giá trị suy ra được từ vector: trung bình, độ lệch chuẩn (z-score) và trung vị "
        "khoảng cách của từng bộ được tính lại từ bảng features mỗi khi hệ thống khởi động. Từ điển 200 từ "
        "thị giác ORB và IDF, cần để tính D1 cho ảnh truy vấn, là mô hình học một lần từ kho ảnh và được lưu "
        "ở tệp orb_codebook.npz, tương tự tệp trọng số của ResNet-50.")
    R.p("Một số câu truy vấn SQL minh họa:", "Normal")
    R.code("""-- số ảnh của các món nhiều ảnh nhất
SELECT ten_mon, COUNT(*) AS so_anh FROM images GROUP BY ten_mon ORDER BY so_anh DESC LIMIT 3;
-- lấy riêng thuộc tính GLCM của các ảnh món cháo
SELECT f.id, f.dim, f.vector FROM features f JOIN images i ON i.id = f.id
WHERE f.feature = 'B1_glcm' AND i.ten_mon = 'chao';""")
    top3 = con.execute("SELECT ten_mon, COUNT(*) FROM images GROUP BY ten_mon ORDER BY 2 DESC LIMIT 3").fetchall()
    n_chao = q1("SELECT COUNT(*) FROM features f JOIN images i ON i.id=f.id "
                "WHERE f.feature='B1_glcm' AND i.ten_mon='chao'")[0]
    R.p("Kết quả: " + "; ".join(f"{a} – {b} ảnh" for a, b in top3)
        + f". Câu truy vấn thứ hai trả về {n_chao} vector 8 chiều.", "Source Note")

    R.p("3.6. Kết quả trích rút", "Heading 2")
    ts = info_db["thoi_gian_s"]
    R.p(f"Quá trình trích rút cho {n_img} ảnh chạy trên CPU mất khoảng {vn(sum(ts.values()) / 60, 1)} phút: "
        f"{vn(ts['A1_C2_ORB'], 0)} giây cho 9 bộ A1–C2 và mô tả ORB (xử lý song song), {vn(ts['tu_dien_D1'], 0)} "
        f"giây để học từ điển và tính D1, {vn(ts['E1'], 0)} giây cho ResNet-50. Bảng 4 trình bày giá trị "
        "thông tin của các bộ thuộc tính thủ công, tính theo cùng cách ở mục 2.4, đặt cạnh số liệu của "
        "Bảng 2.2.")
    old22 = {r[""]: r for r in read_csv(ROOT / "feature_information_summary.csv")}
    iv = REP["gia_tri_thong_tin"]
    R.table(["Bộ", "Số chiều", "Fisher TB (Phần 2 / Phần 3)", "MI TB (Phần 2 / Phần 3)",
             "mAP (Phần 2 / Phần 3)", "Trong/giữa (Phần 2 / Phần 3)"],
            [[SHORT[n], iv[n]["so_chieu"],
              f"{vn(float(old22[SHORT[n]]['fisher_TB']))} / {vn(iv[n]['fisher_TB'])}",
              f"{vn(float(old22[SHORT[n]]['MI_TB']))} / {vn(iv[n]['MI_TB'])}",
              f"{vn(float(old22[SHORT[n]]['mAP']))} / {vn(iv[n]['mAP'])}",
              f"{vn(float(old22[SHORT[n]]['trong/giua']))} / {vn(iv[n]['trong/giua'])}"]
             for n in F.FEATURE_NAMES[:-1]],
            [0.9, 1.0, 2.1, 2.0, 2.0, 2.0],
            caption="Giá trị thông tin của 10 bộ thuộc tính thủ công.",
            bold_first_col=True, font_size=8.5)
    best_f = max(iv, key=lambda n: iv[n]["fisher_TB"])
    R.p(f"Các bộ thuộc tính giữ đúng những đặc điểm đã phân tích ở mục 2.4: {SHORT[best_f]} chỉ có "
        f"{iv[best_f]['so_chieu']} chiều nhưng có Fisher trung bình cao nhất ({vn(iv[best_f]['fisher_TB'])}); A1 và "
        f"A4 có mAP cao nhất trong các bộ thủ công ({vn(iv['A1_hsv_hist']['mAP'])} và "
        f"{vn(iv['A4_ring_hist']['mAP'])}); C1 vẫn là bộ yếu nhất (mAP {vn(iv['C1_edge_orient']['mAP'])}) vì "
        "thức ăn được bày ngẫu nhiên nên hướng cạnh không ổn định giữa các ảnh cùng món.")

    # =========================== PHẦN 4 ===========================
    R.p("PHẦN 4. HỆ THỐNG TÌM KIẾM ẢNH MÓN ĂN TƯƠNG ĐỒNG", "Heading 1")
    R.p("4.1. Sơ đồ khối và quy trình", "Heading 2")
    R.p("Hệ thống gồm hai pha dùng chung bộ trích rút thuộc tính và cơ sở dữ liệu (Hình 3). Pha 1 "
        "(khối K1–K5) chính là Phần 3, chỉ chạy một lần; pha 2 (khối T1–T6) chạy mỗi khi có ảnh truy vấn.")
    R.figure(FIG / "so_do_khoi.png", "Sơ đồ khối hệ thống tìm kiếm ảnh món ăn.", 17.0)
    R.table(["Khối", "Chức năng", "Vào → ra"], [
        ["K1 Kho ảnh", "529 ảnh đã chuẩn hóa và nhãn của Phần 1", "normalized/, labels.csv, metadata.csv"],
        ["K2 Tách vùng món", "Mặt nạ theo tương phản màu và kết cấu với vành (mục 3.3)", "ảnh 840², (cx, cy, r) → mặt nạ, food_ratio, vanh_bat"],
        ["K3 Trích A1–C2", "9 bộ thuộc tính thủ công trên vùng món và mô tả ORB", "ảnh, mặt nạ → 9 vector, mô tả ORB"],
        ["K4 Trích D1, E1", "Từ điển 200 từ + IDF → D1; ResNet-50 → E1", "mô tả ORB của kho, ảnh → D1, E1"],
        ["K5 Đóng gói", "Chuyển 11 vector của mỗi ảnh sang float32 dạng BLOB và ghi vào CSDL", "11 vector → 11 dòng của bảng features"],
        ["CSDL", "Lưu bảng images và features (mục 3.5)", "—"],
        ["T1 Ảnh mới", "Ảnh món ăn bất kỳ do người dùng đưa vào", "tệp ảnh"],
        ["T2 Chuẩn hóa", "Hough, kiểm định bố cục, cắt vuông ngoại tiếp, 840² (mục 3.2)", "ảnh h × w → ảnh 840², chỉ số bố cục"],
        ["T3 Trích thuộc tính", "Giống K2–K4, dùng từ điển và IDF trong orb_codebook.npz", f"ảnh 840² → 11 vector, {vn(dims, 0)} giá trị"],
        ["T4 Khoảng cách", "Khoảng cách từng bộ tới toàn bộ 529 ảnh: χ², Euclid (z-score), cosine", "11 × 529 khoảng cách"],
        ["T5 Ghép thuộc tính", "Chia trung vị, trung bình theo nhóm, ghép các nhóm theo cấu hình", "529 khoảng cách tổng hợp D"],
        ["T6 Xếp hạng", "Sắp xếp D tăng dần (độ tương đồng giảm dần), lấy 5 ảnh đầu", "5 ảnh, tên món, D"],
    ], [2.0, 4.4, 3.6], caption="Chức năng và dữ liệu vào/ra của từng khối.", bold_first_col=True,
        font_size=8.5)
    R.p("Quy trình sử dụng hệ thống:", "Normal").runs[0].bold = True
    for i, (a, b) in enumerate([
        ("Lập cơ sở dữ liệu (một lần): ", "chạy python build_index.py để trích rút và lưu thuộc tính của 529 ảnh."),
        ("Đánh giá: ", "chạy python evaluate.py để đo kết quả tìm kiếm của 21 cấu hình và mAP từng nhóm (dùng làm trọng số nhóm trong engine.py)."),
        ("Tìm kiếm: ", "chạy python search.py anh_mon_an.jpg; chương trình in ra 5 ảnh giống nhất, lưu hình <tên>_top5.png và tệp <tên>_top5.json chứa toàn bộ giá trị trung gian. Tùy chọn --config cho phép chọn một trong 21 cấu hình của Bảng 2.10."),
    ], 1):
        R.bullet(b, f"Bước {i}. {a}")

    R.p("4.2. Phương pháp so khớp và xếp hạng", "Heading 2")
    R.p("Hệ thống so khớp theo cách đã dùng để đánh giá 21 cấu hình ở mục 2.6:")
    R.bullet("χ² = ½ Σ (x − y)² / (x + y) cho các histogram A1, A4, B2, C1, D1; khoảng cách Euclid trên "
             "giá trị đã chuẩn hóa z-score cho A2, A3, B1, B3, C2; khoảng cách cosine (1 − cos) cho E1.",
             "Khoảng cách từng bộ: ")
    R.bullet("khoảng cách của mỗi bộ được chia cho trung vị khoảng cách của mọi cặp ảnh trong kho, để "
             "các bộ có cùng thang đo; giá trị 1 ứng với một cặp ảnh có độ khác biệt ở mức trung vị.",
             "Chuẩn hóa: ")
    R.bullet("khoảng cách của một nhóm (A, B, C, D, E) là trung bình khoảng cách các bộ trong nhóm.",
             "Khoảng cách nhóm: ")
    R.bullet("tổ hợp “đều” lấy trung bình khoảng cách các nhóm; tổ hợp “có trọng số” lấy trung bình có "
             "trọng số, trọng số mỗi nhóm bằng mAP của nhóm trừ mức ngẫu nhiên 0,045; tổ hợp “A–D + E” "
             "lấy trung bình của khoảng cách A–D có trọng số và khoảng cách nhóm E.", "Tổ hợp nhóm: ")
    R.bullet("ảnh trong kho được sắp xếp theo khoảng cách tổng hợp D tăng dần, tức độ tương đồng giảm "
             "dần; 5 ảnh đầu tiên là kết quả.", "Xếp hạng: ")
    R.p("Khi chạy bộ máy so khớp này trên các vector của Phần 2 (features.npz), kết quả P@5, P@10, mAP, "
        "kNN acc và tỉ số trong/giữa của cả 21 cấu hình trùng với Bảng 2.10, cho thấy hệ thống cài đặt "
        "đúng phương pháp đã trình bày.")
    R.p(f"Cấu hình mặc định của hệ thống là “{DEFAULT_CONFIG}”, vì đây là cấu hình sử dụng đầy đủ cả 11 bộ "
        "thuộc tính của Phần 2. Trọng số các nhóm, tính từ mAP đo trên CSDL của Phần 3, là: "
        f"A = {vn(w['A'])}, B = {vn(w['B'])}, C = {vn(w['C'])}, D = {vn(w['D'])}. Ngoài cấu hình mặc định, "
        "người dùng có thể chọn bất kỳ cấu hình nào trong 21 cấu hình, chẳng hạn chỉ dùng ResNet-50 "
        "(--config E1_resnet50) là cấu hình có mAP cao nhất (mục 4.4).")

    # ---- 4.3 trung gian ----
    R.p("4.3. Kết quả trung gian của một truy vấn", "Heading 2")
    lay = d0["layout"]
    R.p("Ảnh truy vấn vi_du_food_452_moi.jpg (thư mục anh_truy_van/) là một ảnh không thuộc kho, được "
        "tạo từ ảnh food_452 (món pad thai) bằng cách thu nhỏ và đặt lên nền 1200 × 900, giống một ảnh "
        "chụp chưa được căn chỉnh. Ảnh gốc food_452 được loại khỏi tập kết quả để hệ thống phải tìm các "
        "ảnh pad thai khác trong kho. Ở khối T2, hệ thống phát hiện đĩa bằng Hough với tâm "
        f"({vn(lay['cx'], 0)}, {vn(lay['cy'], 0)}), bán kính r = {vn(lay['r'], 0)} px, độ tròn {vn(lay['roundness'])}, "
        f"độ lệch tâm {vn(lay['offset'])}, tỉ lệ bán kính {vn(lay['radius_ratio'])}, trạng thái {lay['status']}. "
        f"Ở khối T3, vùng món có food_ratio = {vn(d0['mask']['food_ratio'], 2)} và vanh_bat = "
        f"{vn(d0['mask']['vanh_bat'], 2)}. Hình 4 thể hiện các bước xử lý và giá trị của 11 bộ thuộc tính.")
    R.figure(FIG / "trung_gian_vi_du_food_452_moi.png",
             "Kết quả trung gian khối T1–T3: chuẩn hóa, vùng món ăn và giá trị 11 bộ thuộc tính của ảnh truy vấn.",
             17.0)
    top1 = d0["top5"][0]
    med = {n: corpus_stats(n, db.matrix(n))[2] for n in F.FEATURE_NAMES}
    rows = []
    for n in F.FEATURE_NAMES:
        c = top1["chi_tiet"][n]
        rows.append([SHORT[n], METRIC_VN[F.FEATURE_METRIC[n]], vn(c["d"], 4), vn(med[n], 4),
                     vn(c["d_chuan_hoa"], 3), F.FEATURE_GROUP[n]])
    R.table(["Bộ", "Độ đo", "Khoảng cách d", "Trung vị CSDL", "d / trung vị", "Nhóm"], rows,
            [1.0, 2.2, 1.8, 1.8, 1.7, 1.0],
            caption=f"Khoảng cách từng bộ giữa ảnh truy vấn và ảnh xếp hạng 1 ({top1['id']}, món {top1['ten_mon']}).",
            bold_first_col=True, font_size=8.5)
    gd = top1["khoang_cach_nhom"]
    dw = sum(w[g] * gd[g] for g in "ABCD") / sum(w[g] for g in "ABCD")
    R.p("Khoảng cách các nhóm (trung bình các bộ trong nhóm): "
        + ", ".join(f"{g} = {vn(gd[g])}" for g in "ABCDE")
        + f". Khoảng cách A–D có trọng số = ({' + '.join(f'{vn(w[g])} × {vn(gd[g])}' for g in 'ABCD')}) / "
        f"{vn(sum(w.values()))} = {vn(dw)}. Khoảng cách tổng hợp D = ({vn(dw)} + {vn(gd['E'])}) / 2 = "
        f"{vn(top1['khoang_cach'])}. Cả năm nhóm đều có giá trị nhỏ hơn 1, nghĩa là theo mọi nhóm thuộc tính, "
        "cặp ảnh này giống nhau hơn một cặp ảnh ở mức trung vị của kho.")
    R.figure(FIG / "truy_van_vi_du_food_452_moi.png",
             "Kết quả cuối cùng: 5 ảnh giống nhất theo khoảng cách D tăng dần; các cột phía dưới là khoảng cách từng nhóm thuộc tính.",
             17.0)
    R.table(["Hạng", "Ảnh", "Món", "Nhóm món", "D", "Đúng món"],
            [[r["hang"], r["id"], r["ten_mon"], r["nhom_mon"], vn(r["khoang_cach"]),
              "✓" if r["ten_mon"] == d0["nhan_that"] else "✗"] for r in d0["top5"]],
            [0.9, 1.5, 2.6, 2.0, 1.2, 1.4],
            caption=f"5 ảnh giống nhất với ảnh truy vấn vi_du_food_452_moi (món {d0['nhan_that']}).")
    hit0 = sum(r["ten_mon"] == d0["nhan_that"] for r in d0["top5"])
    R.p(f"Hệ thống trả về {hit0}/5 ảnh đúng món pad thai ở ba vị trí đầu; hai ảnh còn lại là cá kho tộ và "
        "mì Quảng, có tông màu vàng cam và kết cấu sợi, thành phần đan xen tương tự. Thời gian xử lý một "
        f"truy vấn trên CPU: chuẩn hóa và tách vùng món {vn(tm['chuan_hoa_va_mat_na_ms'], 0)} ms, trích thuộc tính "
        f"A–D {vn(tm['thuoc_tinh_A_D_ms'], 0)} ms, ResNet-50 {vn(tm['resnet50_ms'], 0)} ms, so khớp và xếp hạng "
        f"{vn(tm['so_khop_xep_hang_ms'], 0)} ms; tổng cộng khoảng {vn(tm['tong_ms'] / 1000, 1)} giây.")

    R.p("Các truy vấn food_7, food_143 và food_405", "Heading 3")
    R.p("Ba ảnh đã dùng minh họa ở mục 2.6.1 (Hình 2.4–2.6) được đưa vào hệ thống như ảnh mới: mỗi ảnh "
        "đi qua đầy đủ các khối T1–T6 và chính ảnh đó được loại khỏi kết quả.")
    for d in DEMO[1:]:
        R.figure(FIG / f"truy_van_{d['query']}.png",
                 f"Kết quả truy vấn {d['query']} (món {d['nhan_that']}).", 17.0)
        hit = sum(r["ten_mon"] == d["nhan_that"] for r in d["top5"])
        n_mon = so_anh_mon(d["nhan_that"])
        ten = TEN_MON_VN.get(d["nhan_that"], d["nhan_that"])
        kq = "; ".join(f"{r['id']} ({r['ten_mon']}, D = {vn(r['khoang_cach'])})" for r in d["top5"])
        if d["query"] == "food_7":
            nx = (f"Món {ten} có {n_mon} ảnh trong kho nhưng hệ thống trả về {hit}/5 ảnh đúng món; các kết "
                  "quả là những món nước khác như hủ tiếu, bún riêu, bún chả, mì Quảng – cùng đựng trong bát, "
                  "cùng tông màu vàng cam và có sợi bún/mì. Đây chính là trường hợp các món giống nhau về bố "
                  "cục, màu sắc và kết cấu đã phân tích ở mục 1.5.")
        elif d["query"] == "food_143":
            nx = (f"Món {ten} chỉ có {n_mon} ảnh trong kho, nên sau khi loại ảnh truy vấn chỉ còn {n_mon - 1} ảnh "
                  f"đúng món; hệ thống tìm được ảnh này ở vị trí thứ hai. Các kết quả còn lại là những món có "
                  "màu vàng cam, nhiều thành phần đan xen như cá kho tộ, pad thai, mì sốt bò bằm.")
        else:
            nx = (f"Món {ten} chỉ có {n_mon} ảnh trong kho; các kết quả là những món có màu vàng nâu và nhiều "
                  "thành phần như hủ tiếu, huevos rancheros, bún chả, cơm tấm, nên chưa tìm được ảnh đúng món.")
        R.p(f"{nx} Kết quả: {kq}.", "Source Note")

    # ---- 4.4 đánh giá ----
    R.p("4.4. Đánh giá kết quả", "Heading 2")
    R.p(f"Hệ thống được đánh giá theo cách ở mục 2.6. Tập đánh giá gồm {gt['so_anh_danh_gia']} ảnh thuộc "
        f"{gt['so_mon']} món có từ 5 ảnh trở lên. Mỗi ảnh lần lượt được dùng làm truy vấn, hệ thống xếp hạng "
        f"{gt['so_anh_danh_gia'] - 1} ảnh còn lại của tập và kiểm tra kết quả có cùng món hay không; mức ngẫu nhiên "
        f"của P@K là {vn(gt['muc_ngau_nhien'], 3)}. Các chỉ số: P@5, P@10 (tỉ lệ kết quả đúng món trong 5 và 10 ảnh "
        "đầu), mAP (độ chính xác trung bình trên toàn bộ thứ hạng), kNN acc (tỉ lệ ảnh được đoán đúng món "
        "khi bỏ phiếu theo 5 ảnh gần nhất) và tỉ số khoảng cách trung bình trong lớp / giữa lớp (càng nhỏ "
        "càng tốt).")
    rows = [[k, vn(res[k]["P5"]), vn(res[k]["P10"]), vn(res[k]["mAP"]), vn(old[k]["mAP"]),
             vn(res[k]["kNN_acc"]), vn(res[k]["trong/giua"])] for k in CONFIGS]
    R.table(["Cấu hình", "P@5", "P@10", "mAP", "mAP Phần 2", "kNN acc", "Trong/giữa"], rows,
            [3.5, 1.0, 1.0, 1.0, 1.3, 1.1, 1.3],
            caption="Kết quả tìm kiếm của 21 cấu hình thuộc tính trên CSDL Phần 3 (cột mAP Phần 2 lấy từ Bảng 2.10).",
            bold_first_col=True, font_size=8.5)
    R.figure(FIG / "danh_gia_map.png", "So sánh mAP của 21 cấu hình thuộc tính giữa Phần 2 và Phần 3.", 16.5)
    order = sorted("ABCD", key=lambda g: -mapn[g])
    R.p("Nhận xét:", "Normal").runs[0].bold = True
    R.bullet(f"tất cả cấu hình đều vượt mức ngẫu nhiên 0,045; thấp nhất là C1 (mAP {vn(res['C1_edge_orient']['mAP'])}), "
             f"cao nhất là E1 (mAP {vn(e1['mAP'])}, P@5 {vn(e1['P5'])}, kNN acc {vn(e1['kNN_acc'])}).",
             "Hiệu quả chung: ")
    R.bullet("E (" + vn(mapn["E"]) + ") ≫ " + " > ".join(f"{g} ({vn(mapn[g])})" for g in order)
             + "; thuộc tính học sâu vượt trội, trong các nhóm thủ công thì màu sắc là tín hiệu mạnh nhất, "
             "thuộc tính hình dạng yếu nhất do mọi ảnh đều có đường bao tròn giống nhau (mục 1.5.1).",
             "Thứ tự các nhóm: ")
    R.bullet(f"A–D + E đạt P@5 = {vn(de['P5'])}, mAP = {vn(de['mAP'])}, kNN acc = {vn(de['kNN_acc'])}, "
             f"gấp {vn(de['P5'] / gt['muc_ngau_nhien'], 1)} lần mức ngẫu nhiên về P@5.", "Cấu hình mặc định: ")
    R.bullet(f"A–D + E có mAP thấp hơn E1 dùng riêng {pct(1 - de['mAP'] / e1['mAP'])}, do các bộ thủ công yếu hơn làm "
             "loãng tín hiệu mạnh của E1 – đúng với nhận xét ở mục 2.6.", "Ghép thuộc tính không luôn tốt hơn: ")
    R.bullet(f"A+B+C+D có trọng số đạt mAP {vn(res['A+B+C+D (có trọng số)']['mAP'])}, cao hơn khi dùng trọng số đều "
             f"({vn(res['A+B+C+D (đều)']['mAP'])}).", "Gán trọng số có tác dụng: ")
    R.bullet("kết quả của 21 cấu hình trên CSDL Phần 3 rất sát với Bảng 2.10 (Hình 9): E1 đạt mAP "
             f"{vn(e1['mAP'])} so với 0,153, A–D + E đạt {vn(de['mAP'])} so với 0,128.", "So với Phần 2: ")
    ap = REP["ap_theo_mon"][DEFAULT_CONFIG]
    srt = sorted(ap.items(), key=lambda kv: -kv[1])
    R.p("Xét AP theo từng món (cấu hình A–D + E), các món được tìm tốt nhất là "
        + ", ".join(f"{m} ({vn(v)})" for m, v in srt[:4]) + "; các món kém nhất là "
        + ", ".join(f"{m} ({vn(v)})" for m, v in srt[-4:])
        + ". Những món có màu sắc và cách trình bày riêng biệt (hàu, sushi, gỏi rong biển) được tìm tốt; "
        "những món có tông màu vàng – nâu và bố cục giống nhiều món khác dễ bị nhầm lẫn.")

    # =========================== KẾT LUẬN ===========================
    R.p("KẾT LUẬN", "Heading 1")
    R.p("Các kết quả đã đạt được", "Heading 2")
    R.bullet(f"Cài đặt thuật toán trích rút 11 bộ thuộc tính ({vn(dims, 0)} chiều), áp dụng cho {n_img} ảnh và lưu "
             f"vào CSDL SQLite gồm hai bảng images và features ({vn(n_feat, 0)} vector, {vn(size_mb, 1)} MB).")
    R.bullet("Xây dựng hệ thống nhận ảnh món ăn bất kỳ, tự chuẩn hóa bố cục, tách vùng món ăn, trích rút "
             f"thuộc tính, so khớp với CSDL và trả về 5 ảnh giống nhất trong khoảng {vn(tm['tong_ms'] / 1000, 1)} giây.")
    R.bullet("Trình bày đầy đủ sơ đồ khối, quy trình, kết quả trung gian của từng bước và đánh giá trên 21 "
             f"cấu hình thuộc tính; cấu hình mặc định đạt P@5 = {vn(de['P5'])}, mAP = {vn(de['mAP'])}, cấu hình E1 đạt "
             f"mAP = {vn(e1['mAP'])}, đều vượt xa mức ngẫu nhiên 0,045.")
    R.p("Hạn chế và hướng phát triển", "Heading 2")
    R.bullet("Nhãn món ăn được gán tự động bằng CLIP; cần rà soát thủ công toàn bộ để nâng độ chính xác của "
             "nhãn.")
    R.bullet("Nhiều món chỉ có 1–4 ảnh; cần bổ sung ảnh để mỗi món có đủ mẫu cho việc tìm kiếm và đánh giá.")
    R.bullet("Các món có màu sắc, đồ đựng và bố cục giống nhau (đặc biệt là các món nước) vẫn dễ bị nhầm; "
             "có thể cải thiện bằng cách bổ sung thêm ảnh cho các món này.")
    R.bullet("Hệ thống hiện chạy bằng dòng lệnh; hướng phát triển là xây dựng giao diện web để người dùng "
             "tải ảnh lên và xem kết quả trực quan.")
