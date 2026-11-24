"""Nội dung báo cáo Yêu cầu 3–4 (gọi từ make_report.py)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

import features as F
from database import FeatureDB

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
FIG = OUT / "figures"

SHORT = {
    "A1_hsv_hist": "A1 HSV", "A2_color_moments": "A2 Color moments",
    "A3_dominant_colors": "A3 Dominant colors", "A4_ring_hist": "A4 Ring histogram",
    "B1_glcm": "B1 GLCM", "B2_lbp": "B2 LBP", "B3_gabor": "B3 Gabor",
    "C1_edge_orient": "C1 Edge orientation", "C2_shape": "C2 Shape",
    "D1_orb_bovw": "D1 ORB BoVW", "E1_resnet50": "E1 ResNet-50",
}
# Thành viên nhóm cho trang bìa: [("Họ và tên", "MSSV"), ...]. Để trống thì không in bảng.
MEMBERS: list[tuple[str, str]] = []

OLD_MAP = {  # mAP / P@5 trong ablation.csv của YC2
    "A1_hsv_hist": (0.094, 0.104), "A2_color_moments": (0.081, 0.080),
    "A3_dominant_colors": (0.074, 0.070), "A4_ring_hist": (0.089, 0.098),
    "B1_glcm": (0.078, 0.076), "B2_lbp": (0.071, 0.076), "B3_gabor": (0.072, 0.066),
    "C1_edge_orient": (0.063, 0.049), "C2_shape": (0.068, 0.060),
    "D1_orb_bovw": (0.069, 0.064), "E1_resnet50": (0.153, 0.174),
}


def build(R, REP, DEMO, DB, vn, pct):
    AB = REP["ablation"]
    rob = REP["robustness"]
    tm = REP["timing_ms"]
    cv = REP["cv"]
    db = FeatureDB(HERE / "food_features.db")
    w_def = db.config("default")
    used = [n for n in F.FEATURE_NAMES if w_def.get(n, 0) > 0]
    best_key = "E1+A1+A4+B1 (de xuat YC2)"
    sys_m = AB[best_key] if REP["chon_cau_hinh"] == "de_xuat_YC2" else AB["Toi uu (coord. search, toan bo)"]
    e1 = AB["E1_resnet50"]
    wtxt = " + ".join(f"{w_def[n]:g}·{n.split('_')[0]}" for n in used)
    # số liệu bổ sung: mốc ngẫu nhiên, P@5 tối đa, đánh giá khi bỏ ảnh WARN, nhóm món
    BS = json.load(open(OUT / "bo_sung.json", encoding="utf-8"))
    chance = BS["chance_P@5"]
    n_tables = sqlite3.connect(HERE / "food_features.db").execute(
        "select count(*) from sqlite_master where type='table' and name not like 'sqlite_%'").fetchone()[0]

    # ======================= BÌA =======================
    # Trang bìa: cùng cấu trúc với báo cáo YC1–2 (Eyebrow · tên đề tài · phụ đề · ghi chú · ngày lập)
    R.p("BÁO CÁO ĐỒ ÁN", "Eyebrow")
    R.p("XÂY DỰNG HỆ CƠ SỞ DỮ LIỆU LƯU TRỮ VÀ TÌM KIẾM ẢNH MÓN ĂN", "Title")
    R.p("BÁO CÁO TẬP TRUNG VÀO TRÍCH RÚT ĐẶC TRƯNG, HỆ CSDL ĐẶC TRƯNG VÀ HỆ THỐNG TÌM KIẾM ẢNH TƯƠNG ĐỒNG "
        "(YÊU CẦU 3 VÀ 4)", "Subtitle")
    R.p("Triển khai dựa trên bộ dữ liệu (Yêu cầu 1) và bộ 11 họ đặc trưng (Yêu cầu 2) đã báo cáo "
        "trong “Bao_cao_CSDL_tim_kiem_anh_mon_an.docx”. Mã nguồn, CSDL và kết quả nằm trong thư "
        "mục cbir_system/.", "Cover Note")
    if MEMBERS:
        R.table(["STT", "Họ và tên", "MSSV"],
                [[i, ten, ms] for i, (ten, ms) in enumerate(MEMBERS, 1)], [1.2, 5.6, 3.2])
    R.p("Ngày lập: 17/11/2026 · Cập nhật: 24/11/2026", "Caption")

    R.p("TÓM TẮT KẾT QUẢ", "Section Band")
    R.p(f"Đã cài đặt lại toàn bộ 11 thuật toán trích rút đặc trưng của Yêu cầu 2 (tổng "
        f"{vn(sum(F.FEATURE_DIM.values()), 0)} chiều/ảnh), chạy cho {DB['n_img']} ảnh và lưu vào CSDL "
        f"SQLite food_features.db ({vn(DB['size_mb'], 1)} MB, {vn(DB['n_feat'], 0)} bản ghi vector, {n_tables} bảng). "
        f"Trên CSDL này, hệ thống tìm kiếm nhận một ảnh món ăn mới bất kỳ, tự chuẩn hóa bố cục, trích "
        f"đặc trưng, tính khoảng cách theo từng họ, hợp nhất có trọng số ({wtxt}) và trả về 5 ảnh "
        f"giống nhất theo độ tương đồng giảm dần, trong khoảng {vn(tm['tong_ms'] / 1000 if 'tong_ms' in tm else (tm['tien_xu_ly_ms'] + tm['dac_trung_thu_cong_ms'] + tm['resnet50_ms']) / 1000, 1)} giây/truy vấn trên CPU.")
    R.table(["Hạng mục", "Kết quả", "Ghi chú"], [
        ["Trích đặc trưng (YC3)", f"11 họ · {vn(sum(F.FEATURE_DIM.values()), 0)} chiều",
         "A1–A4 màu, B1–B3 kết cấu, C1–C2 hình dạng, D1 ORB-BoVW, E1 ResNet-50"],
        ["CSDL đặc trưng (YC3)", f"{DB['n_img']} ảnh · {DB['n_dish']} món · {vn(DB['n_feat'], 0)} vector",
         "SQLite: ảnh, món, loại đặc trưng, vector BLOB, thống kê chuẩn hóa, từ điển, cấu hình, nhật ký, thông tin bộ dữ liệu"],
        ["Tìm kiếm top-5 (YC4)", f"P@5 = {vn(sys_m['P@5'])} · HR@5 = {pct(sys_m['HR@5'])}",
         f"Leave-one-out theo nhãn món; mốc ngẫu nhiên P@5 = {vn(chance)}; ResNet-50 đơn: P@5 = {vn(e1['P@5'])}, HR@5 = {pct(e1['HR@5'])}"],
        ["Cùng nhóm món", f"P@5 nhóm = {pct(sys_m['P@5_nhom'])}",
         "Kết quả cùng nhóm (món nước, thịt, cơm…) với ảnh truy vấn; nhãn nhóm theo ảnh chưa nhất quán"],
        ["Ảnh kho bị biến đổi, qua toàn pipeline", f"Tìm lại ảnh gốc top-1: {pct(rob['goc (pipeline day du)']['top1_tim_lai_anh_goc'])}",
         "Bền với lật, xoay, đổi sáng, nén JPEG, ảnh nhỏ; chưa thử ảnh hoàn toàn ngoài kho (mục 2.2–2.3)"],
    ], [2.2, 2.6, 5.2], bold_first_col=True)

    # ======================= YC3 =======================
    R.p("1. Yêu cầu 3 — Trích rút đặc trưng và hệ CSDL quản trị đặc trưng", "Heading 1")
    R.p("1.1. Môi trường và tổ chức mã nguồn", "Heading 2")
    R.p("Hệ thống viết bằng Python 3.14 với OpenCV 5, scikit-image, scikit-learn, NumPy và PyTorch/"
        "torchvision (ResNet-50 trọng số ImageNet). CSDL dùng SQLite theo mô hình quan hệ – nhúng, một tệp "
        "duy nhất, không cần máy chủ, phù hợp quy mô vài nghìn ảnh (lý do lựa chọn và so sánh với các mô hình "
        "dữ liệu khác: mục 1.4). Các module:")
    R.table(["Tệp", "Vai trò", "Đầu vào → đầu ra"], [
        ["features.py", "Chuẩn hóa bố cục, tách vùng món, 11 bộ trích đặc trưng",
         "ảnh BGR → dict 11 vector (2.839 giá trị)"],
        ["database.py", "Lược đồ & API CSDL (FeatureDB)", "vector/metadata ↔ SQLite"],
        ["build_index.py", "Lập chỉ mục toàn bộ kho ảnh (pha offline)",
         "normalized/ + labels.csv → food_features.db"],
        ["engine.py", "Bộ máy tìm kiếm: chuẩn hóa, khoảng cách, hợp nhất, xếp hạng",
         "vector truy vấn + CSDL → top-K"],
        ["search.py", "Giao diện dòng lệnh tìm 5 ảnh giống nhất",
         "đường dẫn ảnh → bảng top-5, hình .png, JSON trung gian"],
        ["evaluate.py", "Đánh giá LOO, ablation, chọn trọng số, kiểm thử ảnh mới",
         "CSDL → output/*.csv, eval_report.json"],
        ["make_figures.py, make_report.py", "Sinh hình minh họa và báo cáo này", "→ output/figures, .docx"],
    ], [2.4, 4.2, 3.4], bold_first_col=True)

    R.p("1.2. Tiền xử lý và tách vùng món", "Heading 2")
    R.p("Ảnh trong kho đã được chuẩn hóa ở Yêu cầu 1 (840 × 840, vật đựng ở giữa) nên pha lập chỉ mục "
        "dùng trực tiếp. Với ảnh truy vấn mới (kích thước, bố cục tùy ý), module chuẩn hóa thực hiện: "
        "thu nhỏ cạnh dài về 400 px → lọc trung vị → Hough Circle tìm vật đựng tròn có bán kính từ 30% "
        "cạnh ngắn đến 62% cạnh dài → crop hình vuông cạnh 2,08·r quanh tâm (đệm biên nếu vượt khung) → resize "
        "840 × 840. Nếu không tìm thấy vòng tròn, lấy hình vuông giữa ảnh.")
    R.p("Mặt nạ vùng món (food mask) giới hạn trong đĩa tâm bán kính 0,80R để loại nền và vành; màu vật "
        "đựng được ước lượng bằng trung vị Lab của vành 0,86R–0,98R, pixel có ΔE < 18 so với màu vành hoặc "
        "trắng/xám ít bão hòa (S < 30, V > 200) bị coi là mặt đĩa. Sau phép mở hình thái 7 × 7, nếu mask còn "
        f"dưới 25% vùng tâm thì dùng toàn bộ vùng tâm (xảy ra ở {DB['fallback']} / {DB['n_img']} ảnh). "
        f"Tỉ lệ vùng món trung bình là {vn(DB['food_ratio'], 2)} (tính trên đĩa tâm 0,80R). Con số này không "
        "so sánh trực tiếp được với food_ratio của Yêu cầu 1 (trung vị 0,589) vì YC1 đo theo định nghĩa và "
        "mẫu số khác; mask ở đây cũng dễ dãi hơn – chỉ loại các pixel gần màu vành hoặc trắng/xám, nên một "
        "phần mặt đĩa có màu khác vành vẫn có thể nằm trong mask. Mọi đặc trưng màu, kết cấu, hình dạng "
        "và ORB chỉ tính trên mask; ResNet-50 dùng toàn ảnh (mạng tự học ngữ cảnh).")

    R.p("1.3. Thuật toán trích rút từng họ đặc trưng", "Heading 2")
    R.p("Vector của mỗi họ có đúng số chiều và quy ước đặt tên cột như Yêu cầu 2 "
        "(features_handcrafted.csv), nên có thể đối chiếu trực tiếp với bộ đặc trưng cũ.")
    R.table(["Mã · chiều", "Thuật toán & tham số", "Chuẩn hóa / độ đo"], [
        ["A1 · 256", "Chuyển HSV; histogram 3D 16(H) × 4(S) × 4(V) trên mask (cv2.calcHist)", "L1 = 1 · χ²"],
        ["A2 · 9", "Mean, độ lệch chuẩn, moment bậc 3 (căn bậc 3) của H, S, V chuẩn về [0, 1]", "z-score · Euclid"],
        ["A3 · 20", "k-means (k = 5, k-means++) trên ≤ 6.000 pixel Lab của mask; mỗi cụm (L, a, b, tỉ lệ), xếp theo tỉ lệ giảm dần", "z-score · Euclid"],
        ["A4 · 192", "3 vành đồng tâm (0–⅓, ⅓–⅔, ⅔–1 của 0,8R); mỗi vành histogram HSV 8 × 4 × 2 = 64 bin", "L1 mỗi vành · χ²"],
        ["B1 · 8", "GLCM 32 mức xám, khoảng cách d = 1 và 3, trung bình 4 hướng (0°, 45°, 90°, 135°); contrast, correlation, energy, homogeneity; trên ảnh xám 280 px, nền ngoài mask gán mức 0 và bỏ cặp nền–nền (cặp món–nền ở biên mask vẫn được tính)", "z-score · Euclid"],
        ["B2 · 28", "LBP uniform P = 8, R = 1 (10 bin) và P = 16, R = 2 (18 bin) trên ảnh xám 280 px", "L1 từng phần · χ²"],
        ["B3 · 48", "Băng lọc Gabor 4 bước sóng λ ∈ {4, 8, 16, 32} × 6 hướng (0–150°), σ = 0,56λ, γ = 0,5; mean & std biên độ đáp ứng trong mask", "z-score · Euclid"],
        ["C1 · 18", "Canny (60/150) → hướng gradient Sobel tại pixel biên, histogram 18 bin × 10° có trọng số độ lớn", "L1 = 1 · χ²"],
        ["C2 · 12", "Mật độ cạnh, số cụm thành phần (Otsu + connected components), tỉ lệ phủ, độ đặc (solidity), độ lộ vành, 7 Hu moments (−sign·log10|h|)", "z-score · Euclid"],
        ["D1 · 200", "ORB 500 điểm/ảnh (ảnh 420 px, trong mask) → mô tả 256 bit; từ điển 200 từ học bằng MiniBatch k-means trên 60.000 mô tả; gán từ theo khoảng cách Hamming", "L1 = 1 · χ²"],
        ["E1 · 2048", "ResNet-50 (ImageNet V2), bỏ lớp FC, lấy global-average-pool; ảnh 224 × 224, chuẩn hóa mean/std ImageNet", "L2 · cosine"],
    ], [1.5, 6.3, 2.2], bold_first_col=True, font_size=8)
    R.p("Lý do chọn độ đo: histogram (A1, A4, B2, C1, D1) là phân bố xác suất nên dùng χ² – nhạy với "
        "khác biệt ở các bin nhỏ; vector thống kê có thang đo khác nhau (A2, A3, B1, B3, C2) được z-score "
        "theo thống kê CSDL rồi dùng Euclid chia √dim; vector CNN dùng cosine vì hướng quan trọng hơn độ lớn.",
        "Source Note")

    R.p("1.4. Thiết kế hệ CSDL", "Heading 2")
    R.p(f"CSDL quan hệ gồm {n_tables} bảng (Hình 1). Mỗi cặp (ảnh, họ đặc trưng) là một bản ghi trong bảng "
        "features với vector lưu dạng BLOB float32; cách lưu “dọc” này cho phép thêm/bớt họ đặc trưng "
        "mà không đổi lược đồ, và nạp riêng từng họ thành ma trận khi tìm kiếm. Các thống kê dùng để "
        "chuẩn hóa (μ, σ của vector; μ, σ và 101 phân vị của khoảng cách cặp) cùng từ điển ORB được "
        "lưu kèm để ảnh truy vấn được xử lý nhất quán với dữ liệu đã lập chỉ mục.")
    R.figure(FIG / "so_do_csdl.png", "Lược đồ CSDL food_features.db (mũi tên: khóa ngoại).", 16.5)
    R.table(["Bảng", "Số bản ghi", "Nội dung"], [
        ["dishes", DB["n_dish"], "Danh mục món: tên, nhóm chuẩn của món (theo mo_ta_mon_an.csv của YC1), số ảnh"],
        ["images", DB["n_img"], "Metadata ảnh: đường dẫn, nhãn món, nhóm gán cho từng ảnh (labels.csv), đồ đựng, độ tin cậy CLIP, trạng thái OK/WARN, tỉ lệ vùng món, cờ mask dự phòng, số điểm ORB"],
        ["feature_types", DB["n_ft"], "Danh mục 11 họ: mã, nhóm A–E, số chiều, độ đo, mô tả, tên từng chiều (JSON)"],
        ["features", vn(DB["n_feat"], 0), "Vector đặc trưng (ảnh × họ), BLOB float32 + chuẩn L2"],
        ["feature_stats", 11, "Thống kê chuẩn hóa vector và phân bố khoảng cách cặp của từng họ"],
        ["codebooks", 1, "Từ điển thị giác ORB 200 × 256"],
        ["search_config", len(DB["configs"]), "Các bộ trọng số: " + ", ".join(c[0] for c in DB["configs"])],
        ["query_log", "tăng dần", "Nhật ký truy vấn: thời điểm, ảnh, cấu hình, top-5, thời gian xử lý"],
        ["dataset_info", 4, "Thông tin bộ dữ liệu dạng khóa–giá trị: số ảnh, tổng số chiều, ngày tạo, thư mục ảnh"],
    ], [2.0, 1.4, 6.6], bold_first_col=True)
    R.p(f"Lưu ý về nhóm món: trong labels.csv của YC1, nhóm được gán cho từng ảnh, nên cùng một món có thể "
        f"mang nhiều nhóm ({BS['mon_nhieu_nhom']}/{DB['n_dish']} món; ví dụ pad_thai có ảnh thuộc com, mi_mi_y_kho, "
        "hai_san, thit). Vì vậy bảng dishes lưu nhóm chuẩn của món theo mo_ta_mon_an.csv (khớp bảng mô tả món "
        "ở YC1), còn images.nhom_mon giữ nguyên nhãn theo ảnh để phục vụ chỉ số P@5 nhóm; hiện có "
        f"{BS['anh_khac_nhom_chuan']} ảnh mang nhóm khác nhóm chuẩn của món. images.nhom_mon và dishes.so_anh là "
        "thuộc tính dư thừa có chủ ý (giữ nguyên nhãn gốc, tránh phép đếm khi truy vấn), nên lược đồ không "
        "hoàn toàn ở dạng chuẩn 3; phần lõi (ảnh – họ đặc trưng – vector) thì không dư thừa.", "Source Note")
    R.p("Ví dụ truy vấn SQL trên CSDL:", "Normal")
    R.code("""-- số ảnh và số chiều đặc trưng của từng món
SELECT i.ten_mon, COUNT(DISTINCT i.id) AS so_anh, SUM(t.dim)/COUNT(DISTINCT i.id) AS so_chieu
FROM images i JOIN features f ON f.image_id = i.id JOIN feature_types t ON t.name = f.feature_name
GROUP BY i.ten_mon ORDER BY so_anh DESC LIMIT 3;
-- lấy vector ResNet-50 của một ảnh (Python: np.frombuffer(blob, '<f4'))
SELECT vector FROM features WHERE image_id = 'food_7' AND feature_name = 'E1_resnet50';""")

    con = sqlite3.connect(HERE / "food_features.db")
    rows = con.execute("""SELECT i.ten_mon, COUNT(DISTINCT i.id), SUM(t.dim)/COUNT(DISTINCT i.id)
        FROM images i JOIN features f ON f.image_id=i.id JOIN feature_types t ON t.name=f.feature_name
        GROUP BY i.ten_mon ORDER BY 2 DESC LIMIT 3""").fetchall()
    R.p("Kết quả: " + "; ".join(f"{a} – {b} ảnh – {vn(c, 0)} chiều" for a, b, c in rows) + ".",
        "Source Note")

    R.p("Lựa chọn mô hình dữ liệu và hệ quản trị CSDL", "Heading 3")
    mem_mb = sum(F.FEATURE_DIM.values()) * DB["n_img"] * 8 / 1e6
    R.p("Mô hình quan hệ được chọn vì dữ liệu của đề tài có cấu trúc cố định và quan hệ rõ ràng: một món có "
        "nhiều ảnh, một ảnh có 11 vector đặc trưng, mỗi vector thuộc một loại đặc trưng với số chiều và độ đo "
        "riêng. Các quan hệ một–nhiều này được biểu diễn trực tiếp bằng khóa chính, khóa ngoại và xóa dây "
        "chuyền (xóa ảnh thì vector của ảnh tự xóa theo). Ngoài vector, hệ thống còn phải quản trị thống kê "
        "chuẩn hóa, từ điển ORB, các bộ trọng số, nhật ký truy vấn và metadata ảnh (nhãn, trạng thái OK/WARN); "
        "SQL cho phép lọc và kết nối các dữ liệu này, ví dụ “các ảnh WARN của món pad_thai”.")
    R.p(f"SQLite được chọn thay cho hệ quản trị dạng máy chủ (PostgreSQL, MySQL) vì quy mô nhỏ – {DB['n_img']} ảnh, "
        f"toàn bộ vector chỉ khoảng {vn(mem_mb, 0)} MB khi nạp vào bộ nhớ – nên máy chủ CSDL không mang lại lợi ích; "
        "SQLite nhúng sẵn trong Python, cả CSDL là một tệp nên dễ nộp kèm đồ án và chạy lại ngay, trong khi vẫn "
        "có giao dịch ACID, khóa ngoại và chỉ mục. Điểm SQLite không hỗ trợ tốt là nhiều tiến trình ghi đồng "
        "thời, nhưng hệ thống chỉ ghi khi lập chỉ mục và khi lưu nhật ký truy vấn.")
    R.table(["Mô hình / hệ thống", "Ưu điểm", "Lý do không chọn trong đề tài"], [
        ["CSDL vector (FAISS, Milvus, Qdrant)", "Tìm kiếm gần đúng (ANN) rất nhanh trên hàng triệu vector",
         "Chỉ hỗ trợ L2, cosine, tích vô hướng – không có χ² mà 5 họ histogram cần; không tự hợp nhất 11 họ với "
         f"độ đo khác nhau theo z-score; với {DB['n_img']} ảnh, quét chính xác toàn bộ chỉ mất "
         f"{vn(tm['so_khop_xep_hang_ms'], 1)} ms nên không cần ANN; quản trị metadata, cấu hình, nhật ký kém"],
        ["Tài liệu (MongoDB)", "Lược đồ linh hoạt, lưu bản ghi lồng nhau",
         "Lược đồ ở đây cố định nên không dùng tới sự linh hoạt; ràng buộc toàn vẹn giữa thực thể yếu hơn; "
         "mảng JSON 2.048 số thực cồng kềnh hơn BLOB; cần chạy máy chủ"],
        ["Khóa–giá trị (Redis)", "Đọc/ghi theo khóa rất nhanh",
         "Không lọc hay kết nối theo metadata; chủ yếu lưu trong RAM"],
        ["Đồ thị (Neo4j)", "Truy vấn quan hệ nhiều bước giữa các thực thể",
         "Dữ liệu không có quan hệ dạng mạng lưới để khai thác"],
        ["Tệp phẳng (CSV, .npz như YC2)", "Đơn giản, đọc nhanh vào NumPy",
         "Không có ràng buộc toàn vẹn, không truy vấn, không giao dịch – chưa phải một “hệ CSDL quản trị đặc trưng”"],
        ["Quan hệ dạng máy chủ (PostgreSQL, MySQL)", "Nhiều người dùng đồng thời; PostgreSQL có pgvector",
         "Phải cài đặt, vận hành máy chủ; không có lợi ích ở quy mô hiện tại – là hướng nâng cấp khi kho lớn"],
    ], [3.2, 3.0, 3.8], caption="So sánh các mô hình dữ liệu có thể dùng cho hệ CSDL đặc trưng.",
        bold_first_col=True, font_size=8)
    R.p("Hạn chế của lựa chọn này: SQL không tính được độ tương đồng giữa vector – CSDL đảm nhận lưu trữ và "
        "truy xuất, còn khi tìm kiếm các ma trận đặc trưng được nạp vào bộ nhớ và so khớp bằng NumPy; vector "
        "lưu dạng BLOB nên SQL không đọc được bên trong. Khi kho tăng lên 10⁵–10⁶ ảnh, quét toàn bộ trong RAM "
        "sẽ chậm; khi đó có thể chuyển sang PostgreSQL + pgvector (vừa quan hệ vừa có chỉ mục vector), hoặc "
        "giữ CSDL quan hệ cho metadata và dùng FAISS/HNSW làm chỉ mục riêng cho vector ResNet-50.",
        "Source Note")

    R.p("1.5. Kết quả lập chỉ mục và kiểm tra tính nhất quán", "Heading 2")
    R.p(f"Lập chỉ mục {DB['n_img']} ảnh trên CPU 12 luồng mất khoảng 5,4 phút: ~3 phút cho 9 họ thủ công "
        f"(10 tiến trình song song), ~1 phút huấn luyện từ điển ORB và lập BoVW, ~1,4 phút ResNet-50. "
        f"Trung bình {vn(DB['n_orb'][0], 0)} điểm ORB/ảnh (thấp nhất {DB['n_orb'][1]}). Để kiểm tra rằng "
        "phần cài đặt lại tương đương bộ đặc trưng đã phân tích ở Yêu cầu 2, Bảng dưới so sánh ma trận "
        "khoảng cách cặp (139.656 cặp) giữa vector mới và vector trong features.npz, cùng mAP truy hồi "
        "của từng họ khi dùng riêng.")
    comp = REP["doi_chieu"]
    R.table(["Họ đặc trưng", "Tương quan khoảng cách mới–cũ", "mAP (vector cũ)", "mAP (vector mới)"],
            [[SHORT[n], vn(comp[n]["tuong_quan_khoang_cach"], 2), vn(comp[n]["mAP_cu"]),
              vn(comp[n]["mAP_moi"])] for n in F.FEATURE_NAMES],
            [3, 2.6, 2.2, 2.2], caption="Đối chiếu đặc trưng tái triển khai với features.npz (cùng giao thức LOO).",
            bold_first_col=True)
    hi = [SHORT[n] for n in F.FEATURE_NAMES if comp[n]["tuong_quan_khoang_cach"] >= 0.65]
    lo = [SHORT[n] for n in F.FEATURE_NAMES if comp[n]["tuong_quan_khoang_cach"] < 0.45]
    better = sum(comp[n]["mAP_moi"] >= comp[n]["mAP_cu"] - 0.002 for n in F.FEATURE_NAMES)
    drops = {n: 1 - comp[n]["mAP_cu"] / OLD_MAP[n][0] for n in F.FEATURE_NAMES}
    R.p(f"ResNet-50 gần như trùng khớp (tương quan {vn(comp['E1_resnet50']['tuong_quan_khoang_cach'], 2)}); "
        f"các họ {', '.join(h for h in hi if 'E1' not in h)} tương quan khá (≥ 0,65). "
        f"Các họ {', '.join(lo)} lệch nhiều hơn vì tài liệu YC2 không ghi chi tiết cài đặt (cách tách mask, "
        "ngưỡng Canny/Otsu, cách chuẩn hóa Hu moments, từ điển BoVW học lại…) nên phải tự chọn tham số. "
        f"Tuy vậy, khi đo cùng một giao thức, {better}/11 họ mới có mAP cao hơn hoặc chỉ thấp hơn tối đa 0,002 so với bản cũ, và thứ tự "
        "hiệu quả giữ nguyên (ResNet-50 mạnh nhất; A1/A4 là đặc trưng thủ công tốt nhất), nên kết luận của "
        "Yêu cầu 2 vẫn đúng với bộ đặc trưng mới. Lưu ý: mAP ở đây (LOO, loại lớp 1 ảnh, độ đo và chuẩn hóa "
        f"như mục 1.3) thấp hơn đáng kể so với ablation.csv của YC2 – ví dụ E1 {vn(OLD_MAP['E1_resnet50'][0])} → "
        f"{vn(comp['E1_resnet50']['mAP_cu'])}, A1 {vn(OLD_MAP['A1_hsv_hist'][0])} → {vn(comp['A1_hsv_hist']['mAP_cu'])}, "
        f"B1 {vn(OLD_MAP['B1_glcm'][0])} → {vn(comp['B1_glcm']['mAP_cu'])} ngay trên vector cũ, tức thấp hơn "
        f"{pct(min(drops.values()), 0)} (E1) đến {pct(max(drops.values()), 0)} tùy họ. Vì chênh lệch xuất hiện cả với vector cũ, nguyên nhân là giao thức đo (YC2 không mô tả đầy đủ "
        "cách chia dữ liệu, độ đo khoảng cách và cách tính mAP), không phải do đặc trưng; các con số giữa hai "
        "báo cáo chỉ nên so sánh thứ hạng, không so sánh giá trị tuyệt đối.")

    # ======================= YC4 =======================
    R.p("2. Yêu cầu 4 — Hệ thống tìm kiếm ảnh món ăn tương đồng", "Heading 1")
    R.p("2.1. Sơ đồ khối, chức năng các module và quy trình (4a)", "Heading 2")
    R.p("Hệ thống gồm hai pha dùng chung bộ trích đặc trưng và CSDL (Hình 2). Pha offline (M0–M4) chạy "
        "một lần để lập chỉ mục kho ảnh; pha online (Q0–Q6) chạy cho mỗi ảnh truy vấn.")
    R.figure(FIG / "so_do_khoi.png", "Sơ đồ khối hệ thống tìm kiếm ảnh món ăn tương đồng.", 17.2)
    R.table(["Khối", "Chức năng", "Dữ liệu vào", "Dữ liệu ra"], [
        ["M0 Kho ảnh", "Nguồn ảnh đã chuẩn hóa và nhãn (YC1)", "normalized/*.jpg, labels.csv, metadata.csv", "529 ảnh 840² + nhãn"],
        ["M1 Tiền xử lý", "Đọc ảnh, tách vùng món (mask), ảnh xám, ảnh biên", "ảnh BGR 840²", "ảnh, mask, xám 280², biên"],
        ["M2 Trích đặc trưng", "Chạy 9 bộ thủ công + ORB + ResNet-50", "ảnh + mask", "10 vector + mô tả ORB 500 × 32 byte"],
        ["M3 Từ điển BoVW", "k-means 200 từ; lượng hóa ORB thành histogram", "mô tả ORB của toàn kho", "từ điển 200 × 256; vector D1"],
        ["M4 Thống kê", "μ, σ vector; μ, σ, phân vị khoảng cách cặp", "ma trận đặc trưng 529 × dim", "feature_stats"],
        ["CSDL", "Lưu trữ, truy xuất đặc trưng, thống kê, cấu hình, nhật ký", "kết quả M0–M4", "ma trận đặc trưng theo họ"],
        ["Q0 Ảnh mới", "Ảnh món ăn bất kỳ do người dùng đưa vào", "tệp ảnh", "ảnh BGR h × w"],
        ["Q1 Chuẩn hóa", "Hough Circle → crop vuông → 840² → mask", "ảnh BGR h × w", "ảnh 840², mask, thông số vòng tròn"],
        ["Q2 Trích đặc trưng", "Giống M1–M2, D1 dùng từ điển M3", "ảnh 840² + mask", "11 vector, 2.839 giá trị (đủ 11 họ để xuất JSON trung gian)"],
        ["Q3 Chuẩn hóa vector", "z-score (họ Euclid), chuẩn L2 (E1)", "vector + μ, σ từ CSDL", "vector chuẩn hóa"],
        ["Q4 Khoảng cách", "χ², Euclid, cosine tới 529 ảnh, chỉ cho các họ có wᵢ > 0", "vector truy vấn + ma trận CSDL", f"k × 529 khoảng cách dᵢ (k = số họ có wᵢ > 0; mặc định k = {len(used)})"],
        ["Q5 Hợp nhất", "zᵢ = (dᵢ − μᵢ)/σᵢ; D = Σ wᵢ zᵢ / Σ wᵢ", "dᵢ, μᵢ, σᵢ, trọng số w", "529 khoảng cách hợp nhất D"],
        ["Q6 Xếp hạng", "S = 1 − Φ((D − μ_D)/σ_D); sắp S giảm dần, lấy 5", "D", "top-5: ảnh, món, S; ghi query_log"],
    ], [1.9, 3.3, 2.5, 2.3], caption="Chức năng và dữ liệu vào/ra của từng khối.",
        bold_first_col=True, font_size=8)

    R.p("Quy trình thực hiện yêu cầu đề bài:", "Normal").runs[0].bold = True
    steps = [
        ("Lập chỉ mục (một lần): ", "python build_index.py – trích 11 họ đặc trưng cho 529 ảnh, học từ điển ORB, ghi CSDL và thống kê chuẩn hóa."),
        ("Đánh giá & lưu cấu hình: ", "python evaluate.py – đánh giá từng họ và tổ hợp bằng leave-one-out, so sánh bộ trọng số chọn thủ công với bộ trọng số tối ưu bằng kiểm định chéo 2-fold, lưu các bộ trọng số vào bảng search_config."),
        ("Nhận ảnh truy vấn: ", "python search.py anh_mon_an.jpg – ảnh mới ở định dạng/kích thước bất kỳ."),
        ("Chuẩn hóa & trích đặc trưng: ", "ảnh được đưa về cùng bố cục với kho, tách vùng món, tính 11 vector (2.839 giá trị)."),
        ("So khớp: ", "với mỗi họ i có trọng số wᵢ > 0, tính khoảng cách dᵢ tới mọi ảnh trong CSDL, chuẩn hóa thành zᵢ theo phân bố khoảng cách của CSDL để các họ cùng thang đo."),
        ("Hợp nhất & xếp hạng: ", "D = Σ wᵢzᵢ / Σ wᵢ; đổi sang độ tương đồng S = 1 − Φ((D − μ_D)/σ_D) – xác suất một cặp ảnh ngẫu nhiên trong kho khác nhau nhiều hơn; sắp S giảm dần, trả về 5 ảnh đầu kèm tên món và S."),
        ("Lưu vết: ", "kết quả in ra màn hình, lưu hình *_top5.png, tệp JSON chứa mọi giá trị trung gian và một dòng trong query_log."),
    ]
    for i, (a, b) in enumerate(steps, 1):
        R.bullet(b, f"Bước {i}. {a}")
    R.p(f"Cấu hình mặc định: {', '.join(f'{SHORT[n]} (w = {w_def[n]:g})' for n in used)}. "
        "ResNet-50 mang ngữ nghĩa món ăn, HSV và ring histogram kiểm soát tương đồng màu và bố cục màu theo "
        "vành, GLCM bổ sung độ mịn/thô của bề mặt – đúng hướng phối hợp đã đề xuất ở Yêu cầu 2. Yêu cầu 2 chỉ "
        "nêu hướng phối hợp, không nêu giá trị trọng số; các giá trị trên được chọn thủ công (ResNet-50 chiếm "
        "khoảng 60% tổng trọng số, GLCM bằng một nửa họ màu), không qua tập validation. Vì vậy kết quả LOO của "
        "cấu hình này có thể hơi lạc quan; mục 2.3 kiểm tra lại bằng kiểm định chéo. Các họ còn lại vẫn được lưu "
        "và có thể bật bằng cấu hình khác (ví dụ thu_cong_A_D) khi không muốn dùng CNN.",
        "Callout")

    # ---------------- 2.2 trung gian ----------------
    R.p("2.2. Minh họa kết quả trung gian của một truy vấn (4b)", "Heading 2")
    d0 = DEMO[0]
    qname = d0["query"]
    qj = json.load(open(OUT / "queries" / f"{qname}.json", encoding="utf-8"))
    qf = {k: np.array(v) for k, v in qj["dac_trung_truy_van"].items()}
    lay = d0["layout"]
    R.p(f"Dự án không có sẵn ảnh món ăn nằm ngoài bộ dữ liệu, nên ảnh truy vấn minh họa là ảnh mô phỏng: tạo từ ảnh "
        f"{qname.replace('_moi', '')} (món {d0['nhan_that']}) bằng cách thu nhỏ và đặt lên một nền nhiễu 1200 × 900 – "
        "giống ảnh chụp chưa căn chỉnh; ảnh gốc bị loại khỏi tập kết quả nên hệ thống phải tìm các ảnh khác. "
        f"Khối Q1 tìm được vật đựng bằng {lay['method']}"
        + (f" (tâm ({vn(lay['cx'], 0)}, {vn(lay['cy'], 0)}), r = {vn(lay['r'], 0)} px)" if 'r' in lay else "")
        + f"; mask phủ {pct(d0['mask']['food_ratio'])} vùng tâm. Mask gần như phủ kín là vì vành 0,86R–0,98R dùng để "
        f"ước lượng màu vật đựng rơi vào nền nhiễu (độ lộ vành chỉ {vn(d0['mask']['rim_visible'], 3)}), nên không "
        "loại được phần mặt đĩa – một hạn chế của bước tách vùng món với ảnh mới có nền lạ. Hình 3 thể hiện "
        "giá trị các vector đặc trưng.")
    R.figure(FIG / f"trung_gian_dac_trung_{qname}.png",
             "Kết quả trung gian Q1–Q2: chuẩn hóa, mask, và giá trị 11 họ đặc trưng của ảnh truy vấn.", 17.2)

    top1 = d0["top5"][0]
    t1 = {n: db.matrix(n, [top1["id"]])[0] for n in F.FEATURE_NAMES}
    def fmt(v, nd=3):
        return ", ".join(vn(float(x), nd) for x in v)
    R.table(["Đặc trưng", f"Ảnh truy vấn ({qname})", f"Ảnh hạng 1 ({top1['id']}, {top1['ten_mon']})"], [
        ["A2 mean H, S, V", fmt(qf["A2_color_moments"][:3]), fmt(t1["A2_color_moments"][:3])],
        ["A2 std H, S, V", fmt(qf["A2_color_moments"][3:6]), fmt(t1["A2_color_moments"][3:6])],
        ["A3 màu trội 1 (L, a, b, tỉ lệ)", fmt(qf["A3_dominant_colors"][:4]), fmt(t1["A3_dominant_colors"][:4])],
        ["B1 contrast d1, d3", fmt(qf["B1_glcm"][:2], 2), fmt(t1["B1_glcm"][:2], 2)],
        ["B1 homogeneity d1, d3", fmt(qf["B1_glcm"][6:8]), fmt(t1["B1_glcm"][6:8])],
        ["B2 LBP8 bin 0–4", fmt(qf["B2_lbp"][:5]), fmt(t1["B2_lbp"][:5])],
        ["C1 hướng 0°–40°", fmt(qf["C1_edge_orient"][:5]), fmt(t1["C1_edge_orient"][:5])],
        ["C2 mật độ cạnh, số cụm, phủ", fmt(qf["C2_shape"][:3]), fmt(t1["C2_shape"][:3])],
        ["A1 3 bin lớn nhất (chỉ số: giá trị)",
         ", ".join(f"{i}: {vn(qf['A1_hsv_hist'][i])}" for i in np.argsort(-qf['A1_hsv_hist'])[:3]),
         ", ".join(f"{i}: {vn(t1['A1_hsv_hist'][i])}" for i in np.argsort(-t1['A1_hsv_hist'])[:3])],
        ["E1 ‖v‖₂, số chiều > 0", f"{vn(np.linalg.norm(qf['E1_resnet50']), 2)}, {(qf['E1_resnet50'] > 0).sum()}",
         f"{vn(np.linalg.norm(t1['E1_resnet50']), 2)}, {(t1['E1_resnet50'] > 0).sum()}"],
    ], [3.0, 3.5, 3.5], caption="Trích giá trị đặc trưng của ảnh truy vấn và ảnh xếp hạng 1.",
        bold_first_col=True, font_size=8)

    # tính toán chi tiết
    st = {n: db.stats(n) for n in used}
    ct = top1["chi_tiet"]
    R.p("Tính độ tương đồng giữa truy vấn và ảnh hạng 1 (Q3–Q6):", "Normal").runs[0].bold = True
    rows = []
    for n in used:
        rows.append([SHORT[n], F.FEATURE_METRIC[n], vn(ct[n]["d"], 4), vn(st[n]["dist_mean"], 4),
                     vn(st[n]["dist_std"], 4), vn(ct[n]["z"], 3), f"{ct[n]['w']:g}",
                     vn(ct[n]["w"] * ct[n]["z"], 3)])
    wsum = sum(ct[n]["w"] for n in used)
    rows.append(["Hợp nhất", "", "", "", "", "", f"Σw = {wsum:g}",
                 f"D = {vn(top1['khoang_cach_hop_nhat'], 3)}"])
    R.table(["Họ", "Độ đo", "dᵢ", "μᵢ (CSDL)", "σᵢ (CSDL)", "zᵢ", "wᵢ", "wᵢzᵢ"], rows,
            [2.2, 1.1, 1.2, 1.2, 1.2, 1.0, 0.9, 1.4],
            caption=f"Khoảng cách, chuẩn hóa z-score và hợp nhất cho cặp ({qname}, {top1['id']}).",
            bold_first_col=True, font_size=8)
    mu_d, sd_d = w_def["_fused_mean"], w_def["_fused_std"]
    R.p(f"D = Σwᵢzᵢ / Σwᵢ = {vn(top1['khoang_cach_hop_nhat'], 3)}. Với phân bố D của mọi cặp ảnh trong "
        f"CSDL (μ_D = {vn(mu_d, 3)}, σ_D = {vn(sd_d, 3)}): S = 1 − Φ(({vn(top1['khoang_cach_hop_nhat'], 3)} − "
        f"{vn(mu_d, 3)})/{vn(sd_d, 3)}) = {vn(top1['do_tuong_dong'], 4)}. S gần 1 vì top-5 nằm ở đuôi "
        "rất gần của phân bố (D thấp hơn μ_D khoảng 3σ_D); chênh lệch ở chữ số thập phân thứ 3–4 vẫn phản ánh "
        "đúng thứ tự, còn mức “giống hơn bao nhiêu” nên đọc qua D và zᵢ. zᵢ âm nghĩa là cặp ảnh gần hơn "
        "một cặp ngẫu nhiên trung bình theo họ đó; ví dụ, E1 cho zᵢ thấp nhất, chứng tỏ ResNet-50 là "
        "nguồn bằng chứng chính, còn các họ màu/kết cấu điều chỉnh thứ hạng.")
    R.figure(FIG / f"trung_gian_khoang_cach_{qname}.png",
             "Z-score khoảng cách từng họ đối với 5 kết quả và đóng góp của từng họ vào D hợp nhất.", 17.2)
    R.figure(FIG / f"truy_van_{qname}.png",
             "Kết quả cuối: 5 ảnh giống nhất, xếp theo độ tương đồng S giảm dần; cột dưới là percentile "
             "khoảng cách từng họ (thấp = giống).", 17.2)
    rows = []
    for r in d0["top5"]:
        rows.append([r["hang"], r["id"], r["ten_mon"], r["nhom_mon"], vn(r["khoang_cach_hop_nhat"], 3),
                     vn(r["do_tuong_dong"], 4),
                     "✓" if r["ten_mon"] == d0["nhan_that"] else ("~ cùng nhóm" if r["nhom_mon"] == _grp(db, d0) else "✗")])
    R.table(["Hạng", "Ảnh", "Món", "Nhóm", "D", "S", "Đúng món?"], rows, [0.8, 1.4, 2.4, 1.8, 1.1, 1.1, 1.4],
            caption=f"Top-5 cho truy vấn {qname} (nhãn thật: {d0['nhan_that']}).")

    R.p("Hai truy vấn khác: một trường hợp trung bình và một trường hợp sai món", "Heading 3")
    for d in DEMO[1:]:
        q = d["query"]
        R.figure(FIG / f"truy_van_{q}.png",
                 f"Truy vấn {q} – ảnh {q.replace('_moi', '')} biến đổi “{d['bien_doi']}” (nhãn thật: {d['nhan_that']}).",
                 17.2)
        hits = sum(r["ten_mon"] == d["nhan_that"] for r in d["top5"])
        g = _grp(db, d)
        ghits = sum(r["nhom_mon"] == g for r in d["top5"])
        R.p(f"{q}: {hits}/5 kết quả đúng món {d['nhan_that']}, {ghits}/5 cùng nhóm {g}; S từ {vn(d['top5'][0]['do_tuong_dong'], 4)} "
            f"(hạng 1) xuống {vn(d['top5'][-1]['do_tuong_dong'], 4)} (hạng 5). Kết quả: "
            + "; ".join(f"{r['id']} ({r['ten_mon']}, S = {vn(r['do_tuong_dong'], 4)})" for r in d["top5"]) + ".",
            "Source Note")

    # ---------------- 2.3 đánh giá ----------------
    R.p("2.3. Đánh giá kết quả (4c)", "Heading 2")
    R.p("Giao thức: leave-one-out – lần lượt dùng mỗi ảnh làm truy vấn, tìm trong 528 ảnh còn lại; ảnh "
        f"liên quan là ảnh cùng nhãn món (ten_mon). {AB['E1_resnet50']['so_truy_van']:.0f} ảnh có ít nhất "
        "một ảnh cùng món khác được dùng làm truy vấn. Độ đo: P@1, P@5 (tỉ lệ đúng món trong 5 kết quả), HR@5 "
        "(có ít nhất một kết quả đúng món trong top-5), mAP trên toàn bộ thứ hạng, P@5 nhóm (đúng nhóm món). "
        f"Mốc ngẫu nhiên tính đúng theo giao thức này (kỳ vọng khi xếp hạng ngẫu nhiên 528 ảnh) là P@5 = "
        f"{vn(chance)} và HR@5 = {pct(BS['chance_HR@5'])}; con số 0,045 của pipeline YC2 đo theo giao thức khác nên "
        f"không dùng ở đây. Do nhiều lớp chỉ có 2–5 ảnh, P@5 tối đa có thể đạt là {vn(BS['max_P@5'])} chứ không phải 1.")
    keys = [*F.FEATURE_NAMES, "Nhom A", "Nhom B", "Nhom C", "A–D (deu)", "A–E (deu)",
            "E1+A1+A4+B1 (de xuat YC2)", "Toi uu (coord. search, toan bo)"]
    names = {**SHORT, "Nhom A": "Nhóm A (màu)", "Nhom B": "Nhóm B (kết cấu)", "Nhom C": "Nhóm C (hình dạng)",
             "A–D (deu)": "A–D thủ công, trọng số đều", "A–E (deu)": "A–E, trọng số đều",
             "E1+A1+A4+B1 (de xuat YC2)": "E1+A1+A4+B1 (mặc định)",
             "Toi uu (coord. search, toan bo)": "Trọng số tối ưu (toàn bộ, lạc quan)"}
    R.table(["Cấu hình", "P@1", "P@5", "HR@5", "mAP", "P@5 nhóm"],
            [[names[k], vn(AB[k]["P@1"]), vn(AB[k]["P@5"]), vn(AB[k]["HR@5"]), vn(AB[k]["mAP"]),
              vn(AB[k]["P@5_nhom"])] for k in keys],
            [3.8, 1.2, 1.2, 1.2, 1.2, 1.4], caption="Hiệu quả truy hồi theo cấu hình đặc trưng (LOO).",
            bold_first_col=True, font_size=8)
    R.figure(FIG / "danh_gia_ablation.png", "So sánh mAP và P@5 giữa các cấu hình.", 16.5)

    R.p("Chọn trọng số bằng kiểm định chéo 2-fold", "Heading 3")
    R.p("Để tránh chọn trọng số “khớp” với chính dữ liệu đánh giá, ảnh được chia ngẫu nhiên làm hai nửa; "
        "trọng số được tối ưu (tìm kiếm theo tọa độ trên lưới 0–1,5, E1 cố định = 1) bằng các truy vấn của "
        "nửa này và đo trên nửa kia.")
    R.table(["Fold", "mAP huấn luyện", "mAP kiểm tra – tối ưu", "mAP kiểm tra – mặc định", "mAP kiểm tra – E1",
             "Trọng số tối ưu tìm được"],
            [[f"{c['fold_train'] + 1} → {2 - c['fold_train']}", vn(c["mAP_train"]), vn(c["mAP_test_tuned"]),
              vn(c["mAP_test_de_xuat"]), vn(c["mAP_test_E1"]),
              ", ".join(f"{k.split('_')[0]}={v:g}" for k, v in c["weights"].items())] for c in cv],
            [0.8, 1.3, 1.5, 1.5, 1.3, 3.6], font_size=8)
    gain = REP["cv_gain_tuned_vs_de_xuat"]
    d_e1 = [c["mAP_test_de_xuat"] - c["mAP_test_E1"] for c in cv]
    worse = [f"{c['fold_train'] + 1} → {2 - c['fold_train']}" for c, d in zip(cv, d_e1) if d < 0]
    R.p(("Trọng số tối ưu không vượt cấu hình chọn thủ công trên nửa dữ liệu chưa thấy "
         f"(chênh lệch mAP trung bình {vn(gain, 3)}), nên hệ thống giữ cấu hình thủ công – đơn giản, "
         "dễ giải thích và không quá khớp." if REP["chon_cau_hinh"] == "de_xuat_YC2" else
         f"Trọng số tối ưu cải thiện mAP trên dữ liệu chưa thấy {vn(gain, 3)} nên được chọn làm mặc định.")
        + f" So với chỉ dùng ResNet-50, cấu hình mặc định thay đổi mAP kiểm tra "
        + " và ".join(f"{'+' if d >= 0 else ''}{vn(d, 3)}" for d in d_e1)
        + " ở hai fold"
        + (f"; ở fold {', '.join(worse)} cấu hình mặc định còn thấp hơn ResNet-50 đơn một chút" if worse else "")
        + ". Như vậy lợi ích của việc hợp nhất là có nhưng nhỏ và chưa ổn định giữa các nửa dữ liệu.",
        "Callout")

    R.p("Đường P@k và kiểm thử với ảnh kho bị biến đổi", "Heading 3")
    R.figure(FIG / "danh_gia_pk_robust.png",
             "Trái: P@k theo k. Phải: kiểm thử với ảnh kho bị biến đổi (80 ảnh mỗi phép biến đổi).", 17.2)
    names_t = {"goc (pipeline day du)": "Không biến đổi (qua chuẩn hóa Hough)", "lat ngang": "Lật ngang",
               "xoay 90°": "Xoay 90°", "xoay 30°": "Xoay 30°", "sang +25%": "Tăng sáng 25%",
               "toi -25%": "Giảm sáng 25%", "zoom 85%": "Phóng to (crop 85%)", "JPEG q=30": "Nén JPEG q = 30",
               "anh nho 300px": "Ảnh nhỏ 300 × 300", "dat tren nen 1200x900": "Đặt trên nền 1200 × 900"}
    R.table(["Ảnh truy vấn (ảnh kho biến đổi)", "Top-1 = ảnh gốc", "P@5 (loại ảnh gốc)", "HR@5 (loại ảnh gốc)"],
            [[names_t.get(k, k), pct(v["top1_tim_lai_anh_goc"]), vn(v["P@5_loai_anh_goc"]), pct(v["HR@5"])]
             for k, v in rob.items()], [4, 2, 2, 2],
            caption="Độ bền của toàn bộ pipeline với ảnh truy vấn mới (ảnh gốc biến đổi).", bold_first_col=True)
    worst = min(rob.items(), key=lambda kv: kv[1]["top1_tim_lai_anh_goc"])
    R.p(f"Khi ảnh gốc còn trong CSDL, hệ thống tìm lại đúng nó ở hạng 1 trong "
        f"{pct(min(v['top1_tim_lai_anh_goc'] for v in rob.values()))}–{pct(max(v['top1_tim_lai_anh_goc'] for v in rob.values()))} "
        f"trường hợp; khó nhất là “{names_t.get(worst[0], worst[0])}”. Khi loại ảnh gốc, P@5 dao động "
        f"{vn(min(v['P@5_loai_anh_goc'] for v in rob.values()))}–{vn(max(v['P@5_loai_anh_goc'] for v in rob.values()))}, "
        f"sát mức của ảnh không biến đổi trên cùng 80 ảnh mẫu ({vn(rob['goc (pipeline day du)']['P@5_loai_anh_goc'])}; "
        "mẫu 80 ảnh nên khác chút ít so với LOO toàn bộ). Như vậy bước chuẩn hóa ảnh truy vấn và các thay đổi "
        "thường gặp khi chụp (hướng, ánh sáng, nén, độ phân giải, nền) hầu như không làm giảm chất lượng tìm kiếm.")
    R.p("Cần đọc đúng phạm vi của kiểm thử này: mọi ảnh truy vấn đều sinh ra từ ảnh đã có trong kho. Tỉ lệ tìm "
        "lại ảnh gốc ở hạng 1 chỉ chứng minh hệ thống tìm được bản gần trùng, không chứng minh khả năng tổng "
        "quát với ảnh lạ; chỉ số có ý nghĩa hơn là P@5 khi đã loại ảnh gốc. Đánh giá với ảnh chụp hoàn toàn "
        "nằm ngoài kho (khác người chụp, khác đĩa, khác ánh sáng) chưa được thực hiện và là việc cần bổ sung.",
        "Callout")

    R.p("Ảnh có cảnh báo (WARN) của Yêu cầu 1", "Heading 3")
    bw = BS["bo_warn"]
    R.p(f"Yêu cầu 1 gắn cờ WARN cho 46 ảnh (đa số đĩa bị cắt khung) nhưng vẫn giữ trong kho; hệ thống lập chỉ mục "
        "cả các ảnh này và lưu trạng thái ở images.status. Để kiểm tra ảnh hưởng, đánh giá LOO được chạy lại "
        f"trên {bw['so_anh']} ảnh OK (bỏ ảnh WARN khỏi cả truy vấn lẫn CSDL), cùng cấu hình mặc định:")
    R.table(["Tập ảnh", "Số truy vấn", "P@1", "P@5", "HR@5", "mAP", "Mốc ngẫu nhiên P@5"], [
        [f"Toàn bộ {DB['n_img']} ảnh", f"{sys_m['so_truy_van']:.0f}", vn(sys_m["P@1"]), vn(sys_m["P@5"]),
         pct(sys_m["HR@5"]), vn(sys_m["mAP"]), vn(chance)],
        [f"Chỉ {bw['so_anh']} ảnh OK", f"{bw['default']['so_truy_van']:.0f}", vn(bw["default"]["P@1"]),
         vn(bw["default"]["P@5"]), pct(bw["default"]["HR@5"]), vn(bw["default"]["mAP"]), vn(bw["chance_P@5"])],
        [f"Chỉ {bw['so_anh']} ảnh OK – E1 đơn", f"{bw['E1']['so_truy_van']:.0f}", vn(bw["E1"]["P@1"]),
         vn(bw["E1"]["P@5"]), pct(bw["E1"]["HR@5"]), vn(bw["E1"]["mAP"]), vn(bw["chance_P@5"])],
    ], [3.2, 1.3, 1.0, 1.0, 1.1, 1.0, 1.4], caption="Ảnh hưởng của ảnh WARN tới kết quả tìm kiếm (LOO).",
        bold_first_col=True, font_size=8.5)
    R.p(f"Kết quả gần như không đổi (mAP {vn(sys_m['mAP'])} → {vn(bw['default']['mAP'])}, HR@5 "
        f"{pct(sys_m['HR@5'])} → {pct(bw['default']['HR@5'])}), nên ảnh WARN không làm sai lệch kết luận. Khi triển "
        "khai, có thể loại ảnh WARN khỏi kết quả bằng tùy chọn search.py --bo-warn trong lúc chờ duyệt thủ công.")

    R.p("Hiệu năng thời gian", "Heading 3")
    tot = tm["tien_xu_ly_ms"] + tm["dac_trung_thu_cong_ms"] + tm["resnet50_ms"] + tm["so_khop_xep_hang_ms"]
    R.table(["Bước", "Thời gian trung bình (ms)", "Tỉ lệ"], [
        ["Q1 Chuẩn hóa + mask", vn(tm["tien_xu_ly_ms"], 0), pct(tm["tien_xu_ly_ms"] / tot)],
        ["Q2 Đặc trưng thủ công + ORB/BoVW", vn(tm["dac_trung_thu_cong_ms"], 0), pct(tm["dac_trung_thu_cong_ms"] / tot)],
        ["Q2 ResNet-50 (CPU)", vn(tm["resnet50_ms"], 0), pct(tm["resnet50_ms"] / tot)],
        ["Q3–Q6 So khớp 529 ảnh + xếp hạng", vn(tm["so_khop_xep_hang_ms"], 1), pct(tm["so_khop_xep_hang_ms"] / tot)],
        ["Tổng", vn(tot, 0), "100%"],
    ], [4.5, 3, 2.5], bold_first_col=True)
    R.p("So khớp tuyến tính trên ma trận chỉ mất vài mili-giây cho 529 ảnh; chi phí chủ yếu ở trích đặc "
        "trưng (đặc biệt Gabor, ORB và ResNet-50 trên CPU), không phụ thuộc kích thước kho. Hiện Q2 trích đủ "
        f"11 họ để xuất toàn bộ giá trị trung gian, dù cấu hình mặc định chỉ dùng {len(used)} họ; nếu chỉ trích các "
        "họ có wᵢ > 0 (bỏ Gabor, ORB, LBP…) thì phần lớn thời gian đặc trưng thủ công sẽ được cắt bớt. Với kho lớn "
        "hơn nhiều (10⁵–10⁶ ảnh) nên thay quét tuyến tính bằng chỉ mục ANN (FAISS/HNSW) cho vector E1.",
        "Source Note")

    R.p("Phân tích theo món", "Heading 3")
    good = REP["lop_tot"][:6]
    bad = REP["lop_kem"][::-1][:6]
    R.table(["Món tìm tốt (AP cao)", "AP", "Số ảnh", "Món tìm kém (≥ 5 ảnh)", "AP", "Số ảnh"],
            [[g[0], vn(g[1]), int(g[2]), b[0], vn(b[1]), int(b[2])] for g, b in zip(good, bad)],
            [2.6, 1, 1, 2.6, 1, 1], font_size=8.5)

    R.p("Nhận xét tổng hợp", "Heading 3")
    R.bullet(f"Hệ thống đáp ứng đúng chức năng đề bài: nhận một ảnh truy vấn, trả về 5 ảnh xếp theo độ tương đồng "
             f"giảm dần. Với cấu hình mặc định, trung bình {vn(5 * sys_m['P@5'], 2)}/5 kết quả đúng món (P@5 = "
             f"{vn(sys_m['P@5'])}, gấp khoảng {vn(sys_m['P@5'] / chance, 1)} lần mốc ngẫu nhiên {vn(chance)}) và "
             f"{pct(sys_m['HR@5'])} truy vấn có ít nhất một ảnh đúng món trong top-5 (ngẫu nhiên: "
             f"{pct(BS['chance_HR@5'])}); {pct(sys_m['P@5_nhom'])} kết quả cùng nhóm món.",
             "Đạt yêu cầu: ")
    R.bullet(f"Hợp nhất E1 với A1, A4, B1 tăng P@5 từ {vn(e1['P@5'])} lên {vn(AB[best_key]['P@5'])}, HR@5 từ "
             f"{pct(e1['HR@5'])} lên {pct(AB[best_key]['HR@5'])} và mAP từ {vn(e1['mAP'])} lên {vn(AB[best_key]['mAP'])} "
             "so với chỉ dùng ResNet-50 trên LOO. Mức tăng này nhỏ, trọng số lại chọn thủ công, và ở kiểm định chéo "
             "không ổn định giữa hai fold, nên chỉ nên xem là cải thiện nhẹ. Ngược lại, ghép đều "
             f"tất cả 11 họ làm giảm rõ mAP (A–E đều: {vn(AB['A–E (deu)']['mAP'])}) vì các họ yếu gây nhiễu – khẳng "
             "định nhận định ở YC2 rằng nhiều đặc trưng chưa chắc tốt hơn.", "Hợp nhất có chọn lọc – cải thiện nhẹ: ")
    R.bullet("Kết quả sai món thường vẫn giống về thị giác (cùng tông màu, cùng kiểu bát nước, cùng cách bày) "
             "– thấy rõ ở các truy vấn minh họa. Đây là giới hạn của đặc trưng thị giác cấp thấp và của "
             "ResNet-50 huấn luyện trên ImageNet (không chuyên món ăn).", "Lỗi có tính nhất quán: ")
    R.bullet("Nhãn món là dự đoán CLIP chưa duyệt; 89 lớp phân bố rất lệch (1–41 ảnh/lớp), nhiều lớp chỉ 2–5 "
             f"ảnh nên P@5 tối đa có thể đạt chỉ là {vn(BS['max_P@5'])}. Nhãn nhóm theo ảnh cũng chưa nhất quán "
             f"({BS['mon_nhieu_nhom']} món mang nhiều nhóm, ví dụ ảnh pad_thai được gán khi thì com, khi thì hai_san "
             "hay mi_mi_y_kho), nên P@5 nhóm bị đánh giá thấp. Ảnh truy vấn trong các thử nghiệm đều sinh từ ảnh "
             "trong kho; chưa có đánh giá với ảnh hoàn toàn ngoài kho. Vì vậy các con số trên là ước lượng trong "
             "phạm vi bộ dữ liệu; truy vấn minh họa food_7 cho thấy kết quả “sai món” vẫn đều là món "
             "nước dạng bún/phở, tức tương đồng về nội dung thị giác.",
             "Giới hạn đánh giá: ")
    R.bullet("(1) thay E1 bằng mô hình mạnh hơn hoặc tinh chỉnh trên ảnh món ăn (Food-101, CLIP/DINOv2); "
             "(2) duyệt nhãn thủ công và gộp lớp hiếm; (3) học trọng số/metric (metric learning) khi có thêm dữ "
             "liệu, chọn trọng số trên tập validation tách riêng; (4) bổ sung bộ ảnh kiểm thử chụp ngoài kho; "
             "(5) phản hồi liên quan (relevance feedback) từ người dùng; (6) chỉ trích các họ có trọng số > 0 để "
             "giảm thời gian truy vấn; (7) chỉ mục ANN khi kho lớn.",
             "Hướng cải thiện: ")

    R.p("3. Kết luận", "Heading 1")
    R.p(f"Yêu cầu 3: 11 họ đặc trưng xác định ở Yêu cầu 2 đã được cài đặt thành module trích rút độc lập, "
        f"áp dụng cho toàn bộ {DB['n_img']} ảnh và quản trị trong CSDL SQLite gồm {n_tables} bảng (ảnh, món, "
        "loại đặc trưng, vector, thống kê, từ điển, cấu hình, nhật ký, thông tin bộ dữ liệu); nhóm món của bảng "
        "dishes lấy theo mô tả món của YC1. Đối chiếu cho thấy đặc trưng mới có cùng thứ hạng hiệu quả với bộ "
        "đặc trưng đã phân tích (ResNet-50 mạnh nhất, A1/A4 là thủ công tốt nhất).")
    R.p(f"Yêu cầu 4: hệ thống tìm kiếm hai pha với 7 khối online trả về top-5 ảnh giống nhất kèm độ tương "
        f"đồng, toàn bộ giá trị trung gian được xuất ra JSON và hình minh họa. Cấu hình mặc định đạt P@5 = "
        f"{vn(sys_m['P@5'])} (gấp {vn(sys_m['P@5'] / chance, 1)} lần ngẫu nhiên), HR@5 = {pct(sys_m['HR@5'])}, "
        f"mAP = {vn(sys_m['mAP'])}, cao hơn mọi họ đơn lẻ trên LOO (hơn ResNet-50 đơn không nhiều), và bền với "
        "các biến đổi thường gặp của ảnh chụp. Việc còn thiếu là kiểm thử với ảnh hoàn toàn nằm ngoài kho.")

    R.p("Phụ lục — Hướng dẫn chạy", "Heading 2")
    R.code("""cd cbir_system
pip install opencv-python-headless scikit-image scikit-learn torch torchvision pandas matplotlib
python build_index.py                         # YC3: trích đặc trưng + tạo food_features.db
python evaluate.py                            # đánh giá, chọn & lưu trọng số
python search.py duong_dan/anh_moi.jpg        # YC4: top-5 + output/queries/*_top5.png/.json
python search.py anh.jpg --config chi_resnet  # chạy với cấu hình trọng số khác
python search.py anh.jpg --bo-warn            # loại ảnh WARN (YC1) khỏi kết quả""")
    R.p("Tệp kết quả: cbir_system/food_features.db; output/features_v2.npz; output/ablation_v2.csv; "
        "output/robustness.csv; output/doi_chieu_dac_trung_cu.csv; output/ap_theo_mon.csv; "
        "output/eval_report.json; output/bo_sung.json; output/queries/; output/figures/.", "Source Note")


def _grp(db, d0):
    iid = d0["query"].replace("_moi", "")
    return db.con.execute("select nhom_mon from images where id=?", (iid,)).fetchone()[0]
