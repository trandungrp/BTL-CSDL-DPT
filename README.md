# Hệ CSDL lưu trữ và tìm kiếm ảnh món ăn – Nhóm 25

Đưa vào một ảnh món ăn, hệ thống trả về **5 ảnh giống nhất** trong kho 529 ảnh (89 món), xếp theo khoảng cách tăng dần (độ tương đồng giảm dần).

- **Báo cáo lần 1 – Phần 1–2** (bộ dữ liệu, 11 bộ thuộc tính): `Báo cáo lần 1 - Nhóm 25 (1).pdf`
- **Báo cáo lần 2 – Phần 3–4** (trích rút, lưu trữ thuộc tính, hệ thống tìm kiếm): `Báo cáo lần 2 - Nhóm 25.docx`, mã nguồn trong `cbir_system/`

Phần 3–4 **không thêm phương pháp mới**: chuẩn hóa ảnh (mục 1.2), tách vùng món (mục 1.4), 11 bộ thuộc tính (mục 2.3), lưu trữ (mục 1.8), độ đo và cách ghép bộ thuộc tính, giao thức đánh giá (mục 2.6) đều lấy từ báo cáo lần 1. `evaluate.py` chạy cách so khớp trên `features.npz` của lần 1 và tái tạo Bảng 2.10 (chênh lệch tối đa 0,001).

CSDL `cbir_system/food_features.db` **đã được lập sẵn**, nên có thể tìm kiếm ngay.

---

## 1. Chạy nhanh bằng Docker

```bash
docker compose up --build
```

Lệnh này tự build môi trường rồi khởi động cả giao diện web và API tìm kiếm trong dịch vụ `cbir`. CSDL đã có sẵn; không cần chạy thêm lệnh lập chỉ mục.

Mở **http://localhost:5000**, tải ảnh món ăn lên (chọn tệp, kéo thả hoặc dán bằng Ctrl+V); hệ thống tự tìm và hiển thị 5 ảnh tương đồng nhất kèm độ tương đồng. Dừng ứng dụng bằng `Ctrl+C`. Lần build đầu sẽ tải thư viện và trọng số ResNet-50.

Nếu đã chạy dịch vụ `web` từ cấu hình cũ, dùng `docker compose up --build --remove-orphans` để thay container cũ bằng dịch vụ mới trong cùng một lệnh.

### Tìm kiếm bằng dòng lệnh (tùy chọn)

Chạy demo với ảnh có sẵn:

```bash
docker compose run --rm cbir search.py ../anh_truy_van/vi_du_food_452_moi.jpg --loai food_452
```

Kết quả in ra màn hình; hình `*_top5.png` và tệp `*_top5.json` (mọi giá trị trung gian) nằm trong `cbir_system/output/queries/`.

> `anh_truy_van/vi_du_food_452_moi.jpg` là ảnh mô phỏng tạo từ ảnh `food_452` của kho (thu nhỏ, đặt lên nền 1200 × 900), nên lệnh demo dùng `--loai food_452` để loại ảnh gốc.

Tìm với ảnh của bạn (chép ảnh vào `anh_truy_van/`):

```bash
docker compose run --rm cbir search.py ../anh_truy_van/ten_anh.jpg
```

### Tùy chọn của `search.py`

| Tùy chọn | Ý nghĩa |
|---|---|
| `-k N`, `--top N` | Số ảnh trả về (mặc định 5) |
| `--config TÊN` | Một trong 21 cấu hình của Bảng 2.10 (mặc định `A–D + E`; ví dụ `E1_resnet50`, `A_mau`, `"A+B+C+D (có trọng số)"`) |
| `--list-configs` | Liệt kê các cấu hình |
| `--loai id1,id2` | Loại các ảnh có id này khỏi kết quả |
| `--exclude-self` | Loại ảnh cùng tên với ảnh truy vấn (khi thử bằng ảnh có sẵn trong kho) |
| `--out THƯ_MỤC` | Nơi lưu hình và JSON (mặc định `output/queries/`) |

```bash
docker compose run --rm cbir search.py ../normalized/food_7.jpg --exclude-self
docker compose run --rm cbir search.py ../normalized/food_7.jpg --exclude-self --config E1_resnet50
```

---

## 2. Chạy lại toàn bộ quy trình (không bắt buộc)

| Bước | Lệnh | Tác dụng | Thời gian* |
|---|---|---|---|
| 1. Phần 3 – trích rút và lưu trữ | `docker compose run --rm cbir build_index.py` | Trích 11 bộ thuộc tính cho 529 ảnh, học từ điển ORB, **ghi đè** `food_features.db` và `orb_codebook.npz` | ~5 phút |
| 2. Phần 4 – đánh giá | `docker compose run --rm cbir evaluate.py` | Tái lập Bảng 2.10 từ `features.npz`; đánh giá 21 cấu hình trên CSDL mới; báo nếu cần cập nhật trọng số nhóm (`MAP_NHOM` trong `engine.py`) | ~1 phút |
| 3. Hình minh họa | `docker compose run --rm cbir make_figures.py` | Sơ đồ khối, sơ đồ CSDL, 4 truy vấn demo, biểu đồ đánh giá | ~1 phút |
| 4. Báo cáo Word | `docker compose run --rm cbir make_report.py` | Sinh lại báo cáo Phần 3–4 | vài giây |

\* Đo trên CPU 12 luồng.

---

## 3. Chạy không dùng Docker

Cần Python ≥ 3.10.

```bash
pip install -r requirements.txt
cd cbir_system
python search.py ../anh_truy_van/vi_du_food_452_moi.jpg --loai food_452
```

---

## 4. Cấu trúc thư mục

```
.
├── Báo cáo lần 1 - Nhóm 25 (1).pdf       ← Phần 1–2
├── Báo cáo lần 2 - Nhóm 25.docx          ← Phần 3–4
├── normalized/                           ← 529 ảnh kho 840 × 840 (Phần 1)
├── labels.csv, metadata.csv, quality.csv, mo_ta_mon_an.csv            ← Phần 1
├── features.npz, features_handcrafted.csv, food_cbir.db, ablation.csv … ← Phần 2
├── anh_truy_van/                         ← đặt ảnh cần tìm vào đây
└── cbir_system/
    ├── features.py        ← chuẩn hóa (1.2), tách vùng món (1.4), 11 bộ thuộc tính (2.3)
    ├── database.py        ← CSDL SQLite 2 bảng: images, features (1.8)
    ├── build_index.py     ← Phần 3
    ├── engine.py          ← khoảng cách, ghép bộ thuộc tính, xếp hạng (2.6)
    ├── search.py          ← tìm 5 ảnh giống nhất (dòng lệnh)
    ├── evaluate.py        ← đánh giá 21 cấu hình; tái lập Bảng 2.10
    ├── make_figures.py, make_report.py, build_report_content.py
    ├── food_features.db   ← CSDL: thông tin ảnh và vector thuộc tính
    ├── orb_codebook.npz   ← từ điển ORB + IDF (tệp mô hình, để tính D1 cho ảnh truy vấn)
    └── output/            ← queries/, figures/, *.csv, eval_report.json, build_info.json
```

## 5. Giới hạn

- Nhãn món là nhãn CLIP chưa duyệt toàn bộ; 57 món có dưới 5 ảnh không tham gia đánh giá.
- Mặt nạ vùng món được cài đặt lại theo mô tả mục 1.4 (mã của lần 1 không còn), tỉ lệ dùng mặt nạ dự phòng 18,3% thay vì 37,8%.
- Kết quả trên 402 ảnh / 32 món: cấu hình mặc định A–D + E mAP 0,129, P@5 0,158; E1 đơn mAP 0,154, P@5 0,180 (mức ngẫu nhiên 0,045).
