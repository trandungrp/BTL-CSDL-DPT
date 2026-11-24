# Hệ CSDL lưu trữ và tìm kiếm ảnh món ăn

Đưa vào một ảnh món ăn, hệ thống trả về **5 ảnh giống nhất** trong kho 529 ảnh (89 món), xếp theo độ tương đồng giảm dần.

- **Yêu cầu 1–2** (bộ dữ liệu, 11 họ đặc trưng): `Bao_cao_CSDL_tim_kiem_anh_mon_an.docx`
- **Yêu cầu 3–4** (trích đặc trưng, CSDL SQLite, hệ thống tìm kiếm): `Bao_cao_YC3_YC4_trich_rut_dac_trung_va_tim_kiem.docx`, mã nguồn trong `cbir_system/`

CSDL đặc trưng `cbir_system/food_features.db` **đã được lập sẵn**, nên có thể tìm kiếm ngay mà không cần chạy lại bước trích đặc trưng.

---

## 1. Chạy nhanh bằng Docker (khuyến nghị)

Cần cài **Docker Desktop** (Windows/macOS) hoặc Docker Engine + Compose v2 (Linux). Mở terminal tại thư mục chứa file này.

```bash
# 1) Tạo image – chỉ làm một lần, mất vài phút (tải PyTorch CPU và trọng số ResNet-50)
docker compose build

# 2) Chạy demo: tìm 5 ảnh giống ảnh ví dụ trong anh_truy_van/
docker compose run --rm cbir
```

Kết quả in ra màn hình, ví dụ:

```
Hạng Ảnh        Món                    D hợp nhất  Độ tương đồng
1    food_399   pad_thai                   -2.651         0.9996
2    food_454   pad_thai                   -2.622         0.9995
...
Đã lưu: /app/cbir_system/output/queries/vi_du_food_452_moi_top5.png và .json
```

Hình minh họa và tệp JSON nằm trong `cbir_system/output/queries/` trên máy bạn: thư mục dự án được gắn thẳng vào container, nên mọi kết quả đều ghi ra đây.

> Ảnh ví dụ `vi_du_food_452_moi.jpg` là ảnh mô phỏng tạo từ ảnh `food_452` của kho (thu nhỏ, đặt lên nền nhiễu), nên lệnh demo dùng `--loai food_452` để loại ảnh gốc. Kết quả gồm đúng 5 ảnh như Bảng 5 của báo cáo YC3–4, nhưng thứ tự và giá trị D có thể chênh nhẹ, vì ảnh ví dụ đã bị nén JPEG khi lưu ra tệp.

### Tìm kiếm với ảnh của bạn

Chép ảnh (JPG/PNG, kích thước bất kỳ) vào thư mục `anh_truy_van/`, rồi chạy:

```bash
docker compose run --rm cbir search.py ../anh_truy_van/ten_anh.jpg
```

Đường dẫn ảnh tính từ thư mục `cbir_system/` bên trong container. Mọi tệp trong thư mục dự án đều truy cập được qua `../`.

### Các tùy chọn của `search.py`

| Tùy chọn | Ý nghĩa | Ví dụ |
|---|---|---|
| `--top N` | Số ảnh trả về (mặc định 5) | `--top 10` |
| `--config TÊN` | Bộ trọng số (xem bên dưới) | `--config chi_resnet` |
| `--loai id1,id2` | Loại các ảnh có id này khỏi kết quả | `--loai food_452` |
| `--exclude-self` | Loại ảnh cùng tên với ảnh truy vấn, dùng khi thử bằng ảnh có sẵn trong kho | xem ví dụ dưới |
| `--bo-warn` | Loại 46 ảnh bị gắn cảnh báo WARN ở Yêu cầu 1 | |
| `--out THƯ_MỤC` | Thư mục lưu hình và JSON (mặc định `output/queries/`) | |

Các bộ trọng số có trong CSDL (bảng `search_config`):

| Tên | Họ đặc trưng dùng |
|---|---|
| `default` | E1 ResNet-50 (w = 4) + A1 HSV (1) + A4 Ring histogram (1) + B1 GLCM (0,5) |
| `de_xuat_yc2` | Giống `default` |
| `tuned` | Trọng số tối ưu trên toàn bộ dữ liệu (chỉ để tham khảo, kết quả đánh giá lạc quan) |
| `chi_resnet` | Chỉ ResNet-50 |
| `thu_cong_A_D` | 10 họ thủ công A1–D1, không dùng CNN |

Ví dụ thử với một ảnh có sẵn trong kho:

```bash
docker compose run --rm cbir search.py ../normalized/food_7.jpg --exclude-self
docker compose run --rm cbir search.py ../normalized/food_7.jpg --exclude-self --config thu_cong_A_D --bo-warn
```

---

## 2. Chạy lại toàn bộ quy trình (không bắt buộc)

Chỉ cần làm khi bạn muốn tạo lại CSDL, số liệu đánh giá, hình hoặc báo cáo từ đầu. Mọi lệnh đều có dạng `docker compose run --rm cbir <script>.py`.

| Bước | Lệnh | Tác dụng | Thời gian* |
|---|---|---|---|
| 1. Lập chỉ mục (YC3) | `docker compose run --rm cbir build_index.py` | Trích 11 họ đặc trưng cho 529 ảnh, học từ điển ORB, **ghi đè** `food_features.db` và `output/features_v2.npz` | ~5–6 phút |
| 2. Đánh giá (YC4) | `docker compose run --rm cbir evaluate.py` | LOO, ablation, kiểm định chéo, kiểm thử ảnh biến đổi; ghi `output/*.csv`, `eval_report.json` và **ghi lại** bảng `search_config` | ~15–20 phút |
| 3. Hình minh họa | `docker compose run --rm cbir make_figures.py` | Sơ đồ khối, sơ đồ CSDL, 3 truy vấn minh họa, biểu đồ đánh giá → `output/figures/` | ~1 phút |
| 4. Báo cáo Word | `docker compose run --rm cbir make_report.py` | Sinh lại `Bao_cao_YC3_YC4_...docx` từ các kết quả trên | vài giây |

\* Đo trên CPU 12 luồng; Docker Desktop có thể chậm hơn tùy số CPU cấp cho máy ảo (Settings → Resources).

> **Lưu ý:**
> - Bước 4 cần `output/bo_sung.json` (mốc ngẫu nhiên, đánh giá khi bỏ ảnh WARN). Tệp này đã có sẵn; nếu chạy lại bước 1–2 thì các số trong đó có thể không còn khớp.
> - Nên sao lưu `cbir_system/food_features.db` trước khi chạy bước 1, vì bước này xóa và tạo lại CSDL.

Để điền tên thành viên lên trang bìa báo cáo, sửa danh sách `MEMBERS` ở đầu `cbir_system/build_report_content.py`, rồi chạy bước 4.

---

## 3. Chạy không dùng Docker

Cần Python ≥ 3.10.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd cbir_system
python search.py ../anh_truy_van/vi_du_food_452_moi.jpg --loai food_452
```

Lần chạy đầu, torchvision sẽ tải trọng số ResNet-50 (~100 MB) từ Internet.

---

## 4. Cấu trúc thư mục

```
.
├── docker-compose.yml, Dockerfile, requirements.txt, README.md
├── anh_truy_van/            ← đặt ảnh cần tìm vào đây
├── normalized/              ← 529 ảnh kho, 840 × 840 (Yêu cầu 1)
├── labels.csv, metadata.csv, mo_ta_mon_an.csv, quality.csv   ← nhãn & metadata (YC1)
├── features.npz, features_handcrafted.csv, ablation.csv …   ← đặc trưng & phân tích (YC2)
├── Bao_cao_*.docx           ← hai báo cáo
└── cbir_system/
    ├── features.py          ← chuẩn hóa ảnh, tách vùng món, 11 bộ trích đặc trưng
    ├── database.py          ← lược đồ & API CSDL SQLite
    ├── build_index.py       ← lập chỉ mục kho ảnh
    ├── engine.py            ← chuẩn hóa, khoảng cách, hợp nhất, xếp hạng
    ├── search.py            ← tìm top-5 cho một ảnh (dòng lệnh)
    ├── evaluate.py          ← đánh giá
    ├── make_figures.py, make_report.py, build_report_content.py   ← hình & báo cáo
    ├── food_features.db     ← CSDL đặc trưng (9 bảng)
    └── output/              ← kết quả: queries/, figures/, *.csv, *.json
```

Xem nhanh nội dung CSDL bằng bất kỳ công cụ SQLite nào (ví dụ DB Browser for SQLite), hoặc:

```bash
docker compose run --rm cbir -c "import sqlite3; c=sqlite3.connect('food_features.db'); print(c.execute('select ten_mon, nhom_mon, so_anh from dishes order by so_anh desc limit 5').fetchall())"
```

---

## 5. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `Không đọc được ảnh` | Kiểm tra đường dẫn: tính từ `cbir_system/`, ví dụ `../anh_truy_van/x.jpg` |
| Linux: tệp kết quả thuộc root hoặc lỗi quyền ghi | Chạy `export UID GID=$(id -g)` trước `docker compose run` |
| `build_index.py` bị dừng do thiếu RAM | Tăng bộ nhớ cho Docker Desktop, hoặc giảm số tiến trình: `build_index.py --workers 2` |
| Build image lỗi mạng khi tải PyTorch | Chạy lại `docker compose build` (các lớp đã tải được giữ lại) |

## 6. Giới hạn cần biết

- Nhãn món là dự đoán của CLIP, chưa được duyệt thủ công. 46 ảnh WARN vẫn nằm trong kho.
- Chất lượng tìm kiếm trên kho hiện tại: P@5 ≈ 0,154, HR@5 ≈ 45,8% (đánh giá leave-one-out theo nhãn món; mốc ngẫu nhiên P@5 ≈ 0,028). Chi tiết ở mục 2.3 báo cáo YC3–4.
- Hệ thống mới được kiểm thử bằng ảnh trong kho đã bị biến đổi, chưa kiểm thử với ảnh chụp hoàn toàn nằm ngoài kho.
