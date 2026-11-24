# Tóm tắt kết quả pipeline

- Ảnh đầu vào: 529 · đạt chuẩn & giữ lại: 529 · nguồn nhãn: CLIP (chưa duyệt)
- Trạng thái kiểm tra: {'OK': 483, 'WARN': 46}
- Số món: 89 · đồ đựng: {'bat': 372, 'dia': 157}
- Đặc trưng: A1_hsv_hist (256 chiều), A2_color_moments (9 chiều), A3_dominant_colors (20 chiều), A4_ring_hist (192 chiều), B1_glcm (8 chiều), B2_lbp (28 chiều), B3_gabor (48 chiều), C1_edge_orient (18 chiều), C2_shape (12 chiều), D1_orb_bovw (200 chiều), E1_resnet50 (2048 chiều)

## Đặc điểm từng món
| ten_mon             |   so_anh | nhom        | do_dung   | mau_chu_dao   | mau_phu     |   do_sang |   bao_hoa |   mat_do_canh |   do_min_glcm |   phu_dia |
|:--------------------|---------:|:------------|:----------|:--------------|:------------|----------:|----------:|--------------:|--------------:|----------:|
| ca_kho_to           |       41 | thit        | bat       | cam           | nâu         |   143.746 |   166.305 |         0.133 |         0.523 |     0.564 |
| chao                |       32 | mon_nuoc    | bat       | cam           | cam         |   152.294 |   126.974 |         0.102 |         0.609 |     0.543 |
| hu_tieu             |       31 | mon_nuoc    | bat       | vàng          | vàng        |   140.887 |   139.642 |         0.136 |         0.564 |     0.573 |
| bun_cha             |       28 | com         | bat       | vàng          | vàng        |   145.37  |   146.783 |         0.153 |         0.507 |     0.546 |
| chicken_curry       |       20 | thit        | bat       | nâu           | cam         |   150.59  |   165.031 |         0.123 |         0.573 |     0.533 |
| pad_thai            |       19 | com         | dia       | cam           | cam         |   177.264 |   173.884 |         0.142 |         0.517 |     0.446 |
| canh_chua           |       19 | mon_nuoc    | bat       | vàng          | nâu         |   138.758 |   159.564 |         0.096 |         0.611 |     0.496 |
| bun_rieu            |       17 | mon_nuoc    | bat       | cam           | cam         |   166.369 |   156.398 |         0.13  |         0.53  |     0.505 |
| ramen               |       15 | mon_nuoc    | bat       | vàng          | vàng        |   167.468 |   143.595 |         0.135 |         0.564 |     0.489 |
| com_tam             |       15 | com         | bat       | đen/rất tối   | đen/rất tối |   123.377 |   149.16  |         0.137 |         0.508 |     0.336 |
| xoi                 |       13 | com         | bat       | vàng          | vàng        |   177.805 |   140.418 |         0.113 |         0.605 |     0.589 |
| bun_bo_hue          |       12 | mon_nuoc    | bat       | cam           | nâu         |   141.989 |   148.678 |         0.141 |         0.522 |     0.56  |
| seaweed_salad       |       11 | salad_rau   | bat       | xanh lá       | xanh lá     |    99.117 |   158.579 |         0.162 |         0.461 |     0.45  |
| huevos_rancheros    |       11 | mon_trung   | dia       | trắng/kem     | cam         |   133.91  |   146.574 |         0.126 |         0.584 |     0.47  |
| bibimbap            |       10 | com         | bat       | nâu           | vàng        |   162.156 |   142.912 |         0.142 |         0.55  |     0.446 |
| mi_quang            |        9 | mon_nuoc    | bat       | cam           | cam         |   161.6   |   177.679 |         0.157 |         0.554 |     0.684 |
| goi_salad           |        8 | salad_rau   | bat       | xanh lá       | xanh lá     |   158.751 |   158.761 |         0.155 |         0.528 |     0.68  |
| fried_rice          |        8 | com         | bat       | cam           | cam         |   156.777 |   172.535 |         0.167 |         0.507 |     0.572 |
| cheese_plate        |        8 | trang_mieng | bat       | cam           | cam         |   145.775 |   136.252 |         0.078 |         0.661 |     0.406 |
| ceviche             |        7 | hai_san     | bat       | nâu           | cam         |   140.729 |   164.174 |         0.12  |         0.604 |     0.282 |
| oysters             |        7 | hai_san     | bat       | cam           | vàng        |   132.464 |    87.199 |         0.145 |         0.54  |     0.391 |
| steak               |        6 | thit        | bat       | cam           | nâu         |   137.489 |   158.838 |         0.153 |         0.518 |     0.442 |
| falafel             |        6 | thit        | bat       | cam           | nâu         |   154.165 |   130.727 |         0.146 |         0.511 |     0.361 |
| spaghetti_bolognese |        6 | mi_mi_y_kho | bat       | nâu           | cam         |   145.022 |   183.696 |         0.175 |         0.472 |     0.376 |
| pork_chop           |        6 | thit        | dia       | nâu           | nâu         |   132.052 |   131.798 |         0.127 |         0.576 |     0.408 |

## Đánh giá tìm kiếm (chance ≈ 0.045)
|                       |    P5 |   P10 |   mAP |   kNN_acc |   trong/giua |
|:----------------------|------:|------:|------:|----------:|-------------:|
| A1_hsv_hist           | 0.104 | 0.092 | 0.094 |     0.154 |        0.931 |
| A2_color_moments      | 0.08  | 0.073 | 0.081 |     0.104 |        0.944 |
| A3_dominant_colors    | 0.07  | 0.063 | 0.074 |     0.085 |        0.973 |
| A4_ring_hist          | 0.098 | 0.086 | 0.089 |     0.129 |        0.919 |
| B1_glcm               | 0.076 | 0.071 | 0.078 |     0.104 |        0.887 |
| B2_lbp                | 0.076 | 0.07  | 0.071 |     0.077 |        0.973 |
| B3_gabor              | 0.066 | 0.067 | 0.072 |     0.09  |        0.924 |
| C1_edge_orient        | 0.049 | 0.051 | 0.063 |     0.067 |        0.961 |
| C2_shape              | 0.06  | 0.057 | 0.068 |     0.075 |        0.949 |
| D1_orb_bovw           | 0.064 | 0.06  | 0.069 |     0.102 |        0.974 |
| E1_resnet50           | 0.174 | 0.155 | 0.153 |     0.234 |        0.859 |
| A_mau                 | 0.095 | 0.086 | 0.09  |     0.114 |        0.942 |
| B_ket_cau             | 0.076 | 0.071 | 0.076 |     0.114 |        0.932 |
| C_hinh_dang           | 0.061 | 0.058 | 0.065 |     0.067 |        0.956 |
| D_cuc_bo              | 0.064 | 0.06  | 0.069 |     0.102 |        0.974 |
| E_cnn                 | 0.174 | 0.155 | 0.153 |     0.234 |        0.859 |
| A+B                   | 0.099 | 0.089 | 0.088 |     0.147 |        0.936 |
| A+B+C                 | 0.095 | 0.082 | 0.081 |     0.124 |        0.944 |
| A+B+C+D (đều)         | 0.1   | 0.088 | 0.081 |     0.124 |        0.951 |
| A+B+C+D (có trọng số) | 0.105 | 0.09  | 0.086 |     0.132 |        0.948 |
| A–D + E               | 0.157 | 0.134 | 0.128 |     0.216 |        0.907 |

## Giá trị thông tin theo đặc trưng con
|    |   so_chieu |   fisher_TB |   fisher_max |   MI_TB |   mAP |   trong/giua |
|:---|-----------:|------------:|-------------:|--------:|------:|-------------:|
| A1 |        256 |       0.136 |        0.455 |   0.033 | 0.094 |        0.931 |
| A2 |          9 |       0.183 |        0.33  |   0.065 | 0.081 |        0.944 |
| A3 |         20 |       0.145 |        0.361 |   0.06  | 0.074 |        0.973 |
| A4 |        192 |       0.14  |        0.439 |   0.039 | 0.089 |        0.919 |
| B1 |          8 |       0.318 |        0.396 |   0.113 | 0.078 |        0.887 |
| B2 |         28 |       0.143 |        0.246 |   0.056 | 0.071 |        0.973 |
| B3 |         48 |       0.216 |        0.31  |   0.059 | 0.072 |        0.924 |
| C1 |         18 |       0.095 |        0.151 |   0.02  | 0.063 |        0.961 |
| C2 |         12 |       0.124 |        0.2   |   0.04  | 0.068 |        0.949 |
| D1 |        200 |       0.102 |        0.188 |   0.027 | 0.069 |        0.974 |

## Top 15 chiều đặc trưng (Fisher)
|                   |   fisher |
|:------------------|---------:|
| A1_H0_S0_V1       |    0.455 |
| A1_H5_S3_V0       |    0.448 |
| A1_H4_S2_V0       |    0.442 |
| A1_H15_S2_V2      |    0.44  |
| A4_vong2_H2_S3_V0 |    0.439 |
| B1_homogeneity_d3 |    0.396 |
| A1_H2_S0_V1       |    0.394 |
| A1_H15_S3_V2      |    0.388 |
| A4_vong1_H2_S3_V0 |    0.382 |
| A4_vong3_H2_S2_V0 |    0.374 |
| A3_mau1_a         |    0.361 |
| B1_energy_d3      |    0.347 |
| A1_H1_S0_V1       |    0.339 |
| B1_homogeneity_d1 |    0.337 |
| A2_mean_H         |    0.33  |

## Các file kết quả
- `normalized/`: ảnh đã chuẩn hóa bố cục
- `quality.csv`, `labels.csv`, `metadata.csv`
- `features.npz`, `features_handcrafted.csv`, `food_cbir.db` (SQLite: bảng images, features)
- `ablation.csv`, `feature_information*.csv`, `mo_ta_mon_an.csv`
- `figures/`: hình cho báo cáo