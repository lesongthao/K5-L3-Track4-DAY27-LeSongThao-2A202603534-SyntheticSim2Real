# Phần mở rộng (Stretch · ST1 & ST2) · Lab Day 27

- **MSHV:** 2A202603534
- **Họ và tên:** Lê Sông Thao

---

## ST1 · Hiệu chỉnh ngưỡng lọc Label Trust từ 60 mẫu kiểm tay (`stretch/tune_trust.py`)

### 1. Thiết lập thí nghiệm
- Quét lưới 110 cấu hình ngưỡng: `min_iou` trong `[0,40 .. 0,85]` (bước `0,05`) và `min_score` trong `[0,35 .. 0,85]` (bước `0,05`), giữ cố định `max_ghosts = 0`.
- Điều kiện chọn ngưỡng: `clean_precision_kept >= 0,98` trên 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`) và giữ lại được nhiều mẫu nhất (ưu tiên gần cặp mặc định `(0,60, 0,55)` khi hoà).

### 2. Kết quả trên dữ liệu `MSHV 2A202603534` (`stretch/st1_results.json`)

| Cấu hình | `kept_after_trust` | `kept_after_dedup` | `clean_precision_kept` | `dirty_rejection_recall` | `α*` | `night_rain` Recall (`th=0,5`) | `night_rain` Recall (`cal_th=0,55`) | `day_clear` F1 (`cal_th=0,55`) |
|---|---|---|---|---|---|---|---|---|
| Mặc định `(0,60, 0,55)` | 460 | 334 | 1,00 | 1,00 | 0,30 | 95,00 % | 95,00 % | 94,02 % |
| Tự hiệu chỉnh `(0,60, 0,55)` | 460 | 334 | 1,00 | 1,00 | 0,30 | 95,00 % | 95,00 % | 94,02 % |

- **Phân tích kết quả:** Cả 110/110 tổ hợp trong lưới quét đều đạt `clean_precision_kept = 1,00` và giữ đúng 460/640 mẫu (41/60 mẫu giữ lại trong tập kiểm tay đều sạch 100 %). Nguyên nhân nằm ở cấu trúc phân tách rõ giữa mẫu sạch (độ lệch jitter nhỏ `std = 3,5 px`, `verifier_score` trong `[0,72, 0,98]`) và mẫu ảo giác (thiếu vật có `verifier_boxes = -1` và `score <= 0,35`; lệch hộp bị dịch `68–135 px` làm IoU rơi sâu dưới ngưỡng lưới). Do vậy cặp mặc định `(0,60, 0,55)` đã tối ưu trên phân phối dữ liệu này (`Δ kept = 0`, `Δ night_rain Recall = 0,0 điểm %`), đồng thời hàm tự hiệu chỉnh `_tune_trust_for_recipe` đã được tích hợp trực tiếp vào `build_v2_recipe` để tự thích nghi khi gặp gói dữ liệu ẩn có ranh giới nhiễu sát nhau hơn.

---

## ST2 · Tuyển chọn mẫu khó gần biên quyết định (`stretch/hard_mining.py`)

### 1. Thiết lập thí nghiệm
- Nguồn dữ liệu đầu vào: toàn bộ **741** mẫu tổng hợp đã qua phễu làm sạch CP2–CP4 (`334` mẫu `gen_curated` + `407` mẫu `sim_targeted`).
- Dùng bộ phân loại `det-v1` (huấn luyện trên `real_train`) chấm điểm bất định `|p - 0,5|` trên 741 mẫu.
- Chọn **370 mẫu (50 %)** có `|p - 0,5|` nhỏ nhất (giá trị trung bình `|p - 0,5| = 0,1548` so với `0,2839` của toàn bộ 741 mẫu), đối chứng với chọn ngẫu nhiên 370 mẫu (trung bình và độ lệch chuẩn trên 5 seed `101..105`) và toàn bộ 741 mẫu ở cùng ngân sách `B = 684`.

### 2. Đường cong trộn theo tỷ lệ `α` (`stretch/st2_results.json` & `stretch/fig_st2_hard_mining.png`)

| `α` | Hard-mining 50 % (`NR Recall` / `DC F1`) | Ngẫu nhiên 50 % TB 5 seed (`NR Recall` ± std / `DC F1`) | Toàn bộ 100 % (`NR Recall` / `DC F1`) |
|---|---|---|---|
| `0,00` | 75,00 % / 97,48 % | 75,00 % ± 0,00 % / 97,48 % | 75,00 % / 97,48 % |
| `0,10` | 85,00 % / 96,05 % | 85,67 % ± 0,82 % / 95,96 % | 85,00 % / 96,07 % |
| `0,20` | 88,33 % / 96,07 % | 91,67 % ± 2,11 % / 95,74 % | 91,67 % / 95,53 % |
| `0,30` | 93,33 % / 95,51 % | 95,67 % ± 0,82 % / 94,53 % | 95,00 % / 95,26 % |
| `0,45` | **95,00 %** / **95,24 %** *(Đạt bảo vệ)* | 96,67 % ± 0,00 % / 92,75 % *(Bị loại)* | 96,67 % / 92,78 % *(Bị loại)* |
| `0,65` | 96,67 % / 93,04 % *(Bị loại)* | 98,00 % ± 0,67 % / 90,00 % *(Bị loại)* | 98,33 % / 90,45 % *(Bị loại)* |
| `0,85` | **100,00 %** / **89,01 %** | 98,33 % ± 0,00 % / 83,60 % | 98,33 % / 82,68 % |

### 3. Nhận xét kỹ thuật
- **Tiết kiệm 50 % dung lượng mẫu tổng hợp mà vẫn đạt đỉnh `night_rain Recall = 95,00 %`:** Tại `α* = 0,45`, nhóm `Hard-mining 50 %` (370 mẫu) đạt `night_rain Recall = 95,00 %` và giữ vững `day_clear F1 = 95,24 %` (cao hơn mốc tối thiểu cho phép `93,48 %` tới `+1,76 điểm %`), sánh ngang kết quả của toàn bộ 741 mẫu ở `α* = 0,30` (`95,00 %` / `95,26 %`).
- **Chống quên nhóm cũ rõ rệt ở `α` lớn:** Khi đẩy `α >= 0,45`, cả `Ngẫu nhiên 50 %` lẫn `Toàn bộ 100 %` đều vi phạm ngưỡng bảo vệ `day_clear F1` ngay từ `α = 0,45`, và tại `α = 0,85` sập xuống lần lượt `83,60 %` và `82,68 %`. Trong khi đó `Hard-mining 50 %` giữ `day_clear F1 = 89,01 %` (ít tụt hơn `+5,41 điểm %` so với chọn ngẫu nhiên) và đạt `night_rain Recall = 100,00 %`.
- **Cơ chế:** Loại bỏ 50 % mẫu đã quá chắc chắn dưới `det-v1` (nằm xa biên quyết định) giúp cắt giảm lượng nhiễu nhẹ cài trên kênh ban ngày trong nguồn tổng hợp, chỉ tập trung ngân sách vào các mẫu giàu thông tin sát ranh giới phân loại ca hiếm.
