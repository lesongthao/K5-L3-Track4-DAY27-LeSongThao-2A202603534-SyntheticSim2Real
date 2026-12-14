# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603534
- **Họ và tên:** Lê Sông Thao
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall `night_rain` sẽ bị thổi phồng tăng ảo (`optimism_gap` dương lớn) vì các khung hình liền kề cùng một `scene_id` mang đặc trưng bối cảnh tĩnh giống nhau; mô hình chỉ cần ghi nhớ nền cảnh thay vì học đặc trưng người/xe đạp. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Cả Recall `night_rain` lẫn F1/Precision `day_clear` đều suy giảm hoặc biến động xấu vì nhãn ảo giác (thiếu vật, lệch hộp giới hạn mang đặc trưng ngược nhãn, vật ma không có nhãn thật) làm nhiễu nặng biên quyết định của bộ phân loại. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại chỉ nhân bản thông tin cũ từ tập cảnh gốc ít ỏi, không bổ sung đa dạng phân phối mới; cỡ mẫu hiệu dụng Kish (`ESS`) sẽ bị chặn trần nhỏ hơn rất nhiều so với số lượt danh nghĩa 360. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Targeted DR khớp thống kê của log đêm mưa thật chưa gán nhãn cho kết quả vượt trội hẳn, còn thêm nhiễu quá rộng (`wide_dr`) phá vỡ cấu trúc tín hiệu đặc trưng hữu ích khiến mô hình mất khả năng phân biệt vật thể. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` (do báo động giả tăng vọt làm sập Precision) cùng `day_clear_recall` trên tập kiểm định thật sẽ tụt vượt ngưỡng bảo vệ `max_day_drop`, cảnh báo mô hình đã quên phân phối ban ngày. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **96,67 %** (`0.966667`, F1 = `0.974790`), đêm mưa `night_rain` = **75,00 %** (`0.750000`, F1 = `0.743802`), `macro_recall` = **90,69 %** (`0.906944`).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **90,91 %** (`0.909091`), độ thổi phồng `optimism_gap` = **+15,91 điểm %** (`+0.159091`).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  1. `overall recall` trên `honest_split` đạt **92,16 %** (`0.921569`) vì `day_clear` chiếm 360/612 mẫu kiểm định (58,8 %), lấn át lát cắt hiếm `night_rain` (120 mẫu, recall chỉ `75,00 %`, precision `73,77 %`).
  2. Mỗi cảnh video dài 6 khung liền kề cùng chia sẻ vector bối cảnh tĩnh 10 chiều (`scene_bg`). Trên `leaky_split`, có **216/216 cảnh bị xẻ đôi**, dẫn tới **432/432 khung kiểm định (100 %)** bị rò rỉ sang tập huấn luyện (`leaked_val_ratio = 1.0`). Với riêng `night_rain`, do chỉ có 2 cảnh huấn luyện gốc nên mô hình dễ dàng học thuộc đặc trưng nền tĩnh của cảnh để đoán đúng trên các khung còn lại cùng cảnh, thổi phồng recall thêm `+15,91 điểm %` và che lấp hoàn toàn điểm mù thực tế.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | **640** mẫu | Nguồn AI sinh điều kiện cho lát cắt `night_rain`, tỷ lệ giữ sau toàn phễu lọc cứng là `52,19 %` (334/640). |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại **180** (60 thiếu vật + 60 lệch hộp + 60 vật ma) / Còn **460** (`71,88 %`) | Precision mẫu sạch trên tập kiểm tay = **100,00 %** (`1.0`, `kept_in_audit = 41`, `dirty_rejection_recall = 1.0`, `residual_noise_rate = 0.0`). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại **126** (**24** rò rỉ val + **102** trùng lặp) / Còn **334** (`kept_final = 334`) | Khử toàn bộ mẫu có độ tương đồng cosine `>= 0.95` với `real_val` (ngăn leak vào val) và khử tham lam cụm sinh lặp lại quanh 20 mẫu gốc; bước chọn ngân sách giữ **140** mẫu bất định cao nhất (cân bằng lớp). |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | `ESS` = **215,27** (`215.274021`) | So với số lượt danh nghĩa = **852,0** lượt (`ESS` giảm **74,73 %** so với `852` mẫu mới độc lập). Nguyên nhân: công thức Kish `(sum w_i)^2 / sum(w_i^2)` có mẫu số tăng theo bình phương trọng số (`15^2 = 225` cho mỗi khung `night_rain`), nên lặp lại các khung cũ không tạo thông tin độc lập mới mà chỉ làm phình phương sai mẫu số. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **19,69 %** (`0.196875`), khoảng cách chuẩn L2 `mean_l2_gap` = **8,637027** (sau khi `sanitize_sim_pool` loại 13/420 khung lỗi render: `9` non-finite `NaN/Inf` và `4` outlier vượt `|x| > 20`, giữ `407` mẫu).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: `night_rain` = **75,00 %**, `day_clear` = **96,67 %** (`day_clear_f1` = **97,48 %**), `macro_recall` = **90,69 %**.
  - `raw_sim`: `night_rain` = **65,00 %**, `day_clear` = **44,44 %** (`day_clear_f1` = **51,78 %**), `macro_recall` = **72,78 %**. *Nguyên nhân thất bại:* kênh đêm mưa của simulator phóng đại biên độ gấp nhiều lần kèm dịch tâm (`mean_l2_gap = 8,64`), kênh ban ngày bị co thang đo `0,35` kèm dịch tâm dương, đồng thời thiếu rớt tín hiệu `dropout_p ≈ 19,69 %`. Khi ghép trực tiếp với dữ liệu thật, bộ phân loại bị kéo lệch ngưỡng và đặt trọng số sai trên kênh ban ngày, làm sập `day_clear_f1` mất `45,70 điểm %`.
  - `wide_dr` (`dropout = 78 %`, `jitter = ±340 %`): `night_rain` = **81,67 %**, `day_clear` = **94,44 %** (`day_clear_f1` = **96,59 %**), `macro_recall` = **90,14 %**. Nhiễu nhân tạo quá rộng phá vỡ tỷ số tín hiệu trên nhiễu của đặc trưng vật thể, khiến model chỉ cải thiện được `+6,67 điểm %` so với `real_only`.
  - `targeted_dr`: `night_rain` = **96,67 %** (**+31,67 điểm %** so với `raw_sim`, **+21,67 điểm %** so với `real_only`), `day_clear` = **93,89 %** (`day_clear_f1` = **94,68 %**), `macro_recall` = **92,50 %** (cao nhất trong 4 cấu hình).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,30** (`30 %` ngân sách huấn luyện); các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`min_allowed_day_clear_f1 = 0,93479`, `max_day_drop = 4,0 %`): **0,45**, **0,65**, **0,85** (`day_clear_f1` tụt lần lượt còn `92,78 %`, `90,45 %`, `82,68 %`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,55** (`day_clear` FPR = **3,33 %** `<= 5,0 %`, `night_rain_f1` = **97,44 %**), sai số hiệu chuẩn `ECE` = **0,036005** (`3,60 %`).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json` & `candidate_v2.json`):
  - `v1` (`α = 0`): đêm mưa = **75,00 %**, F1 ban ngày = **97,48 %** (`0.974790`).
  - `real_oversample_15x`: đêm mưa = **85,00 %**, F1 ban ngày = **95,77 %** (`0.957746`).
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **63,33 %** (`0.633333`), F1 ban ngày = **70,52 %** (`0.705202`) — tồi tệ hơn cả không dùng dữ liệu tổng hợp do lẫn 180 mẫu ảo giác ngược nhãn và 407 mẫu sim chưa hiệu chỉnh thang đo.
  - `det-v2` đã lọc + Targeted DR tại `α* = 0,30`: tại ngưỡng mặc định `0,50` của đường quét trộn đạt đêm mưa = **95,00 %**, F1 ban ngày = **95,26 %** (`day_clear_recall = 95,00 %`); tại ngưỡng hiệu chuẩn `0,55` đạt `night_rain` **Recall = 95,00 %**, **Precision = 100,00 %**, **F1 = 97,44 %**, đồng thời giữ `day_clear` **F1 = 94,02 %** (Precision `96,49 %`, Recall `91,67 %`).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì tập này chứa `80 %` mẫu tổng hợp (cùng phân phối với phần vừa đưa vào huấn luyện). Khi tăng `α` lên `0,45–0,85`, `corrupted_synth_test_recall` giữ ở mức rất cao (**97,02 %** ở `α=0,45`, **95,24 %** ở `α=0,85`), tạo ảo giác rằng trộn càng nhiều càng tốt, trong khi trên dữ liệu thật `day_clear_f1` đã sập xuống **82,68 %** (`day_clear_recall` còn `82,22 %`) do quên nhóm cũ (*catastrophic forgetting*). Giữ ràng buộc bảo vệ trên `day_clear_f1` và `day_clear_recall` của tập kiểm định thật sạch chặn đứng quyết định phát hành lỗi này.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - **`B1` (`starter/audit.py` · `optimism_gap`):** Trừ ngược `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`, đảo dấu độ thổi phồng thành âm (`-0,159`) khiến kiểm toán hiểu nhầm rằng chia sai theo khung làm khó mô hình hơn.
  - **`B2` (`starter/label_trust.py` · `box_area`):** Nhân trực tiếp `(x2 - x1) * (y2 - y1)` không chặn dưới `0.0`. Khi hộp rỗng `[-1, -1, -1, -1]` hoặc hộp lật ngược `x2 < x1, y2 < y1` đi vào, tích hai số âm cho ra diện tích dương giả, khiến `box_iou` và `filter_label_trust` bỏ sót mẫu thiếu vật/hộp giao rỗng.
  - **`B3` (`starter/sim_adapt.py` · `channel_mean_std`):** Tính `X.mean()` và `X.std()` gộp chung toàn ma trận thay vì theo từng kênh (`axis=0`), phá hủy hoàn toàn bước chuẩn hóa kênh `(S - sim_mean) / sim_std` trong `apply_targeted_dr`.
  - **`B4` (`starter/mixing.py` · `expected_calibration_error`):** Lấy trung bình cộng đều qua các bin có mẫu thay vì nhân trọng số `n_b / N`. Một bin thưa chỉ có 1 mẫu lệch lớn sẽ bị thổi phồng ngang hàng bin chứa 90 % dữ liệu, làm sai lệch hoàn toàn đánh giá hiệu chuẩn mô hình.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dựa trên số đo từ dữ liệu `MSHV 2A202603534`):
  1. **Dự đoán 1 (Đúng):** `night_rain` trên `leaky_split` tăng ảo lên `90,91 %` so với `75,00 %` trên `honest_split` (`optimism_gap = +15,91 điểm %`), do 100 % khung val nằm trùng trong 216 cảnh bị chia đôi.
  2. **Dự đoán 2 (Đúng):** Trộn bừa ở `α = 0,30` làm cả `night_rain` (`75,00 % → 63,33 %`) lẫn `day_clear_f1` (`97,48 % → 70,52 %`) sụt mạnh do 180 mẫu ảo giác ngược nhãn và `raw_sim` lệch thang đo/tâm kéo lệch biên quyết định.
  3. **Dự đoán 3 (Đúng):** Oversample ×15 đạt `852` lượt danh nghĩa nhưng `ESS` chỉ còn `215,27` (giảm `74,73 %`), đồng thời trên thực nghiệm recall `night_rain` chỉ lên `85,00 %` — kém xa mức `95,00 %` của dữ liệu tổng hợp đã lọc ở cùng ngân sách.
  4. **Dự đoán 4 (Đúng):** `targeted_dr` đạt `night_rain_recall = 96,67 %` và `macro_recall = 92,50 %`, vượt `wide_dr` (`81,67 %` / `90,14 %`) nhờ giữ đúng phân phối hoạt động và tỷ lệ rớt tín hiệu `19,69 %` của log thật.
  5. **Dự đoán 5 (Đúng, làm rõ thêm chi tiết):** Ở `α = 0,85`, `day_clear_f1` sập xuống `82,68 %` (mất `14,80 điểm %` so với mốc `97,48 %`), và ngay từ `α = 0,45` (`day_clear_f1 = 92,78 %`) ngưỡng bảo vệ `4,0 %` đã phát cảnh báo loại bỏ. Điểm chi tiết thêm so với dự đoán là tập test lẫn ảnh sinh `corrupted_synth_test_recall` vẫn giữ `95,24 %` tại `α = 0,85`, nên bắt buộc chỉ đánh giá phát hành trên lát cắt `day_clear` và `night_rain` của tập thật sạch.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. Đưa tệp `results/candidate_v2.json` (`w`, `b`, `threshold = 0,55`) vào bộ kiểm thử vòng kín (*closed-loop*) trên các cảnh ban đêm mưa có tốc độ robot và khoảng cách phanh thực tế để kiểm chứng tỷ lệ va chạm/bỏ sót (*miss rate* trên người đi bộ) và số lần phanh giả ban ngày (`FPR <= 3,33 %`).
  2. Bổ sung kiểm thử độ ổn định theo nhiễu cảm biến (*sensor dropout sweep* từ 10 % đến 35 %) và kiểm tra hiệu chuẩn `ECE` trên log thu thập tuần mới nhất trước khi mở rộng triển khai ngoài khuôn viên trường.
