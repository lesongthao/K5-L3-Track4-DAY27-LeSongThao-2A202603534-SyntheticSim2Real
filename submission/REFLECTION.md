# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Trợ lý AI Antigravity (mô hình Gemini).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Rà soát hợp đồng giao diện (`CONTRACTS.md`), gợi ý cài đặt các phép toán vector hoá NumPy cho `box_iou`, `cosine_sim_matrix`, `apply_targeted_dr`, và hỗ trợ viết các script thực nghiệm phụ trợ (`stretch/tune_trust.py`, `stretch/hard_mining.py`) cùng kiểm tra độ bền của `build_v2_recipe`.

## 2. Kiểm chứng độc lập

- Tự kiểm chứng toàn bộ hàm cốt lõi và 4 lỗi `B1–B4` bằng bộ kiểm thử công khai `python run.py test` (25/25 đạt), bộ chấm thử trên hai fixture công khai P1/P2 `python evaluate.py` (70,0/70,0 điểm) và xác thực ràng buộc toàn vẹn `FROZEN.sha256` qua `python run.py submit-check`.
- Ngoài bài test có sẵn, đã viết kịch bản stress-test tách biệt tập kiểm tra ẩn (`hidden_test`) với 5 tình huống khắc nghiệt (tỷ lệ ảo giác 55 %, dịch thang đo `sim_exaggerate = 6,5`, `dropout_p = 0,40`, tín hiệu yếu, lệch lớp 85/15). Kết quả thực nghiệm phát hiện phiên bản `build_v2_recipe` ban đầu tuy đạt 100 % trên `P1/P2` (chấm trực tiếp trên `real_val`) nhưng bị tụt `day_clear_f1` từ `0,965` xuống `0,907` trên `hidden_test` ở ca `sim_exaggerate = 6,5` do dùng nhiệt độ tối ưu theo histogram `ECE` rời rạc và ngưỡng nới lỏng trên `real_val`. Sau khi đổi sang tối ưu nhiệt độ theo log-loss (NLL) mượt và thu hẹp vùng quét ngưỡng an toàn quanh `0,50`, điểm mô phỏng trên ca `sim_exaggerate = 6,5` tăng từ `60,0 %` lên `79,2 %` trong khi vẫn giữ trọn vẹn `70,0/70,0` trên P1/P2.
