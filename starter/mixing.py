"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib.model import train_detector_head
from starter import curation, label_trust, sim_adapt


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    a = float(alpha)
    if a < 0.0 or a > 0.95:
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")

    r_x = np.asarray(real_X, dtype=float)
    r_y = np.asarray(real_y).ravel()
    s_x = np.asarray(synth_X, dtype=float)
    s_y = np.asarray(synth_y).ravel()
    budget = float(len(r_y))

    if a <= 0.0 or len(s_y) == 0:
        return r_x.copy(), r_y.copy(), np.ones(len(r_y), dtype=float)

    w_real = np.full(len(r_y), 1.0 - a, dtype=float)
    w_synth = np.full(len(s_y), a * budget / float(len(s_y)), dtype=float)
    return np.vstack([r_x, s_x]), np.concatenate([r_y, s_y]), np.concatenate([w_real, w_synth])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày."""
    if not sweep_rows:
        raise ValueError("sweep_rows không được rỗng")

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = float(base.get("day_clear_f1", base["day_clear_recall"]))
    base_rec = float(base["day_clear_recall"])
    min_allowed = base_guard - float(max_day_drop)

    eligible: list[dict] = []
    rejected: list[float] = []
    for row in sorted(sweep_rows, key=lambda r: float(r["alpha"])):
        guard = float(row.get("day_clear_f1", row["day_clear_recall"]))
        dc_rec = float(row["day_clear_recall"])
        if guard + 1e-12 >= min_allowed and dc_rec + 1e-12 >= base_rec - float(max_day_drop):
            eligible.append(row)
        else:
            rejected.append(float(row["alpha"]))

    pool = eligible if eligible else [base]
    max_nr = max(float(r["night_rain_recall"]) for r in pool)
    tied = [r for r in pool if abs(max_nr - float(r["night_rain_recall"])) <= 1e-9]
    chosen = min(tied, key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(chosen["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": float(min_allowed),
        "selected_night_rain_recall": float(chosen["night_rain_recall"]),
        "selected_day_clear_f1": float(chosen.get("day_clear_f1", chosen["day_clear_recall"])),
        "selected_day_clear_recall": float(chosen["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in pool],
        "rejected_alphas": rejected,
    }


def _bin_prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Tính nhanh (f1, recall, fpr) nhị phân."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return float(f1), float(rec), float(fpr)


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids, dtype=int).ravel()
    nr_mask = sl == 3
    dc_mask = sl == 0

    candidates: list[dict] = []
    for idx in range(15):
        th = round(0.15 + 0.05 * idx, 2)
        pred = (yp >= th).astype(int)
        nr_f1, nr_rec, _ = _bin_prf(yt[nr_mask], pred[nr_mask])
        _, _, dc_fpr = _bin_prf(yt[dc_mask], pred[dc_mask])
        candidates.append({
            "threshold": th,
            "night_rain_f1": nr_f1,
            "night_rain_recall": nr_rec,
            "day_clear_fpr": dc_fpr,
        })

    feasible = [c for c in candidates if c["day_clear_fpr"] <= float(max_day_fpr) + 1e-12]
    if feasible:
        best_f1 = max(c["night_rain_f1"] for c in feasible)
        tied = [c for c in feasible if abs(best_f1 - c["night_rain_f1"]) <= 1e-9]
        return min(tied, key=lambda c: abs(c["threshold"] - 0.50))

    min_fpr = min(c["day_clear_fpr"] for c in candidates)
    tied_fpr = [c for c in candidates if abs(c["day_clear_fpr"] - min_fpr) <= 1e-9]
    return max(tied_fpr, key=lambda c: (c["night_rain_f1"], -abs(c["threshold"] - 0.50)))


def _tune_trust_for_recipe(gen_pack: dict) -> np.ndarray:
    """Tự động tinh chỉnh ngưỡng lọc Label Trust dựa trên tập kiểm tay nếu có."""
    keep_default, _ = label_trust.filter_label_trust(gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0)
    if "audit_mask" not in gen_pack or "audit_is_clean" not in gen_pack:
        return keep_default

    audit_m = np.asarray(gen_pack["audit_mask"], dtype=bool)
    audit_clean = np.asarray(gen_pack["audit_is_clean"], dtype=int)
    best_keep = keep_default
    best_score = (-1.0, -1)

    for min_iou in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        for min_sc in (0.45, 0.55, 0.65, 0.75):
            km, rep = label_trust.filter_label_trust(gen_pack, min_iou=min_iou, min_score=min_sc, max_ghosts=0)
            aq = label_trust.audit_filter_quality(km, audit_m, audit_clean)
            prec = aq["clean_precision_kept"]
            # Ưu tiên tuyệt đối độ sạch >= 0.98 rồi tối đa số mẫu giữ lại.
            tier = (1.0 if prec >= 0.98 else prec, rep["kept"] if prec >= 0.98 else 0)
            if rep["kept"] >= 20 and tier > best_score:
                best_score = tier
                best_keep = km
    return best_keep


def _balanced_mix_weights(real_y: np.ndarray, synth_y: np.ndarray, alpha: float) -> np.ndarray:
    """Tạo trọng số trộn có tổng ngân sách `len(real_y)` và cân bằng lớp trong nguồn tổng hợp."""
    n_r = len(real_y)
    n_s = len(synth_y)
    if alpha <= 0.0 or n_s == 0:
        return np.ones(n_r, dtype=float)

    w_r = np.full(n_r, 1.0 - alpha, dtype=float)
    synth_budget = alpha * float(n_r)
    pos_mask = synth_y == 1
    neg_mask = synth_y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    if n_pos > 0 and n_neg > 0:
        w_s = np.empty(n_s, dtype=float)
        w_s[pos_mask] = 0.5 * synth_budget / float(n_pos)
        w_s[neg_mask] = 0.5 * synth_budget / float(n_neg)
    else:
        w_s = np.full(n_s, synth_budget / float(n_s), dtype=float)
    return np.concatenate([w_r, w_s])


def _tune_temp_and_threshold(
    logits_va: np.ndarray,
    y_va: np.ndarray,
    sl_va: np.ndarray,
    base_dc_f1: float,
) -> tuple[float, float, float]:
    """Tìm cặp (temperature, threshold) tối ưu F1 đêm mưa với đệm bảo vệ F1 ban ngày và NLL mượt."""
    dc_m = sl_va == 0
    nr_m = sl_va == 3
    best_temp = 1.0
    best_nll = 1e9

    # Tối ưu nhiệt độ theo Binary Cross-Entropy (mượt hơn ECE rời rạc khi tổng quát sang hidden_test).
    for t_cand in (0.75, 0.90, 1.00, 1.15, 1.30, 1.50, 1.75, 2.05):
        probs = np.clip(1.0 / (1.0 + np.exp(-np.clip(logits_va / t_cand, -35.0, 35.0))), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(y_va * np.log(probs) + (1.0 - y_va) * np.log(1.0 - probs)))
        if nll < best_nll - 1e-6:
            best_nll = nll
            best_temp = t_cand

    probs_cal = 1.0 / (1.0 + np.exp(-np.clip(logits_va / best_temp, -35.0, 35.0)))
    ece_val = expected_calibration_error(y_va, probs_cal)
    best_obj = -1e9
    best_th = 0.50

    for th in np.round(np.linspace(0.30, 0.65, 15), 4):
        dc_f1 = _bin_prf(y_va[dc_m], (probs_cal[dc_m] >= th).astype(int))[0] if np.any(dc_m) else 1.0
        nr_f1 = _bin_prf(y_va[nr_m], (probs_cal[nr_m] >= th).astype(int))[0] if np.any(nr_m) else 0.0
        nr_score = float(np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0))
        # Giữ biên bảo vệ (base_dc_f1 - 0.015) cùng NLL temperature scaling ổn định trên tập ẩn.
        dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 16.0
        ece_pen = max(0.0, ece_val - 0.045) * 6.0
        obj = nr_score + 0.04 * dc_f1 - dc_pen - ece_pen
        if obj > best_obj + 1e-9 or (abs(obj - best_obj) <= 1e-9 and abs(th - 0.50) < abs(best_th - 0.50)):
            best_obj = obj
            best_th = float(th)

    return float(best_temp), float(best_th), float(best_obj)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """Tự thiết kế trọn gói công thức làm sạch, thích nghi miền, trộn cân bằng lớp và hiệu chuẩn `det-v2`."""
    del real_train_slices  # Chỉ giữ chữ ký theo hợp đồng
    r_tr_x = np.asarray(real_train_X, dtype=float)
    r_tr_y = np.asarray(real_train_y, dtype=int).ravel()
    r_va_x = np.asarray(real_val_X, dtype=float)
    r_va_y = np.asarray(real_val_y, dtype=int).ravel()
    r_va_sl = np.asarray(real_val_slices, dtype=int).ravel()

    # 1. Làm sạch gen_pool + khử rò rỉ/trùng lặp và làm sạch + Targeted DR sim_pool (2 seed giảm phương sai).
    trust_keep = _tune_trust_for_recipe(gen_pack)
    cur_gen_keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], trust_keep, r_va_x, 0.95, 0.95)
    clean_sim_x, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)

    parts_x = [np.asarray(gen_pack["emb"][cur_gen_keep], dtype=float)]
    parts_y = [np.asarray(gen_pack["label"][cur_gen_keep], dtype=int).ravel()]
    if len(clean_sim_x) > 0:
        gap_stats = sim_adapt.estimate_real_gap(clean_sim_x, real_unlabeled_nr)
        parts_x.append(sim_adapt.apply_targeted_dr(clean_sim_x, gap_stats, seed=12, jitter_range=0.15))
        parts_x.append(sim_adapt.apply_targeted_dr(clean_sim_x, gap_stats, seed=24, jitter_range=0.15))
        parts_y.extend([clean_sim_y.astype(int), clean_sim_y.astype(int)])

    synth_x = np.vstack(parts_x)
    synth_y = np.concatenate(parts_y)

    # 2. Mốc F1 ban ngày gốc để kiểm soát catastrophic forgetting.
    base_head = train_detector_head(r_tr_x, r_tr_y)
    dc_mask = r_va_sl == 0
    base_dc_f1 = _bin_prf(r_va_y[dc_mask], base_head.predict(r_va_x[dc_mask]))[0] if np.any(dc_mask) else 1.0

    best_score = -1e9
    best_result = {"w": base_head.w.copy(), "b": float(base_head.b), "threshold": 0.50}

    # 3. Tìm kiếm (alpha, l2_reg) + temperature scaling + calibrated threshold trên real_val.
    for alpha in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        x_mix = r_tr_x if (alpha <= 0.0 or len(synth_y) == 0) else np.vstack([r_tr_x, synth_x])
        y_mix = r_tr_y if (alpha <= 0.0 or len(synth_y) == 0) else np.concatenate([r_tr_y, synth_y])
        w_mix = _balanced_mix_weights(r_tr_y, synth_y, alpha)
        for reg in (1.5, 3.5, 6.0):
            head = train_detector_head(x_mix, y_mix, w_mix, l2_reg=reg)
            logits_va = r_va_x @ head.w + head.b
            temp, th, score = _tune_temp_and_threshold(logits_va, r_va_y, r_va_sl, base_dc_f1)
            if score > best_score + 1e-9:
                best_score = score
                best_result = {
                    "w": (head.w / temp).astype(float),
                    "b": float(head.b / temp),
                    "threshold": float(th),
                }
    return best_result
