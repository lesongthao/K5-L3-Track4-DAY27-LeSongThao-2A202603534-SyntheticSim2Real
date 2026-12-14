"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math
import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    a = np.asarray(A, dtype=float)
    b = np.asarray(B, dtype=float)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=float)

    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a_norm @ b_norm.T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    emb_arr = np.asarray(embs, dtype=float)
    cand = np.asarray(candidate_mask, dtype=bool).ravel()
    val_arr = np.asarray(val_embs, dtype=float)
    cand_idx = np.where(cand)[0]
    candidates_in = int(len(cand_idx))

    dropped_val_leak = 0
    if candidates_in > 0 and len(val_arr) > 0:
        sim_to_val = cosine_sim_matrix(emb_arr[cand_idx], val_arr)
        is_leak = np.max(sim_to_val, axis=1) >= float(leak_thresh)
        dropped_val_leak = int(np.sum(is_leak))
        remaining_idx = cand_idx[~is_leak]
    else:
        remaining_idx = cand_idx

    final_keep_mask = np.zeros(len(emb_arr), dtype=bool)
    kept_unit_vecs: list[np.ndarray] = []
    dropped_duplicate = 0

    for idx in remaining_idx:
        vec = emb_arr[idx]
        unit = vec / max(float(np.linalg.norm(vec)), 1e-12)
        if kept_unit_vecs:
            sims = np.asarray(kept_unit_vecs, dtype=float) @ unit
            if float(np.max(sims)) >= float(dup_thresh):
                dropped_duplicate += 1
                continue
        final_keep_mask[idx] = True
        kept_unit_vecs.append(unit)

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(np.sum(final_keep_mask)),
    }
    return final_keep_mask, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if len(w) == 0:
        return 0.0
    total_w = float(np.sum(w))
    sum_sq = float(np.sum(w * w))
    if total_w <= 0.0 or sum_sq <= 0.0:
        return 0.0
    return float((total_w * total_w) / sum_sq)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    """
    y = np.asarray(labels, dtype=int).ravel()
    p = np.asarray(v1_probs, dtype=float).ravel()
    km = np.asarray(keep_mask, dtype=bool).ravel()

    selected = np.zeros(len(y), dtype=bool)
    cand_idx = np.where(km)[0]
    if budget_k <= 0 or len(cand_idx) == 0:
        return selected
    if len(cand_idx) <= budget_k:
        selected[cand_idx] = True
        return selected

    uncertainty = 1.0 - np.abs(2.0 * p - 1.0)
    pos_sorted = sorted((int(i) for i in cand_idx if y[i] == 1), key=lambda i: (-float(uncertainty[i]), i))
    neg_sorted = sorted((int(i) for i in cand_idx if y[i] == 0), key=lambda i: (-float(uncertainty[i]), i))

    quota = int(math.floor(budget_k * float(min_class_ratio)))
    chosen: list[int] = pos_sorted[:quota] + neg_sorted[:quota]
    if len(chosen) > budget_k:
        chosen = chosen[:budget_k]

    chosen_set = set(chosen)
    if len(chosen) < budget_k:
        remaining = sorted(
            (int(i) for i in cand_idx if int(i) not in chosen_set),
            key=lambda i: (-float(uncertainty[i]), i),
        )
        chosen.extend(remaining[: budget_k - len(chosen)])

    selected[chosen] = True
    return selected
