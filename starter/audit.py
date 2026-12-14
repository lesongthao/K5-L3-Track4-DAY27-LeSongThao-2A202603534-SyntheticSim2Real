"""CP1 · Kiểm toán hiệu năng theo lát cắt (slice) và chống rò rỉ cảnh video (scene leakage)."""
from __future__ import annotations

import numpy as np
from lib.io import SLICE_NAMES


def optimism_gap(honest_recall: float, leaky_recall: float) -> float:
    """Độ thổi phồng điểm kiểm định khi chia tập sai theo khung thay vì theo cảnh.

    Giá trị dương nghĩa là bản chia sai theo khung (leaky) đang báo điểm ảo cao hơn thực tế.
    Ví dụ: honest_recall = 0.42, leaky_recall = 0.68 -> trả về +0.26.
    """
    return float(leaky_recall) - float(honest_recall)


def _binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Tính precision, recall, f1 và count cho bài toán phân loại nhị phân."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "count": int(len(y_true))}


def slice_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    slice_ids: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Tính precision, recall, f1 trên toàn tập và riêng cho từng lát cắt trong SLICE_NAMES.

    Tham số:
        y_true    : mảng (N,) chứa nhãn thật {0, 1}.
        y_score   : mảng (N,) xác suất dự đoán trong [0, 1]; dự đoán dương khi y_score >= threshold.
        slice_ids : mảng (N,) mã lát cắt {0: day_clear, 1: day_occluded, 2: night_clear, 3: night_rain}.
        threshold : ngưỡng phân loại (mặc định 0.5).

    Trả về dict gồm:
        - "overall"      : {"precision", "recall", "f1", "count"} trên toàn bộ N mẫu.
        - "per_slice"    : dict ánh xạ tên lát cắt -> {"precision", "recall", "f1", "count"} (nếu lát cắt có 0 mẫu thì các chỉ số bằng 0.0).
        - "macro_recall" : trung bình cộng recall của các lát cắt có count > 0.
    """
    yt = np.asarray(y_true, dtype=int).ravel()
    ys = np.asarray(y_score, dtype=float).ravel()
    sl = np.asarray(slice_ids, dtype=int).ravel()
    yp = (ys >= float(threshold)).astype(int)

    overall = _binary_prf(yt, yp)
    per_slice: dict[str, dict] = {}
    nonempty_recalls: list[float] = []

    for idx, name in enumerate(SLICE_NAMES):
        mask = sl == idx
        if not np.any(mask):
            per_slice[name] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "count": 0}
        else:
            metrics = _binary_prf(yt[mask], yp[mask])
            per_slice[name] = metrics
            nonempty_recalls.append(metrics["recall"])

    macro_recall = float(np.mean(nonempty_recalls)) if nonempty_recalls else 0.0
    return {"overall": overall, "per_slice": per_slice, "macro_recall": macro_recall}


def check_scene_leakage(train_scenes: np.ndarray, val_scenes: np.ndarray) -> dict:
    """Kiểm tra rò rỉ cảnh video (scene_id xuất hiện ở cả tập huấn luyện và tập kiểm định).

    Trả về dict:
        - "shared_scene_count" : số mã scene_id xuất hiện đồng thời ở cả train_scenes và val_scenes.
        - "leaked_val_frames"  : số khung trong val_scenes thuộc các scene_id bị trùng với train_scenes.
        - "leaked_val_ratio"   : tỷ lệ leaked_val_frames / len(val_scenes) (0.0 nếu val_scenes rỗng).
        - "has_leakage"        : bool (True nếu shared_scene_count > 0).
    """
    tr = np.asarray(train_scenes).ravel()
    va = np.asarray(val_scenes).ravel()
    shared = set(tr.tolist()) & set(va.tolist())
    shared_count = len(shared)
    leaked_frames = int(np.sum(np.isin(va, list(shared)))) if (shared_count > 0 and len(va) > 0) else 0
    leaked_ratio = float(leaked_frames / len(va)) if len(va) > 0 else 0.0
    return {
        "shared_scene_count": shared_count,
        "leaked_val_frames": leaked_frames,
        "leaked_val_ratio": leaked_ratio,
        "has_leakage": bool(shared_count > 0),
    }


def group_scene_split(scene_ids: np.ndarray, val_ratio: float = 0.25, seed: int = 0) -> np.ndarray:
    """Chia tập kiểm định theo đơn vị cảnh (scene_id) sao cho không cảnh nào bị xẻ đôi.

    Quy tắc tất định:
        1. Lấy danh sách các mã scene_id duy nhất đã sắp xếp tăng dần (`np.unique(scene_ids)`).
        2. Dùng `rng = np.random.default_rng(seed)` xáo trộn thứ tự các mã scene_id duy nhất (`rng.permutation`).
        3. Chọn `n_val = max(1, int(round(len(unique_scenes) * val_ratio)))` cảnh đầu tiên sau xáo trộn làm tập kiểm định
           (nếu len(unique_scenes) == 1 thì n_val = 1; nếu len(unique_scenes) > 1 thì chặn trên n_val <= len(unique_scenes) - 1).
        4. Trả về mảng bool `val_mask` cùng chiều với `scene_ids` (True nếu mẫu thuộc cảnh kiểm định).
    """
    scenes = np.asarray(scene_ids).ravel()
    unique_scenes = np.unique(scenes)
    if len(unique_scenes) == 0:
        return np.zeros(len(scenes), dtype=bool)

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_scenes)
    n_val = max(1, int(round(len(unique_scenes) * float(val_ratio))))
    if len(unique_scenes) == 1:
        n_val = 1
    else:
        n_val = min(n_val, len(unique_scenes) - 1)

    val_scenes = shuffled[:n_val]
    return np.isin(scenes, val_scenes).astype(bool)
