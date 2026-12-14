"""ST1 · Hiệu chỉnh tự động ngưỡng lọc Label Trust từ 60 mẫu kiểm tay và đo tác động lên CP5."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[1]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from lib.io import load_pack, write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04


def run_cp5_with_trust(pack, min_iou: float, min_score: float) -> dict:
    """Chạy lại chuỗi CP2–CP5 với cặp ngưỡng Label Trust cho trước và trả về chỉ số kiểm định."""
    r_data, g_data, s_data = pack.real, pack.gen, pack.sim
    hv = r_data["honest_val_mask"].astype(bool)
    x_tr, y_tr = r_data["emb"][~hv], r_data["label"][~hv]
    x_va, y_va, sl_va = r_data["emb"][hv], r_data["label"][hv], r_data["slice_id"][hv]

    keep_trust, rep_trust = label_trust.filter_label_trust(
        g_data, min_iou=min_iou, min_score=min_score, max_ghosts=0
    )
    audit_q = label_trust.audit_filter_quality(keep_trust, g_data["audit_mask"], g_data["audit_is_clean"])
    gen_keep, dedup_stats = curation.dedup_and_decontaminate(g_data["emb"], keep_trust, x_va)

    clean_sim_x, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(s_data["emb"], s_data["label"], max_abs=20.0)
    gap_stats = sim_adapt.estimate_real_gap(clean_sim_x, r_data["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(clean_sim_x, gap_stats, seed=12)

    cur_x = np.vstack([g_data["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([g_data["label"][gen_keep], clean_sim_y])

    sweep: list[dict] = []
    heads: dict = {}
    for alpha in ALPHAS:
        xm, ym, wm = mixing.make_same_budget_mix(x_tr, y_tr, cur_x, cur_y, alpha)
        head = train_detector_head(xm, ym, wm)
        heads[alpha] = head
        sm = audit.slice_metrics(y_va, head.predict_proba(x_va), sl_va)
        sweep.append({
            "alpha": float(alpha),
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
        })

    sel = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    best_a = sel["selected_alpha"]
    best_probs = heads[best_a].predict_proba(x_va)
    cal = mixing.calibrate_decision_threshold(y_va, best_probs, sl_va, max_day_fpr=0.05)
    cal_sm = audit.slice_metrics(y_va, best_probs, sl_va, threshold=cal["threshold"])

    return {
        "min_iou": float(min_iou),
        "min_score": float(min_score),
        "kept_after_trust": int(rep_trust["kept"]),
        "kept_after_dedup": int(dedup_stats["kept_final"]),
        "audit_precision_kept": float(audit_q["clean_precision_kept"]),
        "audit_dirty_rejection": float(audit_q["dirty_rejection_recall"]),
        "selected_alpha": float(best_a),
        "val_nr_recall_at_05": float(sel["selected_night_rain_recall"]),
        "val_dc_f1_at_05": float(sel["selected_day_clear_f1"]),
        "calibrated_threshold": float(cal["threshold"]),
        "cal_nr_recall": float(cal_sm["per_slice"]["night_rain"]["recall"]),
        "cal_nr_f1": float(cal_sm["per_slice"]["night_rain"]["f1"]),
        "cal_dc_f1": float(cal_sm["per_slice"]["day_clear"]["f1"]),
        "sweep": sweep,
    }


def grid_search_trust(pack, min_clean_prec: float = 0.98) -> tuple[dict, list[dict]]:
    """Quét lưới ngưỡng (min_iou, min_score) trên 60 mẫu kiểm tay đạt precision >= 0,98 và giữ nhiều mẫu nhất."""
    g_data = pack.gen
    grid_rows: list[dict] = []
    iou_vals = np.round(np.arange(0.40, 0.86, 0.05), 2)
    score_vals = np.round(np.arange(0.35, 0.86, 0.05), 2)

    for iou_th in iou_vals:
        for sc_th in score_vals:
            km, rep = label_trust.filter_label_trust(g_data, min_iou=float(iou_th), min_score=float(sc_th), max_ghosts=0)
            aq = label_trust.audit_filter_quality(km, g_data["audit_mask"], g_data["audit_is_clean"])
            grid_rows.append({
                "min_iou": float(iou_th),
                "min_score": float(sc_th),
                "kept": int(rep["kept"]),
                "kept_in_audit": int(aq["kept_in_audit"]),
                "clean_precision_kept": float(aq["clean_precision_kept"]),
                "dirty_rejection_recall": float(aq["dirty_rejection_recall"]),
            })

    feasible = [r for r in grid_rows if r["clean_precision_kept"] >= min_clean_prec - 1e-12]
    pool = feasible if feasible else grid_rows
    # Chọn ngưỡng giữ được nhiều mẫu nhất; nếu hoà ưu tiên precision cao hơn rồi gần ngưỡng chuẩn (0.60, 0.55).
    best = max(
        pool,
        key=lambda r: (
            r["clean_precision_kept"] >= min_clean_prec - 1e-12,
            r["kept"],
            r["clean_precision_kept"],
            -(abs(r["min_iou"] - 0.60) + abs(r["min_score"] - 0.55)),
        ),
    )
    return best, grid_rows


def main() -> int:
    """Chạy ST1 trên data/my_data và xuất kết quả so sánh ra stretch/st1_results.json."""
    pack = load_pack(LAB_ROOT / "data" / "my_data")
    best_cfg, grid_rows = grid_search_trust(pack, min_clean_prec=0.98)

    baseline = run_cp5_with_trust(pack, min_iou=0.60, min_score=0.55)
    tuned = run_cp5_with_trust(pack, min_iou=best_cfg["min_iou"], min_score=best_cfg["min_score"])

    out = {
        "mshv": pack.meta.get("mshv"),
        "grid_count": len(grid_rows),
        "feasible_count_prec_ge_098": sum(1 for r in grid_rows if r["clean_precision_kept"] >= 0.98 - 1e-12),
        "best_grid_config": best_cfg,
        "baseline_060_055": baseline,
        "tuned_config": tuned,
        "delta_kept_after_trust": tuned["kept_after_trust"] - baseline["kept_after_trust"],
        "delta_kept_after_dedup": tuned["kept_after_dedup"] - baseline["kept_after_dedup"],
        "delta_nr_recall_at_05": round(tuned["val_nr_recall_at_05"] - baseline["val_nr_recall_at_05"], 6),
        "delta_cal_nr_recall": round(tuned["cal_nr_recall"] - baseline["cal_nr_recall"], 6),
    }
    out_path = LAB_ROOT / "stretch" / "st1_results.json"
    write_json(out_path, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("baseline_060_055", "tuned_config")}, indent=2, ensure_ascii=False))
    print(f"Baseline (0.60, 0.55): kept_trust={baseline['kept_after_trust']}, kept_dedup={baseline['kept_after_dedup']}, NR_rec@0.5={baseline['val_nr_recall_at_05']:.4f}, cal_NR_rec={baseline['cal_nr_recall']:.4f}")
    print(f"Tuned ({tuned['min_iou']:.2f}, {tuned['min_score']:.2f}): kept_trust={tuned['kept_after_trust']}, kept_dedup={tuned['kept_after_dedup']}, NR_rec@0.5={tuned['val_nr_recall_at_05']:.4f}, cal_NR_rec={tuned['cal_nr_recall']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
