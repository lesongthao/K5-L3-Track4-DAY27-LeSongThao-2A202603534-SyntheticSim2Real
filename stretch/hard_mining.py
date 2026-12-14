"""ST2 · Tuyển chọn mẫu khó gần biên quyết định (Hard-Example Curation 50 %) và đối chứng ngẫu nhiên 50 %."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[1]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from lib.io import load_pack, write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04


def _sweep_curve(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    sl_va: np.ndarray,
    synth_x: np.ndarray,
    synth_y: np.ndarray,
) -> list[dict]:
    """Quét đường cong trộn theo ALPHAS với cùng ngân sách huấn luyện len(y_tr)."""
    rows: list[dict] = []
    for alpha in ALPHAS:
        xm, ym, wm = mixing.make_same_budget_mix(x_tr, y_tr, synth_x, synth_y, alpha)
        head = train_detector_head(xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(x_va), sl_va)
        rows.append({
            "alpha": float(alpha),
            "night_rain_recall": float(sm["per_slice"]["night_rain"]["recall"]),
            "day_clear_recall": float(sm["per_slice"]["day_clear"]["recall"]),
            "day_clear_f1": float(sm["per_slice"]["day_clear"]["f1"]),
            "macro_recall": float(sm["macro_recall"]),
        })
    return rows


def _plot_comparison(
    alphas: list[float],
    hard_curve: list[dict],
    rand_mean_nr: list[float],
    rand_std_nr: list[float],
    rand_mean_dc: list[float],
    full_curve: list[dict],
    out_path: Path,
) -> None:
    """Vẽ biểu đồ so sánh đường cong trộn giữa Hard-Mining 50 %, Random 50 % và Full 100 %."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)

    hard_nr = [r["night_rain_recall"] for r in hard_curve]
    full_nr = [r["night_rain_recall"] for r in full_curve]
    ax1.plot(alphas, hard_nr, marker="o", linewidth=2.2, label="Hard-mining 50% (|p - 0.5| nhỏ nhất)")
    ax1.errorbar(alphas, rand_mean_nr, yerr=rand_std_nr, marker="s", linestyle="--", capsize=3, label="Chọn ngẫu nhiên 50% (TB 5 seed)")
    ax1.plot(alphas, full_nr, marker="^", linestyle=":", alpha=0.8, label="Toàn bộ 100% kho đã làm sạch")
    ax1.set_title("Recall nhóm hiếm night_rain theo tỷ lệ trộn α")
    ax1.set_xlabel("Tỷ lệ trộn α")
    ax1.set_ylabel("Recall night_rain")
    ax1.set_ylim(0.65, 1.02)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    hard_dc = [r["day_clear_f1"] for r in hard_curve]
    full_dc = [r["day_clear_f1"] for r in full_curve]
    base_dc = hard_dc[0]
    ax2.plot(alphas, hard_dc, marker="o", linewidth=2.2, label="Hard-mining 50%")
    ax2.plot(alphas, rand_mean_dc, marker="s", linestyle="--", label="Chọn ngẫu nhiên 50% (TB 5 seed)")
    ax2.plot(alphas, full_dc, marker="^", linestyle=":", alpha=0.8, label="Toàn bộ 100%")
    ax2.axhline(base_dc - MAX_DAY_DROP, color="crimson", linestyle="-.", linewidth=1.2, label=f"Ngưỡng bảo vệ (-{MAX_DAY_DROP:.2f})")
    ax2.set_title("Bảo vệ F1 nhóm day_clear theo tỷ lệ trộn α")
    ax2.set_xlabel("Tỷ lệ trộn α")
    ax2.set_ylabel("F1 day_clear")
    ax2.set_ylim(0.75, 1.00)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5, loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    """Chạy thí nghiệm ST2 trên data/my_data và lưu kết quả vào stretch/."""
    pack = load_pack(LAB_ROOT / "data" / "my_data")
    r_data, g_data, s_data = pack.real, pack.gen, pack.sim
    hv = r_data["honest_val_mask"].astype(bool)
    x_tr, y_tr = r_data["emb"][~hv], r_data["label"][~hv]
    x_va, y_va, sl_va = r_data["emb"][hv], r_data["label"][hv], r_data["slice_id"][hv]

    # Xây dựng kho dữ liệu tổng hợp đã làm sạch giống hệt CP5.
    tk, _ = label_trust.filter_label_trust(g_data)
    gk, _ = curation.dedup_and_decontaminate(g_data["emb"], tk, x_va)
    cs_x, cs_y, _ = sim_adapt.sanitize_sim_pool(s_data["emb"], s_data["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(cs_x, r_data["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(cs_x, gs, seed=12)

    cur_x = np.vstack([g_data["emb"][gk], sim_dr])
    cur_y = np.concatenate([g_data["label"][gk], cs_y])
    n_total = len(cur_y)
    k_half = n_total // 2

    # 1. Chấm điểm bất định |p - 0.5| bằng det-v1 và chọn 50 % mẫu khó gần biên nhất.
    v1_head = train_detector_head(x_tr, y_tr)
    v1_probs = v1_head.predict_proba(cur_x)
    dist_to_boundary = np.abs(v1_probs - 0.5)
    hard_idx = np.argsort(dist_to_boundary, kind="mergesort")[:k_half]

    hard_curve = _sweep_curve(x_tr, y_tr, x_va, y_va, sl_va, cur_x[hard_idx], cur_y[hard_idx])
    full_curve = _sweep_curve(x_tr, y_tr, x_va, y_va, sl_va, cur_x, cur_y)

    # 2. Chọn ngẫu nhiên 50 % trên 5 seed để ước lượng kỳ vọng và độ lệch chuẩn ổn định.
    rand_runs: list[list[dict]] = []
    for seed in (101, 102, 103, 104, 105):
        rng = np.random.default_rng(seed)
        rand_idx = rng.choice(n_total, size=k_half, replace=False)
        rand_runs.append(_sweep_curve(x_tr, y_tr, x_va, y_va, sl_va, cur_x[rand_idx], cur_y[rand_idx]))

    rand_summary: list[dict] = []
    for idx, alpha in enumerate(ALPHAS):
        nr_vals = [run[idx]["night_rain_recall"] for run in rand_runs]
        dc_vals = [run[idx]["day_clear_f1"] for run in rand_runs]
        dc_rec_vals = [run[idx]["day_clear_recall"] for run in rand_runs]
        rand_summary.append({
            "alpha": float(alpha),
            "night_rain_recall_mean": float(np.mean(nr_vals)),
            "night_rain_recall_std": float(np.std(nr_vals)),
            "day_clear_f1_mean": float(np.mean(dc_vals)),
            "day_clear_recall_mean": float(np.mean(dc_rec_vals)),
        })

    sel_hard = mixing.select_mix_ratio(hard_curve, max_day_drop=MAX_DAY_DROP)
    rand_as_rows = [
        {
            "alpha": r["alpha"],
            "night_rain_recall": r["night_rain_recall_mean"],
            "day_clear_f1": r["day_clear_f1_mean"],
            "day_clear_recall": r["day_clear_recall_mean"],
        }
        for r in rand_summary
    ]
    sel_rand = mixing.select_mix_ratio(rand_as_rows, max_day_drop=MAX_DAY_DROP)
    sel_full = mixing.select_mix_ratio(full_curve, max_day_drop=MAX_DAY_DROP)

    _plot_comparison(
        list(ALPHAS),
        hard_curve,
        [r["night_rain_recall_mean"] for r in rand_summary],
        [r["night_rain_recall_std"] for r in rand_summary],
        [r["day_clear_f1_mean"] for r in rand_summary],
        full_curve,
        LAB_ROOT / "stretch" / "fig_st2_hard_mining.png",
    )

    out = {
        "mshv": pack.meta.get("mshv"),
        "curated_pool_total": n_total,
        "subset_size_50pct": k_half,
        "hard_mean_abs_p_minus_05": float(np.mean(dist_to_boundary[hard_idx])),
        "all_mean_abs_p_minus_05": float(np.mean(dist_to_boundary)),
        "hard_mining_curve": hard_curve,
        "random_50pct_mean_curve": rand_summary,
        "full_100pct_curve": full_curve,
        "selection_hard_50pct": sel_hard,
        "selection_random_50pct": sel_rand,
        "selection_full_100pct": sel_full,
    }
    write_json(LAB_ROOT / "stretch" / "st2_results.json", out)
    print(json.dumps({
        "curated_total": n_total,
        "subset_50pct": k_half,
        "sel_hard": sel_hard,
        "sel_rand_mean": sel_rand,
        "sel_full": sel_full,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
