"""Phase 7: Seed 123 Test Audit, Seed 42 vs Seed 123 Comparison, Paired Statistics & Figures.

Strictly non-destructive analysis script:
- Does NOT modify any Seed 42 or Seed 123 checkpoints or existing Seed 42 CSV/JSON files.
- Keeps k=2 seed-level descriptive variability (mean, unbiased sample SD ddof=1 across 2 seeds,
  absolute difference |x_123 - x_42|) strictly distinct from N=824 utterance-level paired
  statistical tests within a given seed.
- Never pools 2 x 824 = 1,648 repeated utterance observations across seeds as independent samples.
"""

import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[4]
P7_DIR = REPO_ROOT / "Speech-Ench-Answers" / "Phase_7"
S123_DOC_DIR = P7_DIR / "Seed123"
S123_EXP_DIR = REPO_ROOT / "experiments" / "phase7_seed123"

sys.path.insert(0, str(P7_DIR / "scripts"))
from analyze_and_plot_ablation import holm_bonferroni, paired_stats, sha256_file  # noqa: E402

METRICS = ["pesq_wb", "stoi", "si_sdr_db", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
METRIC_LABELS = {
    "pesq_wb": "Wideband PESQ",
    "stoi": "STOI",
    "si_sdr_db": "SI-SDR (dB)",
    "dnsmos_sig": "DNSMOS SIG",
    "dnsmos_bak": "DNSMOS BAK",
    "dnsmos_ovrl": "DNSMOS OVRL",
}
EXPECTED_PRETRAINED_SHA256 = "11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6"


def rank_three(vals: Dict[str, float]) -> Dict[str, int]:
    """Return 1-based descending rank (1 = highest) across the 3 loss arms."""
    ordered = sorted(vals.items(), key=lambda kv: kv[1], reverse=True)
    return {k: idx + 1 for idx, (k, _) in enumerate(ordered)}


def main() -> None:
    res_dir = S123_DOC_DIR / "results"
    data_dir = S123_DOC_DIR / "data"
    fig_dir = P7_DIR / "figures"
    for d in (res_dir, data_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load & verify Seed 42 (read-only) and Seed 123 per-utterance test evaluations
    df42 = pd.read_csv(P7_DIR / "experiments" / "per_utterance_metrics.csv")
    hist42 = pd.read_csv(P7_DIR / "experiments" / "training_history.csv")

    s123_rep_dir = S123_EXP_DIR / "reports"
    df123 = pd.read_csv(s123_rep_dir / "per_utterance_metrics_seed123.csv")
    ckpt_audit_123 = json.loads((s123_rep_dir / "evaluation_checkpoints_audit_seed123.json").read_text(encoding="utf-8"))

    assert len(df123) == 3 * 824, f"Expected 2472 rows in Seed 123 per-utterance CSV, got {len(df123)}"
    for col in METRICS:
        na_cnt = int(df123[col].isna().sum())
        assert na_cnt == 0, f"Found {na_cnt} missing/NaN values in Seed 123 column {col}"
    assert int(df123["pesq_error"].notna().sum()) == 0 or (df123["pesq_error"].fillna("") == "").all()
    assert int(df123["stoi_error"].notna().sum()) == 0 or (df123["stoi_error"].fillna("") == "").all()

    # Audit all 3 Seed 123 training directories & fullcheckpoint SHA-256 inventory
    s123_arms_meta = [
        ("L1 Only", "l1_only", "l1_only", "l1_only_seed123"),
        ("MR-STFT Only", "mrstft_only", "mr_stft_only", "mr_stft_only_seed123"),
        ("Combined Loss", "combined_control", "combined_loss", "combined_loss_seed123"),
    ]

    hist123_frames = []
    s123_training_audit: Dict[str, Any] = {}
    for label, arm42_key, dir123_name, cond123_key in s123_arms_meta:
        arm_dir = S123_EXP_DIR / dir123_name
        status = json.loads((arm_dir / "status.json").read_text(encoding="utf-8"))
        summary = json.loads((arm_dir / "training_summary.json").read_text(encoding="utf-8"))
        runcfg = json.loads((arm_dir / "experiment_config.json").read_text(encoding="utf-8"))
        h_df = pd.read_csv(arm_dir / "training_history.csv")
        assert status["state"] == "COMPLETED" and int(status["current_epoch"]) == 15
        assert int(status["resume_count"]) == 0 and int(runcfg["random_seed"]) == 123
        assert summary["pretrained_sha256"] == EXPECTED_PRETRAINED_SHA256
        assert len(h_df) == 16  # Epoch 0..15
        hist123_frames.append(h_df)

        ckpts_info = {}
        for ck_name in ["best_val_pesq.th", "best_val_loss.th", "final_epoch15.th", "checkpoint.th"]:
            ck_p = arm_dir / ck_name
            assert ck_p.exists(), f"Missing {ck_p}"
            ckpts_info[ck_name] = {
                "path": str(ck_p.resolve()),
                "size_bytes": ck_p.stat().st_size,
                "sha256": sha256_file(ck_p),
            }
        assert ckpts_info["best_val_pesq.th"]["sha256"] == ckpt_audit_123[cond123_key]["sha256"]

        s123_training_audit[dir123_name] = {
            "label": label,
            "condition_key": cond123_key,
            "seed": int(runcfg["random_seed"]),
            "resume_count": int(status["resume_count"]),
            "pretrained_sha256": summary["pretrained_sha256"],
            "loss_formula": summary["loss_formula"],
            "loss_weights": runcfg["loss"],
            "total_duration_min": round(float(summary["total_duration_min"]), 2),
            "total_duration_sec": round(float(summary["total_duration_sec"]), 2),
            "peak_gpu_alloc_mb": round(float(summary["peak_gpu_allocated_mb"]), 2),
            "peak_gpu_reserved_mb": round(float(summary["peak_gpu_reserved_mb"]), 2),
            "best_val_pesq": round(float(summary["best_val_pesq"]), 4),
            "best_val_pesq_epoch": int(summary["best_val_pesq_epoch"]),
            "best_val_loss": round(float(summary["best_val_loss"]), 6),
            "best_val_loss_epoch": int(summary["best_val_loss_epoch"]),
            "checkpoints": ckpts_info,
        }

    hist123 = pd.concat(hist123_frames, ignore_index=True)
    # Verify 15/15 runtime full-epoch 767-batch SHA-256 parity across all 3 Seed 123 arms
    for ep in range(1, 16):
        ep_sub = hist123[hist123["epoch"] == ep]
        b0_hashes = ep_sub["first_batch_ids_hash"].unique()
        full_hashes = ep_sub["full_epoch_767_batches_sha256"].unique()
        assert len(b0_hashes) == 1 and len(full_hashes) == 1, f"Seed 123 batch hash mismatch at epoch {ep}"

    hist123.to_csv(res_dir / "training_history_seed123.csv", index=False)
    df123.to_csv(res_dir / "per_utterance_metrics_seed123.csv", index=False)

    # 2. Build full Seed 123 summary (with min & max matching Seed 42 schema)
    sum123_rows = []
    for _, _, _, cond123_key in s123_arms_meta:
        for scope_name, sub in [
            ("all_824", df123[df123["condition"] == cond123_key]),
            ("speaker_p232", df123[(df123["condition"] == cond123_key) & (df123["speaker_id"] == "p232")]),
            ("speaker_p257", df123[(df123["condition"] == cond123_key) & (df123["speaker_id"] == "p257")]),
        ]:
            rec: Dict[str, Any] = {
                "condition": cond123_key,
                "scope": scope_name,
                "n_utterances": int(len(sub)),
            }
            for m in METRICS:
                vals = sub[m].to_numpy(dtype=np.float64)
                rec[f"{m}_mean"] = round(float(np.mean(vals)), 4)
                rec[f"{m}_std"] = round(float(np.std(vals, ddof=1)), 4)
                rec[f"{m}_median"] = round(float(np.median(vals)), 4)
                rec[f"{m}_min"] = round(float(np.min(vals)), 4)
                rec[f"{m}_max"] = round(float(np.max(vals)), 4)
                rec[f"{m}_failed"] = 0
            sum123_rows.append(rec)
    sum123_df = pd.DataFrame(sum123_rows)
    sum123_df.to_csv(res_dir / "loss_comparison_summary_seed123.csv", index=False)

    # 3. Align all conditions by utterance_id
    df_combined = pd.concat([df42, df123], ignore_index=True)
    piv: Dict[str, pd.DataFrame] = {}
    for cond in df_combined["condition"].unique():
        piv[cond] = df_combined[df_combined["condition"] == cond].sort_values("utterance_id").reset_index(drop=True)
    ref_ids = piv["dns48_zeroshot"]["utterance_id"].to_numpy()
    speakers_all = piv["dns48_zeroshot"]["speaker_id"].to_numpy()
    assert len(ref_ids) == 824
    assert int(np.sum(speakers_all == "p232")) == 393 and int(np.sum(speakers_all == "p257")) == 431
    for cond, sub in piv.items():
        assert np.array_equal(sub["utterance_id"].to_numpy(), ref_ids), f"Utterance alignment mismatch for {cond}"

    # 4. Seed 42 vs Seed 123 6-Condition Descriptive Comparison Table (k = 2 seeds)
    seed42_epochs = {"l1_only": 14, "mrstft_only": 14, "combined_control": 9}
    seed123_epochs = {
        "l1_only_seed123": int(ckpt_audit_123["l1_only_seed123"]["selected_epoch"]),
        "mr_stft_only_seed123": int(ckpt_audit_123["mr_stft_only_seed123"]["selected_epoch"]),
        "combined_loss_seed123": int(ckpt_audit_123["combined_loss_seed123"]["selected_epoch"]),
    }

    comp_rows: List[Dict[str, Any]] = []
    for scope_name, mask in [
        ("all_824", np.ones(len(ref_ids), dtype=bool)),
        ("speaker_p232", speakers_all == "p232"),
        ("speaker_p257", speakers_all == "p257"),
    ]:
        n_sc = int(np.sum(mask))
        for m in METRICS:
            zs_mean = float(np.mean(piv["dns48_zeroshot"].loc[mask, m].to_numpy(dtype=np.float64)))
            s42_means_exact: Dict[str, float] = {}
            s123_means_exact: Dict[str, float] = {}
            two_seed_means_exact: Dict[str, float] = {}
            per_arm_cache: Dict[str, Dict[str, Any]] = {}

            for label, c42, _, c123 in s123_arms_meta:
                v42 = piv[c42].loc[mask, m].to_numpy(dtype=np.float64)
                v123 = piv[c123].loc[mask, m].to_numpy(dtype=np.float64)
                m42 = float(np.mean(v42))
                sd42 = float(np.std(v42, ddof=1))
                med42 = float(np.median(v42))
                m123 = float(np.mean(v123))
                sd123 = float(np.std(v123, ddof=1))
                med123 = float(np.median(v123))

                # Seed-level statistics across k=2 seeds (unbiased sample SD ddof=1: |m42 - m123| / sqrt(2))
                two_mean = 0.5 * (m42 + m123)
                two_sd = float(np.std([m42, m123], ddof=1))
                abs_diff = abs(m123 - m42)
                signed_diff = m123 - m42

                dir42 = "above_zeroshot" if m42 > zs_mean else ("below_zeroshot" if m42 < zs_mean else "equal")
                dir123 = "above_zeroshot" if m123 > zs_mean else ("below_zeroshot" if m123 < zs_mean else "equal")

                s42_means_exact[label] = m42
                s123_means_exact[label] = m123
                two_seed_means_exact[label] = two_mean
                per_arm_cache[label] = {
                    "loss_arm": label,
                    "scope": scope_name,
                    "n_utterances": n_sc,
                    "metric": m,
                    "zeroshot_mean": round(zs_mean, 4),
                    "seed42_selected_epoch": seed42_epochs[c42],
                    "seed123_selected_epoch": seed123_epochs[c123],
                    "seed42_mean": round(m42, 4),
                    "seed42_utterance_sd": round(sd42, 4),
                    "seed42_median": round(med42, 4),
                    "seed123_mean": round(m123, 4),
                    "seed123_utterance_sd": round(sd123, 4),
                    "seed123_median": round(med123, 4),
                    "two_seed_mean": round(two_mean, 4),
                    "two_seed_sample_sd": round(two_sd, 4),
                    "abs_diff_between_seeds": round(abs_diff, 4),
                    "signed_diff_seed123_minus_seed42": round(signed_diff, 4),
                    "delta_vs_zeroshot_seed42": round(m42 - zs_mean, 4),
                    "delta_vs_zeroshot_seed123": round(m123 - zs_mean, 4),
                    "direction_vs_zeroshot_seed42": dir42,
                    "direction_vs_zeroshot_seed123": dir123,
                    "direction_vs_zeroshot_consistent": bool(dir42 == dir123),
                }

            r42 = rank_three(s42_means_exact)
            r123 = rank_three(s123_means_exact)
            r2s = rank_three(two_seed_means_exact)
            exact_order_match = (r42 == r123)
            for label, _, _, _ in s123_arms_meta:
                rec = per_arm_cache[label]
                rec["seed42_rank_among_3_losses"] = r42[label]
                rec["seed123_rank_among_3_losses"] = r123[label]
                rec["two_seed_mean_rank"] = r2s[label]
                rec["arm_rank_unchanged"] = bool(r42[label] == r123[label])
                rec["all_3_losses_order_identical"] = bool(exact_order_match)
                comp_rows.append(rec)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(res_dir / "seed42_vs_seed123_comparison.csv", index=False)

    # 5. Utterance-Level Paired Statistical Comparisons (Strictly N = 824 within seed; NEVER pooling 2x824!)
    comparisons = [
        # Seed 123 primary ablation comparisons (3 pairs)
        ("l1_only_seed123", "combined_loss_seed123", "primary_ablation_seed123"),
        ("mr_stft_only_seed123", "combined_loss_seed123", "primary_ablation_seed123"),
        ("l1_only_seed123", "mr_stft_only_seed123", "primary_ablation_seed123"),
        # Seed 123 vs Historical Phase 3B Epoch 14 (3 pairs)
        ("l1_only_seed123", "historical_ep14", "vs_historical_ph3b_seed123"),
        ("mr_stft_only_seed123", "historical_ep14", "vs_historical_ph3b_seed123"),
        ("combined_loss_seed123", "historical_ep14", "vs_historical_ph3b_seed123"),
        # Seed 123 vs Zero-Shot baseline (3 pairs)
        ("l1_only_seed123", "dns48_zeroshot", "vs_zeroshot_seed123"),
        ("mr_stft_only_seed123", "dns48_zeroshot", "vs_zeroshot_seed123"),
        ("combined_loss_seed123", "dns48_zeroshot", "vs_zeroshot_seed123"),
        # Same-loss cross-seed paired utterance sensitivity (Seed 123 - Seed 42 on the same 824 utterances)
        ("l1_only_seed123", "l1_only", "same_loss_seed123_vs_seed42"),
        ("mr_stft_only_seed123", "mrstft_only", "same_loss_seed123_vs_seed42"),
        ("combined_loss_seed123", "combined_control", "same_loss_seed123_vs_seed42"),
    ]

    stat_rows = []
    for cond_a, cond_b, family in comparisons:
        for scope, mask in [
            ("all_824", np.ones(len(ref_ids), dtype=bool)),
            ("speaker_p232", speakers_all == "p232"),
            ("speaker_p257", speakers_all == "p257"),
        ]:
            spks = speakers_all[mask]
            for m in METRICS:
                va = piv[cond_a].loc[mask, m].to_numpy(dtype=np.float64)
                vb = piv[cond_b].loc[mask, m].to_numpy(dtype=np.float64)
                st = paired_stats(va, vb, spks)
                stat_rows.append({
                    "comparison": f"{cond_a}_vs_{cond_b}",
                    "model_a": cond_a,
                    "model_b": cond_b,
                    "family": family,
                    "scope": scope,
                    "metric": m,
                    **st,
                })

    stat_df = pd.DataFrame(stat_rows)
    stat_df["wilcoxon_p_holm_seed123_54"] = np.nan
    stat_df["paired_t_p_holm_seed123_54"] = np.nan
    stat_df["wilcoxon_p_holm_primary18"] = np.nan
    stat_df["wilcoxon_p_holm_cross_seed18"] = np.nan

    # Exact 54-test family for Seed 123 (matching Seed 42's 9 pairs x 6 metrics = 54 tests)
    m_s123_54 = (stat_df["scope"] == "all_824") & (stat_df["family"] != "same_loss_seed123_vs_seed42")
    stat_df.loc[m_s123_54, "wilcoxon_p_holm_seed123_54"] = holm_bonferroni(stat_df.loc[m_s123_54, "wilcoxon_p"].tolist())
    stat_df.loc[m_s123_54, "paired_t_p_holm_seed123_54"] = holm_bonferroni(stat_df.loc[m_s123_54, "paired_t_p"].tolist())

    m_prim18 = (stat_df["scope"] == "all_824") & (stat_df["family"] == "primary_ablation_seed123")
    stat_df.loc[m_prim18, "wilcoxon_p_holm_primary18"] = holm_bonferroni(stat_df.loc[m_prim18, "wilcoxon_p"].tolist())

    m_cross18 = (stat_df["scope"] == "all_824") & (stat_df["family"] == "same_loss_seed123_vs_seed42")
    stat_df.loc[m_cross18, "wilcoxon_p_holm_cross_seed18"] = holm_bonferroni(stat_df.loc[m_cross18, "wilcoxon_p"].tolist())

    stat_df.to_csv(res_dir / "statistical_comparison_seed123.csv", index=False)

    # 6. Seed 123 4-Regime Disagreement Counts (for direct comparison against Seed 42)
    zs = piv["dns48_zeroshot"]
    l1_123 = piv["l1_only_seed123"]
    mr_123 = piv["mr_stft_only_seed123"]
    cb_123 = piv["combined_loss_seed123"]

    regime_counts_123 = {
        "L1_improves_MRSTFT_degrades_on_SISDR_vs_ZS": int(((l1_123["si_sdr_db"] > zs["si_sdr_db"]) & (mr_123["si_sdr_db"] < zs["si_sdr_db"])).sum()),
        "L1_improves_MRSTFT_degrades_on_PESQ_vs_ZS": int(((l1_123["pesq_wb"] > zs["pesq_wb"]) & (mr_123["pesq_wb"] < zs["pesq_wb"])).sum()),
        "MRSTFT_improves_L1_degrades_on_PESQ_vs_ZS": int(((mr_123["pesq_wb"] > zs["pesq_wb"]) & (l1_123["pesq_wb"] < zs["pesq_wb"])).sum()),
        "MRSTFT_improves_L1_degrades_on_STOI_vs_ZS": int(((mr_123["stoi"] > zs["stoi"]) & (l1_123["stoi"] < zs["stoi"])).sum()),
        "Combined_beats_both_on_PESQ_and_STOI": int((
            (cb_123["pesq_wb"] > l1_123["pesq_wb"]) & (cb_123["pesq_wb"] > mr_123["pesq_wb"])
            & (cb_123["stoi"] > l1_123["stoi"]) & (cb_123["stoi"] > mr_123["stoi"])
        ).sum()),
        "Combined_beats_both_on_all3_PESQ_STOI_SISDR": int((
            (cb_123["pesq_wb"] > l1_123["pesq_wb"]) & (cb_123["pesq_wb"] > mr_123["pesq_wb"])
            & (cb_123["stoi"] > l1_123["stoi"]) & (cb_123["stoi"] > mr_123["stoi"])
            & (cb_123["si_sdr_db"] > l1_123["si_sdr_db"]) & (cb_123["si_sdr_db"] > mr_123["si_sdr_db"])
        ).sum()),
        "Both_beat_Combined_on_PESQ": int(((l1_123["pesq_wb"] > cb_123["pesq_wb"]) & (mr_123["pesq_wb"] > cb_123["pesq_wb"])).sum()),
        "Both_beat_Combined_on_PESQ_and_STOI": int((
            (l1_123["pesq_wb"] > cb_123["pesq_wb"]) & (mr_123["pesq_wb"] > cb_123["pesq_wb"])
            & (l1_123["stoi"] > cb_123["stoi"]) & (mr_123["stoi"] > cb_123["stoi"])
        ).sum()),
        "Both_beat_Combined_on_all3_PESQ_STOI_SISDR": int((
            (l1_123["pesq_wb"] > cb_123["pesq_wb"]) & (mr_123["pesq_wb"] > cb_123["pesq_wb"])
            & (l1_123["stoi"] > cb_123["stoi"]) & (mr_123["stoi"] > cb_123["stoi"])
            & (l1_123["si_sdr_db"] > cb_123["si_sdr_db"]) & (mr_123["si_sdr_db"] > cb_123["si_sdr_db"])
        ).sum()),
    }

    # =========================================================================
    # 7. PUBLICATION-QUALITY FIGURE 5: SEED 42 vs SEED 123 COMPARISON
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    arm_names = ["L1 Only", "MR-STFT Only", "Combined Loss"]
    arm_colors = {"L1 Only": "#e67e22", "MR-STFT Only": "#9b59b6", "Combined Loss": "#2ecc71"}
    x = np.arange(len(arm_names))
    w = 0.34

    bar_panels = [
        (axes[0, 0], "pesq_wb", "(a) Wideband PESQ (N = 824)", "PESQ (WB)", (2.40, 3.06), "{:.4f}"),
        (axes[0, 1], "stoi", "(b) STOI Intelligibility (N = 824)", "STOI", (0.924, 0.955), "{:.4f}"),
        (axes[0, 2], "si_sdr_db", "(c) Waveform SI-SDR in dB (N = 824)", "SI-SDR (dB)", (17.50, 19.25), "{:.2f}"),
        (axes[1, 0], "dnsmos_ovrl", "(d) DNSMOS P.835 OVRL (N = 824)", "DNSMOS OVRL", (3.08, 3.235), "{:.4f}"),
    ]

    sub_all = comp_df[comp_df["scope"] == "all_824"]
    for ax, m, title, ylab, ylim, fmt in bar_panels:
        msub = sub_all[sub_all["metric"] == m].set_index("loss_arm").loc[arm_names]
        v42 = msub["seed42_mean"].to_numpy()
        v123 = msub["seed123_mean"].to_numpy()
        vmean = msub["two_seed_mean"].to_numpy()
        zs_val = float(msub["zeroshot_mean"].iloc[0])

        cols = [arm_colors[a] for a in arm_names]
        b1 = ax.bar(x - w / 2, v42, width=w, color=cols, edgecolor="#1a252f", linewidth=0.9, alpha=0.92, label="Seed 42")
        b2 = ax.bar(x + w / 2, v123, width=w, color=cols, edgecolor="#1a252f", linewidth=0.9, alpha=0.55, hatch="//", label="Seed 123")
        ax.scatter(x, vmean, color="#111827", marker="D", s=34, zorder=6, label="2-Seed Mean")
        ax.axhline(zs_val, color="#2563eb", linestyle="--", linewidth=1.3, label=f"Zero-Shot ({fmt.format(zs_val)})")

        span = ylim[1] - ylim[0]
        lbl_bbox = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82)
        for bar, val in zip(b1, v42):
            ax.text(bar.get_x() + bar.get_width() / 2, val + span * 0.018, fmt.format(val),
                    ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#1f2937",
                    bbox=lbl_bbox, zorder=7)
        for bar, val in zip(b2, v123):
            ax.text(bar.get_x() + bar.get_width() / 2, val + span * 0.018, fmt.format(val),
                    ha="center", va="bottom", fontsize=7.7, color="#374151",
                    bbox=lbl_bbox, zorder=7)

        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylab)
        ax.set_xticks(x)
        ax.set_xticklabels(["L1 Only", "MR-STFT\nOnly", "Combined\nLoss"], fontsize=8.8)
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        loc_leg = "lower right" if m != "si_sdr_db" else "upper right"
        ax.legend(loc=loc_leg, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # Panel (e): Two-Seed Perceptual Quality (PESQ) vs Waveform Fidelity (SI-SDR) Pareto Space
    ax_p = axes[1, 1]
    pesq_sub = sub_all[sub_all["metric"] == "pesq_wb"].set_index("loss_arm")
    sisdr_sub = sub_all[sub_all["metric"] == "si_sdr_db"].set_index("loss_arm")

    zs_x, zs_y = float(sisdr_sub["zeroshot_mean"].iloc[0]), float(pesq_sub["zeroshot_mean"].iloc[0])
    ax_p.axvline(zs_x, color="#2563eb", linestyle=":", linewidth=1.2, alpha=0.7)
    ax_p.axhline(zs_y, color="#2563eb", linestyle="--", linewidth=1.2, alpha=0.6)
    ax_p.scatter(zs_x, zs_y, s=110, color="#2563eb", marker="P", edgecolor="#1a252f", zorder=5, label="DNS48 Zero-Shot")

    for arm in arm_names:
        col = arm_colors[arm]
        x42, y42 = float(sisdr_sub.loc[arm, "seed42_mean"]), float(pesq_sub.loc[arm, "seed42_mean"])
        x123, y123 = float(sisdr_sub.loc[arm, "seed123_mean"]), float(pesq_sub.loc[arm, "seed123_mean"])
        xm, ym = float(sisdr_sub.loc[arm, "two_seed_mean"]), float(pesq_sub.loc[arm, "two_seed_mean"])
        ax_p.plot([x42, x123], [y42, y123], color=col, linestyle="-", linewidth=1.8, alpha=0.8, zorder=4)
        ax_p.scatter(x42, y42, s=85, color=col, marker="o", edgecolor="#1a252f", linewidth=1.0, zorder=5)
        ax_p.scatter(x123, y123, s=85, color=col, marker="s", edgecolor="#1a252f", linewidth=1.0, zorder=5)
        ax_p.scatter(xm, ym, s=135, color=col, marker="*", edgecolor="#111827", linewidth=0.9, zorder=6, label=f"{arm} (mean)")

    # Dummy legend entries for Seed 42 circle and Seed 123 square
    ax_p.scatter([], [], s=60, color="#6b7280", marker="o", edgecolor="#1a252f", label="Seed 42 (circle)")
    ax_p.scatter([], [], s=60, color="#6b7280", marker="s", edgecolor="#1a252f", label="Seed 123 (square)")

    ax_p.set_title("(e) Two-Seed PESQ vs. SI-SDR Trade-Off", fontweight="bold")
    ax_p.set_xlabel("Waveform Fidelity: Mean SI-SDR (dB)")
    ax_p.set_ylabel("Perceptual Quality: Mean Wideband PESQ")
    all_x = [zs_x] + sisdr_sub["seed42_mean"].tolist() + sisdr_sub["seed123_mean"].tolist()
    all_y = [zs_y] + pesq_sub["seed42_mean"].tolist() + pesq_sub["seed123_mean"].tolist()
    ax_p.set_xlim(min(all_x) - 0.22, max(all_x) + 0.22)
    ax_p.set_ylim(min(all_y) - 0.06, max(all_y) + 0.08)
    ax_p.grid(True, linestyle="--", alpha=0.35)
    ax_p.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)

    # Panel (f): Validation PESQ Trajectories (Seed 42 solid vs Seed 123 dashed, Epochs 0..15)
    ax_v = axes[1, 2]
    for label, arm42_k, dir123_k, _ in s123_arms_meta:
        col = arm_colors[label]
        h42_sub = hist42[hist42["arm"] == arm42_k].sort_values("epoch")
        h123_sub = hist123[hist123["arm"] == f"{dir123_k}_seed123"].sort_values("epoch")
        if len(h123_sub) == 0:
            h123_sub = hist123[hist123["arm"].str.startswith(dir123_k)].sort_values("epoch")
        ax_v.plot(h42_sub["epoch"], h42_sub["val_pesq_mean"], "-", color=col, lw=1.9, marker="o", ms=3.5, label=f"{label} (S42)")
        ax_v.plot(h123_sub["epoch"], h123_sub["val_pesq_mean"], "--", color=col, lw=1.9, marker="s", ms=3.5, alpha=0.85, label=f"{label} (S123)")
    ax_v.set_title("(f) Validation PESQ Convergence (770 utts)", fontweight="bold")
    ax_v.set_xlabel("Epoch")
    ax_v.set_ylabel("Validation PESQ (WB)")
    ax_v.set_xticks(range(0, 16, 2))
    ax_v.grid(True, linestyle="--", alpha=0.35)
    ax_v.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    fig.suptitle(
        "Phase 7 Controlled Two-Seed Loss Ablation (Seed 42 vs. Seed 123, Locked N = 824 Test Utterances, Two Fixed Speakers p232 & p257)",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig5_path = fig_dir / "fig5_seed42_vs_seed123_comparison.png"
    fig.savefig(fig5_path, dpi=300)
    plt.close(fig)

    # 8. Assemble Single-Source-of-Truth JSON Summary
    two_seed_table_all824 = comp_df[comp_df["scope"] == "all_824"].to_dict(orient="records")
    s123_summary_dict: Dict[str, Any] = {}
    for _, row in sum123_df.iterrows():
        c, sc = row["condition"], row["scope"]
        s123_summary_dict.setdefault(c, {})[sc] = {
            "n_utterances": int(row["n_utterances"]),
            **{
                m: {
                    "mean": float(row[f"{m}_mean"]),
                    "std": float(row[f"{m}_std"]),
                    "median": float(row[f"{m}_median"]),
                    "min": float(row[f"{m}_min"]),
                    "max": float(row[f"{m}_max"]),
                    "failed": int(row[f"{m}_failed"]),
                }
                for m in METRICS
            },
        }

    key_stats_123: Dict[str, Any] = {}
    for _, row in stat_df[stat_df["scope"] == "all_824"].iterrows():
        comp = row["comparison"]
        key_stats_123.setdefault(comp, {})[row["metric"]] = {
            "family": row["family"],
            "mean_diff": float(row["mean_diff_a_minus_b"]),
            "sd_diff": float(row["sd_diff"]),
            "median_diff": float(row["median_diff"]),
            "ci95": [float(row["ci95_low"]), float(row["ci95_high"])],
            "win_rate_a_pct": float(row["win_rate_a_pct"]),
            "sign_test_p": float(row["sign_test_p"]),
            "wilcoxon_p": float(row["wilcoxon_p"]),
            "wilcoxon_p_holm_seed123_54": None if pd.isna(row["wilcoxon_p_holm_seed123_54"]) else float(row["wilcoxon_p_holm_seed123_54"]),
            "wilcoxon_p_holm_primary18": None if pd.isna(row["wilcoxon_p_holm_primary18"]) else float(row["wilcoxon_p_holm_primary18"]),
            "wilcoxon_p_holm_cross_seed18": None if pd.isna(row["wilcoxon_p_holm_cross_seed18"]) else float(row["wilcoxon_p_holm_cross_seed18"]),
            "rank_biserial_r": float(row["rank_biserial_r"]),
            "cohens_dz": float(row["cohens_dz"]),
        }

    payload = {
        "phase": "Phase 7 - Seed 123 Evaluation & Two-Seed (42 vs 123) Loss Ablation Comparison",
        "status": "COMPLETED",
        "pretrained_initialization_sha256": EXPECTED_PRETRAINED_SHA256,
        "runtime_batch_order_parity_seed123": "VERIFIED (15/15 epochs identical first_batch_ids_hash and full_epoch_767_batches_sha256 across all 3 Seed 123 arms)",
        "sd_convention": "unbiased sample SD (ddof=1) for both utterance-level dispersion (N=824) and two-seed dispersion (k=2)",
        "methodological_restrictions": {
            "two_seeds_only": "Only k=2 random seeds (42 and 123) were evaluated. Two-seed means and sample SDs are purely descriptive and do NOT establish broad statistical generalization across random initializations.",
            "no_pooled_utterances": "Utterance observations are NEVER pooled across seeds (no 2x824=1648 independent-sample pooling). Paired statistical tests operate strictly on N=824 paired utterances within a single seed (or paired same-utterance differences between two specific checkpoints).",
            "two_fixed_test_speakers": "All 824 official test utterances belong to two fixed speakers (p232: n=393, p257: n=431); statistical significance applies within these utterances and does not establish unseen-speaker generalization.",
        },
        "seed123_training_audit": s123_training_audit,
        "seed123_test_set_metrics": s123_summary_dict,
        "two_seed_comparison_all824": two_seed_table_all824,
        "seed123_paired_statistics_all824": key_stats_123,
        "seed123_error_regime_counts": regime_counts_123,
    }
    (data_dir / "seed123_and_two_seed_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Console digest for immediate verification
    print("=== SEED 123 TEST RESULTS (all_824, ddof=1) ===")
    for _, _, _, c123 in s123_arms_meta:
        r = sum123_df[(sum123_df["condition"] == c123) & (sum123_df["scope"] == "all_824")].iloc[0]
        ep = ckpt_audit_123[c123]["selected_epoch"]
        print(
            f"  {c123:24s} (Ep {ep:2d}): PESQ={r['pesq_wb_mean']:.4f}±{r['pesq_wb_std']:.4f} [med {r['pesq_wb_median']:.4f}] | "
            f"STOI={r['stoi_mean']:.4f}±{r['stoi_std']:.4f} | SI-SDR={r['si_sdr_db_mean']:.4f}±{r['si_sdr_db_std']:.4f} dB | "
            f"DNSMOS SIG/BAK/OVRL={r['dnsmos_sig_mean']:.4f}/{r['dnsmos_bak_mean']:.4f}/{r['dnsmos_ovrl_mean']:.4f}"
        )

    print("\n=== TWO-SEED (42 vs 123) COMPARISON (all_824, ddof=1) ===")
    for m in METRICS:
        print(f"\n[{m}]")
        for _, row in comp_df[(comp_df["scope"] == "all_824") & (comp_df["metric"] == m)].iterrows():
            print(
                f"  {row['loss_arm']:14s}: S42(Ep{row['seed42_selected_epoch']:2d})={row['seed42_mean']:.4f} | "
                f"S123(Ep{row['seed123_selected_epoch']:2d})={row['seed123_mean']:.4f} | "
                f"2-Seed Mean={row['two_seed_mean']:.4f} ± {row['two_seed_sample_sd']:.4f} | "
                f"|diff|={row['abs_diff_between_seeds']:.4f} (S123-S42={row['signed_diff_seed123_minus_seed42']:+.4f}) | "
                f"Rank S42={row['seed42_rank_among_3_losses']} -> S123={row['seed123_rank_among_3_losses']} (2S={row['two_seed_mean_rank']})"
            )

    print("\n=== SEED 123 PRIMARY PAIRED ABLATION STATS (all_824) ===")
    for comp in [
        "l1_only_seed123_vs_combined_loss_seed123",
        "mr_stft_only_seed123_vs_combined_loss_seed123",
        "l1_only_seed123_vs_mr_stft_only_seed123",
        "l1_only_seed123_vs_dns48_zeroshot",
        "mr_stft_only_seed123_vs_dns48_zeroshot",
        "combined_loss_seed123_vs_dns48_zeroshot",
        "l1_only_seed123_vs_l1_only",
        "mr_stft_only_seed123_vs_mrstft_only",
        "combined_loss_seed123_vs_combined_control",
    ]:
        print(f"\n[{comp}]")
        for m in METRICS:
            s = key_stats_123[comp][m]
            ph = s["wilcoxon_p_holm_seed123_54"] if s["wilcoxon_p_holm_seed123_54"] is not None else s["wilcoxon_p_holm_cross_seed18"]
            print(
                f"  {m:12s}: diff={s['mean_diff']:+.4f} CI95={s['ci95']} | winA={s['win_rate_a_pct']:5.1f}% | "
                f"dz={s['cohens_dz']:+.4f} | r_rb={s['rank_biserial_r']:+.4f} | p_holm={ph:.3e}"
            )

    print("\nSeed 123 Regime Counts:", json.dumps(regime_counts_123, indent=2))
    print(f"Saved figure: {fig5_path}")


if __name__ == "__main__":
    main()
