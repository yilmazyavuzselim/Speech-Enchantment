"""Phase 7: Paired Statistical Analysis, Speaker Stratification, Error Analysis & Figures.

Consumes the verified 824-utterance outputs (per_utterance_metrics.csv, training_history.csv)
and generates:
  - experiments/statistical_comparison.csv
  - experiments/error_analysis.csv
  - data/experiment_config.json
  - data/environment_info.json
  - data/experiment_summary.json
  - figures/fig1_training_curves.png
  - figures/fig2_ablation_metrics_comparison.png
  - figures/fig3_tradeoff_and_distributions.png
  - figures/fig4_error_case_spectrograms.png
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Tuple

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy import stats
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.demucs_loader import build_demucs_dns48_architecture

SR = 16000
METRICS = ["pesq_wb", "stoi", "si_sdr_db", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
COND_LABELS = {
    "noisy": "Noisy Input",
    "dns48_zeroshot": "DNS48 Zero-Shot",
    "l1_only": "Exp A: L1 Only",
    "mrstft_only": "Exp B: MR-STFT Only",
    "combined_control": "Exp C: Combined Control",
    "historical_ep14": "Historical Ph3B (Ep 14)",
}
COND_COLORS = {
    "noisy": "#7f8c8d",
    "dns48_zeroshot": "#3498db",
    "l1_only": "#e67e22",
    "mrstft_only": "#9b59b6",
    "combined_control": "#2ecc71",
    "historical_ep14": "#1abc9c",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stratified_bootstrap_ci(
    diffs: np.ndarray,
    speakers: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(speakers)
    if len(uniq) <= 1:
        idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
        means = diffs[idx].mean(axis=1)
    else:
        groups = [diffs[speakers == s] for s in uniq]
        n_total = len(diffs)
        boot_sums = np.zeros(n_boot, dtype=np.float64)
        for g in groups:
            idx = rng.integers(0, len(g), size=(n_boot, len(g)))
            boot_sums += g[idx].sum(axis=1)
        means = boot_sums / n_total
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def paired_stats(a: np.ndarray, b: np.ndarray, speakers: np.ndarray) -> Dict[str, Any]:
    diff = a - b
    n = len(diff)
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    med_diff = float(np.median(diff))
    ci_lo, ci_hi = stratified_bootstrap_ci(diff, speakers, n_boot=10000, seed=42)

    wins_a = int(np.sum(diff > 0))
    losses_a = int(np.sum(diff < 0))
    ties = int(np.sum(diff == 0))
    n_nonzero = wins_a + losses_a
    sign_p = float(stats.binomtest(wins_a, n_nonzero, 0.5).pvalue) if n_nonzero > 0 else 1.0

    # Paired t-test & Cohen's dz
    if sd_diff > 0:
        t_res = stats.ttest_rel(a, b)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        dz = mean_diff / sd_diff
    else:
        t_stat, t_p, dz = 0.0, 1.0, 0.0

    # Wilcoxon signed-rank + rank-biserial r
    nonzero = diff[diff != 0]
    if len(nonzero) > 0:
        w_res = stats.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
        w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        ranks = stats.rankdata(np.abs(nonzero))
        w_plus = float(np.sum(ranks[nonzero > 0]))
        w_minus = float(np.sum(ranks[nonzero < 0]))
        r_rb = (w_plus - w_minus) / (w_plus + w_minus)
    else:
        w_stat, w_p, r_rb = 0.0, 1.0, 0.0

    return {
        "n": n,
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "mean_diff_a_minus_b": round(mean_diff, 4),
        "sd_diff": round(sd_diff, 4),
        "median_diff": round(med_diff, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "wins_a": wins_a,
        "losses_a": losses_a,
        "ties": ties,
        "win_rate_a_pct": round(100.0 * wins_a / n, 2),
        "sign_test_p": sign_p,
        "wilcoxon_stat": round(w_stat, 2),
        "wilcoxon_p": w_p,
        "rank_biserial_r": round(float(r_rb), 4),
        "paired_t_stat": round(t_stat, 4),
        "paired_t_p": t_p,
        "cohens_dz": round(float(dz), 4),
    }


@torch.no_grad()
def enhance_one(model: torch.nn.Module, noisy: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(noisy.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    y = model(x).squeeze(0).squeeze(0).cpu().numpy()[: len(noisy)]
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_demucs_dns48_architecture()
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def acoustic_measurements(clean: np.ndarray, est: np.ndarray) -> Dict[str, float]:
    eps = 1e-8
    rms_c = float(np.sqrt(np.mean(clean ** 2) + eps))
    rms_e = float(np.sqrt(np.mean(est ** 2) + eps))
    rms_ratio_db = 20.0 * np.log10((rms_e + eps) / (rms_c + eps))

    # Silent-frame residual energy (clean RMS < 5% of utterance RMS)
    fl = 320
    nf = len(clean) // fl
    sil_e = []
    for i in range(nf):
        sl = slice(i * fl, (i + 1) * fl)
        if np.sqrt(np.mean(clean[sl] ** 2)) < 0.05 * rms_c:
            sil_e.append(np.mean(est[sl] ** 2))
    sil_db = 10.0 * np.log10(float(np.mean(sil_e)) + eps) if sil_e else -80.0

    # High-frequency (>4 kHz) energy ratio vs clean
    Sc = np.abs(librosa.stft(clean, n_fft=512, hop_length=128)) ** 2
    Se = np.abs(librosa.stft(est, n_fft=512, hop_length=128)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=512)
    hf_mask = freqs >= 4000.0
    hf_ratio_db = 10.0 * np.log10((float(np.sum(Se[hf_mask])) + eps) / (float(np.sum(Sc[hf_mask])) + eps))

    # Waveform Pearson correlation (captures phase/sign alignment)
    corr = float(np.corrcoef(clean, est)[0, 1]) if np.std(est) > eps else 0.0
    return {
        "rms_ratio_vs_clean_db": round(float(rms_ratio_db), 3),
        "silent_frame_energy_db": round(float(sil_db), 2),
        "hf_gt4khz_ratio_vs_clean_db": round(float(hf_ratio_db), 3),
        "waveform_corr": round(corr, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--checkpoints-root", default=REPO_ROOT / "checkpoints" / "phase7", type=Path)
    parser.add_argument("--pretrained-path", default=Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dns48-11decc9d8e3f0998.th", type=Path)
    parser.add_argument("--historical-ckpt", required=True, type=Path)
    parser.add_argument("--phase7-dir", default=REPO_ROOT / "Speech-Ench-Answers" / "Phase_7", type=Path)
    args = parser.parse_args()

    exp_dir = args.phase7_dir / "experiments"
    res_dir = args.phase7_dir / "results"
    data_dir = args.phase7_dir / "data"
    fig_dir = args.phase7_dir / "figures"
    for d in (exp_dir, res_dir, data_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(exp_dir / "per_utterance_metrics.csv")
    df_hist = pd.read_csv(exp_dir / "training_history.csv")
    hist_ph3b = pd.read_csv(REPO_ROOT / "results" / "training_history.csv")
    summary_df = pd.read_csv(exp_dir / "loss_comparison_summary.csv")

    # Pivot by utterance_id for exact alignment
    piv = {}
    for cond in df["condition"].unique():
        piv[cond] = df[df["condition"] == cond].sort_values("utterance_id").reset_index(drop=True)
    ref_ids = piv["combined_control"]["utterance_id"].to_numpy()
    speakers_all = piv["combined_control"]["speaker_id"].to_numpy()
    for cond, sub in piv.items():
        assert np.array_equal(sub["utterance_id"].to_numpy(), ref_ids), f"ID alignment mismatch in {cond}"

    # 1. PAIRED STATISTICAL COMPARISONS
    comparisons = [
        # Primary controlled ablation comparisons
        ("l1_only", "combined_control", "primary_ablation"),
        ("mrstft_only", "combined_control", "primary_ablation"),
        ("l1_only", "mrstft_only", "primary_ablation"),
        # Controlled vs historical Phase 3B Epoch 14
        ("l1_only", "historical_ep14", "vs_historical_ph3b"),
        ("mrstft_only", "historical_ep14", "vs_historical_ph3b"),
        ("combined_control", "historical_ep14", "vs_historical_ph3b"),
        # Controlled arms vs Zero-Shot baseline
        ("l1_only", "dns48_zeroshot", "vs_zeroshot"),
        ("mrstft_only", "dns48_zeroshot", "vs_zeroshot"),
        ("combined_control", "dns48_zeroshot", "vs_zeroshot"),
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
    # Apply Holm-Bonferroni correction across the 54 overall (all_824) tests (9 pairs x 6 metrics)
    # AND separately within the 18 primary_ablation all_824 tests (3 pairs x 6 metrics)
    stat_df["wilcoxon_p_holm_all54"] = np.nan
    stat_df["paired_t_p_holm_all54"] = np.nan
    stat_df["wilcoxon_p_holm_primary18"] = np.nan

    m_all = stat_df["scope"] == "all_824"
    stat_df.loc[m_all, "wilcoxon_p_holm_all54"] = holm_bonferroni(stat_df.loc[m_all, "wilcoxon_p"].tolist())
    stat_df.loc[m_all, "paired_t_p_holm_all54"] = holm_bonferroni(stat_df.loc[m_all, "paired_t_p"].tolist())

    m_prim = (stat_df["scope"] == "all_824") & (stat_df["family"] == "primary_ablation")
    stat_df.loc[m_prim, "wilcoxon_p_holm_primary18"] = holm_bonferroni(stat_df.loc[m_prim, "wilcoxon_p"].tolist())

    stat_df.to_csv(exp_dir / "statistical_comparison.csv", index=False)
    print(f"Saved statistical_comparison.csv ({len(stat_df)} rows).")

    # 2. ERROR ANALYSIS ACROSS 4 DISAGREEMENT REGIMES
    zs = piv["dns48_zeroshot"]
    l1 = piv["l1_only"]
    mr = piv["mrstft_only"]
    cb = piv["combined_control"]

    wide = pd.DataFrame({
        "utterance_id": ref_ids,
        "speaker_id": speakers_all,
        "noise_type": cb["noise_type"].to_numpy(),
        "snr_db": cb["snr_db"].to_numpy(),
        "duration_sec": cb["duration_sec"].to_numpy(),
        "zs_pesq": zs["pesq_wb"].to_numpy(),
        "zs_stoi": zs["stoi"].to_numpy(),
        "zs_sisdr": zs["si_sdr_db"].to_numpy(),
        "l1_pesq": l1["pesq_wb"].to_numpy(),
        "l1_stoi": l1["stoi"].to_numpy(),
        "l1_sisdr": l1["si_sdr_db"].to_numpy(),
        "l1_ovrl": l1["dnsmos_ovrl"].to_numpy(),
        "mr_pesq": mr["pesq_wb"].to_numpy(),
        "mr_stoi": mr["stoi"].to_numpy(),
        "mr_sisdr": mr["si_sdr_db"].to_numpy(),
        "mr_ovrl": mr["dnsmos_ovrl"].to_numpy(),
        "cb_pesq": cb["pesq_wb"].to_numpy(),
        "cb_stoi": cb["stoi"].to_numpy(),
        "cb_sisdr": cb["si_sdr_db"].to_numpy(),
        "cb_ovrl": cb["dnsmos_ovrl"].to_numpy(),
    })

    # Regime flags
    # R1: L1 improves vs Zero-Shot while MR-STFT degrades vs Zero-Shot (on SI-SDR, and also check PESQ)
    r1_sisdr = (wide["l1_sisdr"] > wide["zs_sisdr"]) & (wide["mr_sisdr"] < wide["zs_sisdr"])
    r1_pesq = (wide["l1_pesq"] > wide["zs_pesq"]) & (wide["mr_pesq"] < wide["zs_pesq"])
    # R2: MR-STFT improves vs Zero-Shot while L1 degrades vs Zero-Shot (on PESQ or STOI)
    r2_pesq = (wide["mr_pesq"] > wide["zs_pesq"]) & (wide["l1_pesq"] < wide["zs_pesq"])
    r2_stoi = (wide["mr_stoi"] > wide["zs_stoi"]) & (wide["l1_stoi"] < wide["zs_stoi"])
    # R3: Combined strictly outperforms both L1 and MR-STFT (simultaneously on PESQ & STOI, and check all 3)
    r3_all3 = (
        (wide["cb_pesq"] > wide["l1_pesq"]) & (wide["cb_pesq"] > wide["mr_pesq"])
        & (wide["cb_stoi"] > wide["l1_stoi"]) & (wide["cb_stoi"] > wide["mr_stoi"])
        & (wide["cb_sisdr"] > wide["l1_sisdr"]) & (wide["cb_sisdr"] > wide["mr_sisdr"])
    )
    r3_pesq_stoi = (
        (wide["cb_pesq"] > wide["l1_pesq"]) & (wide["cb_pesq"] > wide["mr_pesq"])
        & (wide["cb_stoi"] > wide["l1_stoi"]) & (wide["cb_stoi"] > wide["mr_stoi"])
    )
    # R4: Both individual losses strictly outperform Combined (on PESQ & STOI or PESQ & SI-SDR)
    r4_pesq_stoi = (
        (wide["l1_pesq"] > wide["cb_pesq"]) & (wide["mr_pesq"] > wide["cb_pesq"])
        & (wide["l1_stoi"] > wide["cb_stoi"]) & (wide["mr_stoi"] > wide["cb_stoi"])
    )
    r4_pesq = (wide["l1_pesq"] > wide["cb_pesq"]) & (wide["mr_pesq"] > wide["cb_pesq"])
    r4_all3 = (
        (wide["l1_pesq"] > wide["cb_pesq"]) & (wide["mr_pesq"] > wide["cb_pesq"])
        & (wide["l1_stoi"] > wide["cb_stoi"]) & (wide["mr_stoi"] > wide["cb_stoi"])
        & (wide["l1_sisdr"] > wide["cb_sisdr"]) & (wide["mr_sisdr"] > wide["cb_sisdr"])
    )

    regime_counts = {
        "L1_improves_MRSTFT_degrades_on_SISDR_vs_ZS": int(r1_sisdr.sum()),
        "L1_improves_MRSTFT_degrades_on_PESQ_vs_ZS": int(r1_pesq.sum()),
        "MRSTFT_improves_L1_degrades_on_PESQ_vs_ZS": int(r2_pesq.sum()),
        "MRSTFT_improves_L1_degrades_on_STOI_vs_ZS": int(r2_stoi.sum()),
        "Combined_beats_both_on_PESQ_and_STOI": int(r3_pesq_stoi.sum()),
        "Combined_beats_both_on_all3_PESQ_STOI_SISDR": int(r3_all3.sum()),
        "Both_beat_Combined_on_PESQ": int(r4_pesq.sum()),
        "Both_beat_Combined_on_PESQ_and_STOI": int(r4_pesq_stoi.sum()),
        "Both_beat_Combined_on_all3_PESQ_STOI_SISDR": int(r4_all3.sum()),
    }
    print("Error regime counts:", json.dumps(regime_counts, indent=2))

    # Pick top 4 representative examples from each of the 4 requested regimes (16 total)
    c1 = wide[r1_sisdr].assign(score=lambda d: (d["l1_sisdr"] - d["mr_sisdr"]) + 2.0 * (d["l1_pesq"] - d["mr_pesq"])).sort_values("score", ascending=False).head(4)
    c2_pool = wide[r2_pesq] if r2_pesq.sum() >= 4 else wide[(wide["mr_pesq"] > wide["zs_pesq"]) & (wide["mr_pesq"] - wide["l1_pesq"] > 0.25)]
    c2 = c2_pool.assign(score=lambda d: (d["mr_pesq"] - d["l1_pesq"]) + 5.0 * (d["mr_stoi"] - d["l1_stoi"])).sort_values("score", ascending=False).head(4)
    c3_pool = wide[r3_all3] if r3_all3.sum() >= 4 else wide[r3_pesq_stoi]
    c3 = c3_pool.assign(score=lambda d: (d["cb_pesq"] - np.maximum(d["l1_pesq"], d["mr_pesq"])) + 0.2 * (d["cb_sisdr"] - np.maximum(d["l1_sisdr"], d["mr_sisdr"]))).sort_values("score", ascending=False).head(4)
    c4_pool = wide[r4_pesq_stoi] if r4_pesq_stoi.sum() >= 4 else wide[r4_pesq]
    c4 = c4_pool.assign(score=lambda d: np.minimum(d["l1_pesq"], d["mr_pesq"]) - d["cb_pesq"]).sort_values("score", ascending=False).head(4)

    selected_regimes = [
        ("L1_improves_MRSTFT_degrades", c1),
        ("MRSTFT_improves_L1_degrades", c2),
        ("Combined_outperforms_both", c3),
        ("Both_outperform_Combined", c4),
    ]

    # Run targeted inference on ONLY these <=16 representative utterances for direct waveform/spectral diagnostics
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {
        "l1_only": load_model(args.checkpoints_root / "l1_only" / "best_val_pesq.th", device),
        "mrstft_only": load_model(args.checkpoints_root / "mrstft_only" / "best_val_pesq.th", device),
        "combined_control": load_model(args.checkpoints_root / "combined_control" / "best_val_pesq.th", device),
    }

    manifest_map = pd.read_csv(REPO_ROOT / "manifests" / "test_manifest.csv").set_index("utterance_id")
    error_rows = []
    fig4_cases = []

    for regime_name, sub_df in selected_regimes:
        for rank_i, (_, r) in enumerate(sub_df.iterrows()):
            uid = r["utterance_id"]
            mrow = manifest_map.loc[uid]
            clean, _ = sf.read(args.data_dir / mrow["clean_rel_path"], dtype="float32")
            noisy, _ = sf.read(args.data_dir / mrow["noisy_rel_path"], dtype="float32")
            est_l1 = enhance_one(models["l1_only"], noisy, device)
            est_mr = enhance_one(models["mrstft_only"], noisy, device)
            est_cb = enhance_one(models["combined_control"], noisy, device)

            m_l1 = acoustic_measurements(clean, est_l1)
            m_mr = acoustic_measurements(clean, est_mr)
            m_cb = acoustic_measurements(clean, est_cb)

            if rank_i == 0:
                fig4_cases.append((regime_name, uid, r, clean, noisy, est_l1, est_mr, est_cb))

            # Strictly factual observation summary (separating observations from hypotheses)
            obs = (
                f"PESQ(ZS={r['zs_pesq']:.2f}, L1={r['l1_pesq']:.2f}, MR={r['mr_pesq']:.2f}, CB={r['cb_pesq']:.2f}); "
                f"SI-SDR(ZS={r['zs_sisdr']:.2f}, L1={r['l1_sisdr']:.2f}, MR={r['mr_sisdr']:.2f}, CB={r['cb_sisdr']:.2f} dB); "
                f"HF>4kHz ratio vs clean(L1={m_l1['hf_gt4khz_ratio_vs_clean_db']:+.2f}, "
                f"MR={m_mr['hf_gt4khz_ratio_vs_clean_db']:+.2f}, CB={m_cb['hf_gt4khz_ratio_vs_clean_db']:+.2f} dB); "
                f"Corr(L1={m_l1['waveform_corr']:.3f}, MR={m_mr['waveform_corr']:.3f}, CB={m_cb['waveform_corr']:.3f})."
            )
            error_rows.append({
                "regime": regime_name,
                "utterance_id": uid,
                "speaker_id": r["speaker_id"],
                "noise_type": r["noise_type"],
                "snr_db": float(r["snr_db"]),
                "duration_sec": round(float(r["duration_sec"]), 3),
                "zs_pesq": round(float(r["zs_pesq"]), 4),
                "l1_pesq": round(float(r["l1_pesq"]), 4),
                "mrstft_pesq": round(float(r["mr_pesq"]), 4),
                "combined_pesq": round(float(r["cb_pesq"]), 4),
                "zs_stoi": round(float(r["zs_stoi"]), 4),
                "l1_stoi": round(float(r["l1_stoi"]), 4),
                "mrstft_stoi": round(float(r["mr_stoi"]), 4),
                "combined_stoi": round(float(r["cb_stoi"]), 4),
                "zs_sisdr_db": round(float(r["zs_sisdr"]), 4),
                "l1_sisdr_db": round(float(r["l1_sisdr"]), 4),
                "mrstft_sisdr_db": round(float(r["mr_sisdr"]), 4),
                "combined_sisdr_db": round(float(r["cb_sisdr"]), 4),
                "l1_hf_ratio_db": m_l1["hf_gt4khz_ratio_vs_clean_db"],
                "mrstft_hf_ratio_db": m_mr["hf_gt4khz_ratio_vs_clean_db"],
                "combined_hf_ratio_db": m_cb["hf_gt4khz_ratio_vs_clean_db"],
                "l1_silent_energy_db": m_l1["silent_frame_energy_db"],
                "mrstft_silent_energy_db": m_mr["silent_frame_energy_db"],
                "combined_silent_energy_db": m_cb["silent_frame_energy_db"],
                "l1_waveform_corr": m_l1["waveform_corr"],
                "mrstft_waveform_corr": m_mr["waveform_corr"],
                "combined_waveform_corr": m_cb["waveform_corr"],
                "direct_observations": obs,
            })

    err_df = pd.DataFrame(error_rows)
    err_df.to_csv(exp_dir / "error_analysis.csv", index=False)
    print(f"Saved error_analysis.csv ({len(err_df)} representative utterances).")

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # 3. PUBLICATION-QUALITY FIGURES
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    # --- FIG 1: Training & Validation Trajectories (4 panels) ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    arms_plot = [
        ("l1_only", "Exp A: L1 Only", "#e67e22", "o"),
        ("mrstft_only", "Exp B: MR-STFT Only", "#9b59b6", "s"),
        ("combined_control", "Exp C: Combined Control", "#2ecc71", "^"),
    ]
    for arm, lbl, col, mk in arms_plot:
        sub = df_hist[df_hist["arm"] == arm].sort_values("epoch")
        axes[0, 0].plot(sub["epoch"], sub["val_pesq_mean"], marker=mk, color=col, lw=2, ms=4.5, label=lbl)
        axes[0, 1].plot(sub["epoch"], sub["val_stoi_mean"], marker=mk, color=col, lw=2, ms=4.5, label=lbl)
        axes[1, 0].plot(sub["epoch"], sub["val_raw_l1_loss"], marker=mk, color=col, lw=2, ms=4.5, label=lbl)
        axes[1, 1].plot(sub["epoch"], sub["val_raw_mag_loss"], marker=mk, color=col, lw=2, ms=4.5, label=lbl)

    # Overlay historical Phase 3B (Colab L4) dashed reference
    axes[0, 0].plot(hist_ph3b["epoch"], hist_ph3b["val_pesq_mean"], "--", color="#1abc9c", lw=1.6, label="Historical Ph3B (Colab L4)")
    axes[0, 1].plot(hist_ph3b["epoch"], hist_ph3b["val_stoi_mean"], "--", color="#1abc9c", lw=1.6, label="Historical Ph3B (Colab L4)")
    axes[1, 0].plot(hist_ph3b["epoch"], hist_ph3b["val_l1_loss"], "--", color="#1abc9c", lw=1.6, label="Historical Ph3B (Colab L4)")
    axes[1, 1].plot(hist_ph3b["epoch"], hist_ph3b["val_mag_loss"], "--", color="#1abc9c", lw=1.6, label="Historical Ph3B (Colab L4)")

    titles = [
        ("(a) Validation Wideband PESQ (770 utts)", "PESQ (WB)"),
        ("(b) Validation STOI (770 utts)", "STOI"),
        ("(c) Validation Raw Waveform L1 Loss", "Raw L1 Loss"),
        ("(d) Validation Raw Log-Magnitude STFT Loss", "Raw STFT Mag Loss"),
    ]
    for ax, (t, yl) in zip(axes.flat, titles):
        ax.set_title(t, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(yl)
        ax.set_xticks(range(0, 16, 1))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.suptitle("Phase 7 Controlled Loss Ablation: Validation Trajectories (Seed = 42, Pretrained DNS48 Init)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig1_training_curves.png", dpi=300)
    plt.close(fig)

    # --- FIG 2: Multi-Metric Bar Comparison (6 Conditions, Overall + Speaker Markers) ---
    cond_order = ["noisy", "dns48_zeroshot", "l1_only", "mrstft_only", "combined_control", "historical_ep14"]
    short_labels = ["Noisy", "Zero-Shot", "L1 Only\n(Ep 14)", "MR-STFT\nOnly (Ep 14)", "Combined\nCtrl (Ep 9)", "Hist. Ph3B\n(Ep 14)"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    panel_specs = [
        ("pesq_wb", "(a) Wideband PESQ (Higher is Better)", "PESQ (WB)", (1.6, 3.30)),
        ("stoi", "(b) STOI (Higher is Better)", "STOI", (0.90, 0.968)),
        ("si_sdr_db", "(c) SI-SDR in dB (Higher is Better)", "SI-SDR (dB)", (6.0, 21.8)),
        ("dnsmos_ovrl", "(d) DNSMOS P.835 OVRL (Higher is Better)", "DNSMOS OVRL", (2.4, 3.38)),
    ]
    x = np.arange(len(cond_order))
    for ax, (m, title, ylab, ylim) in zip(axes.flat, panel_specs):
        means = [float(summary_df[(summary_df["condition"] == c) & (summary_df["scope"] == "all_824")][f"{m}_mean"].iloc[0]) for c in cond_order]
        p232 = [float(summary_df[(summary_df["condition"] == c) & (summary_df["scope"] == "speaker_p232")][f"{m}_mean"].iloc[0]) for c in cond_order]
        p257 = [float(summary_df[(summary_df["condition"] == c) & (summary_df["scope"] == "speaker_p257")][f"{m}_mean"].iloc[0]) for c in cond_order]
        bars = ax.bar(x, means, width=0.58, color=[COND_COLORS[c] for c in cond_order], edgecolor="#2c3e50", linewidth=0.8, alpha=0.88)
        ax.scatter(x - 0.14, p232, color="#1a252f", marker="D", s=26, zorder=5, label="p232 mean (n=393)")
        ax.scatter(x + 0.14, p257, color="#c0392b", marker="o", s=26, zorder=5, label="p257 mean (n=431)")
        for b, val, v232 in zip(bars, means, p232):
            top_y = max(val, v232) + (ylim[1] - ylim[0]) * 0.032
            ax.text(b.get_x() + b.get_width() / 2.0, top_y, f"{val:.4f}" if m != "si_sdr_db" else f"{val:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylab)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    fig.suptitle("Phase 7 Test-Set Evaluation Across 824 Locked Utterances (Two Fixed Speakers: p232, p257)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig2_ablation_metrics_comparison.png", dpi=300)
    plt.close(fig)

    # --- FIG 3: Perceptual vs Waveform Trade-Off (Pareto) + Paired Delta Distributions ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    pareto_conds = ["dns48_zeroshot", "l1_only", "mrstft_only", "combined_control", "historical_ep14"]
    offsets = {
        "dns48_zeroshot": (18, 6),
        "l1_only": (-95, -52),
        "mrstft_only": (-15, 22),
        "combined_control": (-135, -36),
        "historical_ep14": (24, 16),
    }
    for c in pareto_conds:
        row_s = summary_df[(summary_df["condition"] == c) & (summary_df["scope"] == "all_824")].iloc[0]
        px, py = float(row_s["si_sdr_db_mean"]), float(row_s["pesq_wb_mean"])
        ax1.scatter(px, py, s=155, color=COND_COLORS[c], edgecolor="#1a252f", linewidth=1.2, zorder=5)
        ox, oy = offsets[c]
        ax1.annotate(
            f"{COND_LABELS[c]}\n({px:.2f} dB, {py:.4f})",
            xy=(px, py), xytext=(ox, oy), textcoords="offset points",
            fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COND_COLORS[c], alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=COND_COLORS[c], lw=1.0),
        )
    ax1.axvline(18.2466, color="#3498db", linestyle=":", alpha=0.6, label="Zero-Shot SI-SDR (18.25 dB)")
    ax1.axhline(2.5203, color="#3498db", linestyle="--", alpha=0.45, label="Zero-Shot PESQ (2.5203)")
    ax1.set_xlim(17.72, 19.12)
    ax1.set_ylim(2.45, 3.04)
    ax1.set_xlabel("Waveform Fidelity: Mean SI-SDR (dB)")
    ax1.set_ylabel("Perceptual Quality: Mean Wideband PESQ")
    ax1.set_title("(a) Perceptual Quality vs. Waveform Fidelity Trade-Off", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8)

    # Paired delta distributions (Combined - L1, Combined - MR-STFT, MR-STFT - L1) on SI-SDR & PESQ
    d_pesq_mr_l1 = wide["mr_pesq"] - wide["l1_pesq"]
    d_pesq_cb_l1 = wide["cb_pesq"] - wide["l1_pesq"]
    d_sisdr_cb_mr = wide["cb_sisdr"] - wide["mr_sisdr"]
    d_sisdr_l1_mr = wide["l1_sisdr"] - wide["mr_sisdr"]
    bp = ax2.boxplot(
        [d_pesq_mr_l1, d_pesq_cb_l1, d_sisdr_cb_mr / 5.0, d_sisdr_l1_mr / 5.0],
        tick_labels=["ΔPESQ\n(MR − L1)", "ΔPESQ\n(Comb − L1)", "ΔSI-SDR / 5\n(Comb − MR)", "ΔSI-SDR / 5\n(L1 − MR)"],
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#1a252f", linewidth=2),
    )
    for patch, col in zip(bp["boxes"], ["#9b59b6", "#2ecc71", "#2ecc71", "#e67e22"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax2.axhline(0.0, color="#c0392b", linestyle="--", linewidth=1.2)
    ax2.set_ylabel("Paired Per-Utterance Difference (PESQ units; SI-SDR scaled ÷5)")
    ax2.set_title("(b) Paired Per-Utterance Effect Distributions (N = 824)", fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.suptitle("Complementary Mechanisms of Time-Domain L1 and Multi-Resolution STFT Losses", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "fig3_tradeoff_and_distributions.png", dpi=300)
    plt.close(fig)

    # --- FIG 4: 4-Regime Representative Spectrogram Diagnostics ---
    fig, axes = plt.subplots(4, 4, figsize=(15, 11))
    regime_titles = {
        "L1_improves_MRSTFT_degrades": "Regime 1:\nL1 ↑, MR-STFT ↓\n(SI-SDR)",
        "MRSTFT_improves_L1_degrades": "Regime 2:\nMR-STFT ↑, L1 ↓\n(PESQ)",
        "Combined_outperforms_both": "Regime 3:\nCombined > Both",
        "Both_outperform_Combined": "Regime 4:\nBoth > Combined",
    }
    for row_idx, (rname, uid, r, clean, noisy, est_l1, est_mr, est_cb) in enumerate(fig4_cases):
        cols = [
            (clean, f"Clean ({uid}, {r['noise_type']}, {r['snr_db']:.1f} dB)"),
            (est_l1, f"L1 Only\nPESQ={r['l1_pesq']:.2f} | SI-SDR={r['l1_sisdr']:.1f} dB"),
            (est_mr, f"MR-STFT Only\nPESQ={r['mr_pesq']:.2f} | SI-SDR={r['mr_sisdr']:.1f} dB"),
            (est_cb, f"Combined Ctrl\nPESQ={r['cb_pesq']:.2f} | SI-SDR={r['cb_sisdr']:.1f} dB"),
        ]
        for col_idx, (wav, title) in enumerate(cols):
            ax = axes[row_idx, col_idx]
            S = librosa.amplitude_to_db(np.abs(librosa.stft(wav, n_fft=512, hop_length=128)), ref=np.max)
            librosa.display.specshow(S, sr=SR, hop_length=128, x_axis="time", y_axis="hz", cmap="magma", vmin=-80, vmax=0, ax=ax)
            ax.set_title(title, fontsize=8.5, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{regime_titles[rname]}\nFreq (Hz)", fontsize=7.8)
            else:
                ax.set_ylabel("")
            if row_idx < 3:
                ax.set_xlabel("")
    fig.suptitle("Phase 7 Error Analysis: Log-Magnitude Spectrograms Across Four Disagreement Regimes", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(fig_dir / "fig4_error_case_spectrograms.png", dpi=300)
    plt.close(fig)
    print("Saved all 4 publication-quality figures to figures/.")

    # =========================================================================
    # 4. STRUCTURED JSON ARTIFACTS (data/)
    # =========================================================================
    arm_configs = {}
    arm_summaries = {}
    for arm in ["l1_only", "mrstft_only", "combined_control"]:
        arm_configs[arm] = json.load(open(args.checkpoints_root / arm / "run_config.json", encoding="utf-8"))
        s = json.load(open(args.checkpoints_root / arm / "training_summary.json", encoding="utf-8"))
        arm_summaries[arm] = {k: v for k, v in s.items() if k != "history"}

    experiment_config = {
        "phase": "Phase 7 - Controlled Loss Function Ablation Study",
        "project_root": str(REPO_ROOT),
        "repository": "yilmazyavuzselim/Speech-Enchantment",
        "branch": "main",
        "pretrained_initialization": {
            "name": "facebookresearch/denoiser dns48",
            "path": str(args.pretrained_path.resolve()),
            "size_bytes": args.pretrained_path.stat().st_size,
            "sha256": sha256_file(args.pretrained_path),
        },
        "historical_reference": {
            "name": "Phase 3B Epoch 14 Combined Fine-Tuned (Colab NVIDIA L4)",
            "path": str(args.historical_ckpt.resolve()),
            "size_bytes": args.historical_ckpt.stat().st_size,
            "sha256": sha256_file(args.historical_ckpt),
        },
        "shared_hyperparameters": {
            "seed": 42,
            "deterministic_cudnn": True,
            "epochs": 15,
            "batch_size": 16,
            "batches_per_epoch": 767,
            "optimizer": "Adam",
            "lr": 5e-5,
            "betas": [0.9, 0.999],
            "weight_decay": 0.0,
            "lr_scheduler": None,
            "grad_clip_max_norm": 5.0,
            "sample_rate": 16000,
            "segment_seconds": 4.0,
            "stride_seconds": 2.0,
            "pad": True,
            "mrstft_fft_sizes": [1024, 2048, 512],
            "mrstft_hop_sizes": [120, 240, 50],
            "mrstft_win_lengths": [600, 1200, 240],
            "checkpoint_selection_criterion": "highest_validation_wideband_pesq (best_val_pesq.th)",
        },
        "dataset_splits": {
            "dataset": "Edinburgh VoiceBank-DEMAND (16 kHz resampled)",
            "train_utterances": 10802,
            "train_speakers": 26,
            "train_windowed_chunks": 12272,
            "val_utterances": 770,
            "val_speakers": ["p226", "p287"],
            "test_utterances": 824,
            "test_speakers": ["p232", "p257"],
            "speaker_overlap": 0,
        },
        "arms": arm_configs,
    }
    with open(data_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=2)

    import scipy as sp_mod
    import pesq as pesq_mod
    import pystoi as pystoi_mod
    environment_info = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        "packages": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": sp_mod.__version__,
            "librosa": librosa.__version__,
            "onnxruntime": ort.__version__,
            "soundfile": sf.__version__,
            "pesq": getattr(pesq_mod, "__version__", "0.0.4 (conda-forge cp311-win_amd64)"),
            "pystoi": getattr(pystoi_mod, "__version__", "0.4.1"),
            "matplotlib": matplotlib.__version__,
        },
        "sd_convention": "unbiased sample SD (ddof=1, N-1)",
    }
    with open(data_dir / "environment_info.json", "w", encoding="utf-8") as f:
        json.dump(environment_info, f, indent=2)

    # Single-source-of-truth experiment_summary.json
    test_summary_dict = {}
    for _, row in summary_df.iterrows():
        c, sc = row["condition"], row["scope"]
        test_summary_dict.setdefault(c, {})[sc] = {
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

    key_stats = {}
    for _, row in stat_df[stat_df["scope"] == "all_824"].iterrows():
        comp = row["comparison"]
        key_stats.setdefault(comp, {})[row["metric"]] = {
            "mean_diff": float(row["mean_diff_a_minus_b"]),
            "median_diff": float(row["median_diff"]),
            "ci95": [float(row["ci95_low"]), float(row["ci95_high"])],
            "win_rate_a_pct": float(row["win_rate_a_pct"]),
            "wilcoxon_p": float(row["wilcoxon_p"]),
            "wilcoxon_p_holm_all54": float(row["wilcoxon_p_holm_all54"]),
            "wilcoxon_p_holm_primary18": None if pd.isna(row["wilcoxon_p_holm_primary18"]) else float(row["wilcoxon_p_holm_primary18"]),
            "rank_biserial_r": float(row["rank_biserial_r"]),
            "cohens_dz": float(row["cohens_dz"]),
        }

    experiment_summary = {
        "phase": "Phase 7 - Controlled Loss Function Ablation Study",
        "status": "COMPLETED",
        "training_summaries": arm_summaries,
        "test_set_metrics": test_summary_dict,
        "paired_statistical_comparisons_all824": key_stats,
        "error_regime_counts": regime_counts,
        "scope_note": "All 824 test utterances originate from two fixed speakers (p232: n=393, p257: n=431). Statistical significance applies to paired utterance differences within these two speakers and does not establish speaker-independent population generalization.",
    }
    with open(data_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(experiment_summary, f, indent=2)

    print("Saved experiment_config.json, environment_info.json, and experiment_summary.json.")
    print("\n=== PRIMARY ABLATION KEY NUMBERS (all_824) ===")
    for comp in ["l1_only_vs_combined_control", "mrstft_only_vs_combined_control", "l1_only_vs_mrstft_only", "combined_control_vs_historical_ep14"]:
        print(f"\n[{comp}]")
        for m in ["pesq_wb", "stoi", "si_sdr_db", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]:
            s = key_stats[comp][m]
            print(f"  {m:12s}: diff={s['mean_diff']:+.4f} CI95={s['ci95']} | winA={s['win_rate_a_pct']:5.1f}% | dz={s['cohens_dz']:+.4f} | r_rb={s['rank_biserial_r']:+.4f} | p_holm={s['wilcoxon_p_holm_all54']:.3e}")


if __name__ == "__main__":
    main()
