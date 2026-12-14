"""Phase 6B: Generates publication-quality figures from verified Phase 6B CSV outputs
and creates the structured error_analysis.csv table.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASE6B = Path(__file__).resolve().parents[1]
EXP_DIR = PHASE6B / "experiments"
FIG_DIR = PHASE6B / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def build_error_analysis_csv():
    diag = pd.read_csv(EXP_DIR / "error_analysis_acoustic_diagnostics.csv")
    per_utt = pd.read_csv(EXP_DIR / "per_utterance_metrics.csv")
    piv = per_utt.pivot(index="utterance_id", columns="condition", values=["pesq_wb", "stoi", "si_sdr_db", "dnsmos_ovrl"])

    cat_map = {
        "p257_083": ("Both Improved (Top ZS Rescue)", "Severe zero-shot over-suppression rescued; RMS matches clean (+0.01 dB), +3.86 dB SI-SDR"),
        "p257_158": ("Both Improved (Office Gain)", "Strong PESQ/STOI recovery despite +35.3 dB silent residual vs ZS (mild noise preserved natural speech)"),
        "p257_067": ("PESQ Degraded / STOI Improved", "Short clip (1.75 s); fine-tuned improved STOI (+0.012) & SI-SDR (+1.31 dB) yet PESQ dropped -1.362"),
        "p257_335": ("PESQ Improved / STOI Degraded", "Short clip (1.58 s, 2.5 dB); +6.64 dB onset energy leakage in first 250 ms & -5.43 dB SI-SDR drop"),
        "p232_242": ("Both Degraded", "Short clip (1.72 s, cafe 2.5 dB); +7.84 dB residual silent noise & +2.95 dB onset leakage"),
        "p232_048": ("PESQ Improved / STOI Degraded", "Short clip (1.82 s, bus 2.5 dB); +6.23 dB onset/silent residual & -7.92 dB SI-SDR yet PESQ +0.751"),
        "p232_187": ("PESQ Improved / STOI Degraded", "Short clip (1.37 s, psquare 17.5 dB); +3.48 dB onset leakage, STOI -0.050 while PESQ +0.614"),
        "p257_427": ("Both Degraded", "Short clip (1.92 s, cafe 2.5 dB); +9.48 dB onset leakage & +5.86 dB silent residual noise"),
        "p257_239": ("PESQ Degraded / STOI Improved", "2.00 s office 2.5 dB; +21.39 dB silent-frame residual penalized by PESQ (-0.387) while STOI gained +0.096"),
        "p257_407": ("PESQ Degraded / STOI Improved", "2.52 s bus 2.5 dB; +35.53 dB silent residual & +6.55 dB onset leakage hurt PESQ (-0.778) while STOI +0.076"),
        "p232_023": ("Both Improved (Demo 2.5 dB)", "Long clip (9.77 s, psquare 2.5 dB); consistent PESQ (+0.238) and STOI (+0.0004) gain"),
        "p257_008": ("Both Improved (Demo 7.5 dB)", "5.58 s cafe 7.5 dB; balanced PESQ (+0.299), STOI (+0.021), and SI-SDR (+0.435 dB) gains"),
        "p232_012": ("Both Improved (Demo 12.5 dB)", "4.34 s living 12.5 dB; strong PESQ (+0.427) and STOI (+0.009) improvement"),
        "p257_014": ("Both Improved (Demo 17.5 dB)", "3.69 s office 17.5 dB; +4.85 dB SI-SDR and -5.51 dB lower silent residual noise than ZS"),
    }

    rows = []
    for _, r in diag.iterrows():
        uid = r["utterance_id"]
        cat, interp = cat_map.get(uid, ("Representative", "Acoustic diagnostic measured"))
        rows.append({
            "utterance_id": uid,
            "category": cat,
            "speaker_id": r["speaker_id"],
            "noise_type": r["noise_type"],
            "snr_db": r["snr_db"],
            "duration_sec": r["duration_sec"],
            "zs_pesq": round(float(piv.loc[uid, ("pesq_wb", "dns48_zeroshot")]), 4),
            "ft_pesq": round(float(piv.loc[uid, ("pesq_wb", "dns48_finetuned")]), 4),
            "delta_pesq": r["delta_pesq"],
            "zs_stoi": round(float(piv.loc[uid, ("stoi", "dns48_zeroshot")]), 4),
            "ft_stoi": round(float(piv.loc[uid, ("stoi", "dns48_finetuned")]), 4),
            "delta_stoi": r["delta_stoi"],
            "delta_si_sdr_db": r["delta_si_sdr_db"],
            "delta_dnsmos_ovrl": round(float(piv.loc[uid, ("dnsmos_ovrl", "dns48_finetuned")] - piv.loc[uid, ("dnsmos_ovrl", "dns48_zeroshot")]), 4),
            "rms_ratio_ft_vs_clean_db": r["rms_ratio_ft_vs_clean_db"],
            "onset_250ms_ratio_ft_db": r["onset_250ms_ratio_ft_db"],
            "silent_residual_ft_vs_zs_db": r["silent_residual_ft_vs_zs_db"],
            "observed_mechanism_and_interpretation": interp,
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(EXP_DIR / "error_analysis.csv", index=False)
    print(f"Wrote {EXP_DIR / 'error_analysis.csv'} ({len(df_out)} rows)")


def plot_phase6b_multimetric_and_rtf():
    m_df = pd.read_csv(EXP_DIR / "metrics_summary.csv")
    mod_df = pd.read_csv(EXP_DIR / "modern_models_comparison.csv")
    rtf_df = pd.read_csv(EXP_DIR / "inference_benchmark.csv")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#334155"})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=260)

    # Combine 6 models for SI-SDR and DNSMOS
    labels = ["Noisy", "Spec.\nGate", "DNS48\nZS", "DNS48\nFT", "DFNet3\n(Causal)", "MetricGAN+\n(Non-C)"]
    sisdr_vals = list(m_df["si_sdr_mean_db"]) + list(mod_df["si_sdr_mean_db"])
    sig_vals = list(m_df["dnsmos_sig_mean"]) + list(mod_df["dnsmos_sig_mean"])
    bak_vals = list(m_df["dnsmos_bak_mean"]) + list(mod_df["dnsmos_bak_mean"])
    ovrl_vals = list(m_df["dnsmos_ovrl_mean"]) + list(mod_df["dnsmos_ovrl_mean"])
    colors = ["#64748B", "#DC2626", "#0284C7", "#059669", "#7C3AED", "#D97706"]

    # Panel (a): SI-SDR (dB)
    ax = axes[0]
    bars = ax.bar(range(len(labels)), sisdr_vals, color=colors, width=0.62, edgecolor="#1E293B", linewidth=0.6)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Mean SI-SDR (dB)", fontweight="bold")
    ax.set_title("(a) SI-SDR Across 6 Systems (N = 824)", fontweight="bold", pad=8)
    ax.set_ylim(0, 22.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    for b, v in zip(bars, sisdr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel (b): DNSMOS P.835 (SIG, BAK, OVRL)
    ax = axes[1]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, sig_vals, width=w, label="SIG (Speech)", color="#0284C7")
    ax.bar(x, bak_vals, width=w, label="BAK (Background)", color="#D97706")
    ax.bar(x + w, ovrl_vals, width=w, label="OVRL (Overall)", color="#059669")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("DNSMOS P.835 Score (1–5)", fontweight="bold")
    ax.set_title("(b) Non-Intrusive DNSMOS P.835 (N = 824)", fontweight="bold", pad=8)
    ax.set_ylim(2.2, 4.55)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, framealpha=0.92)

    # Panel (c): RTF (Offline vs. 1-Frame Streaming on GPU & CPU)
    ax = axes[2]
    rtf_labels = ["GPU\nOffline", "CPU\nOffline", "GPU\nStream (16ms)", "CPU\nStream (16ms)"]
    order_keys = [
        ("offline_full_utterance", "CUDA"),
        ("offline_full_utterance", "CPU"),
        ("streaming_chunk_streamer_1frame", "CUDA"),
        ("streaming_chunk_streamer_1frame", "CPU"),
    ]
    rtf_vals = []
    for mode, dev in order_keys:
        row = rtf_df[(rtf_df["mode"] == mode) & (rtf_df["device"] == dev)]
        rtf_vals.append(float(row["rtf"].iloc[0]) if len(row) else 0.0)
    rcols = ["#059669", "#0284C7", "#D97706", "#DC2626"]
    bars = ax.bar(range(len(rtf_labels)), rtf_vals, color=rcols, width=0.56, edgecolor="#1E293B", linewidth=0.6)
    ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Real-Time Threshold (RTF = 1.0)")
    ax.set_xticks(range(len(rtf_labels)))
    ax.set_xticklabels(rtf_labels, fontsize=8.2)
    ax.set_ylabel("Real-Time Factor (RTF = Compute / Audio)", fontweight="bold")
    ax.set_title("(c) Offline vs. Streaming RTF (DNS48 FT)", fontweight="bold", pad=8)
    ax.set_ylim(0, max(rtf_vals) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)
    for b, v in zip(bars, rtf_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    plt.tight_layout()
    out_png = FIG_DIR / "fig6_phase6b_multimetric_and_rtf.png"
    plt.savefig(out_png, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    build_error_analysis_csv()
    plot_phase6b_multimetric_and_rtf()
