# Phase 7 — Controlled Two-Seed Loss Function Ablation Study (`Seed 42` & `Seed 123`)

This directory contains all reproducible scripts, structured experimental outputs, paired statistical tests, two-seed comparisons, error diagnostics, figures, and final reports for **Phase 7**, isolating the individual and combined contributions of time-domain $L_1$ loss and Multi-Resolution STFT (MR-STFT) loss during Demucs `dns48` fine-tuning on Edinburgh VoiceBank-DEMAND (16 kHz) across two controlled random seeds (`seed = 42` and `seed = 123`).

## Key Findings at a Glance (Locked Official Test Set, $N = 824$, Two Fixed Speakers `p232`/`p257`)

| Model Condition | Seed | Selected Epoch | PESQ (WB) Mean ± SD | STOI Mean ± SD | SI-SDR (dB) Mean ± SD | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy Input | — | — | `1.9719 ± 0.7536` | `0.9211 ± 0.0710` | `8.4438 ± 5.6183` | `3.3226` | `3.1181` | `2.6866` |
| DNS48 Zero-Shot (`dns48-11decc9d...`) | — | 0 | `2.5203 ± 0.6261` | `0.9300 ± 0.0639` | `18.2466 ± 2.9808` | `3.3718` | `4.0554` | `3.1139` |
| **L1 Only** ($L_1$) | 42 | 14 | `2.8062 ± 0.6424` | `0.9457 ± 0.0523` | **`18.8113 ± 3.3954`** | `3.4437` | `3.9881` | `3.1403` |
| **L1 Only** ($L_1$) | 123 | 11 | `2.7794 ± 0.6174` | `0.9454 ± 0.0523` | **`18.8434 ± 3.4971`** | `3.4362` | `3.9884` | `3.1333` |
| **MR-STFT Only** ($0.1 \times \text{MR-STFT}$) | 42 | 14 | **`2.9126 ± 0.6366`** | `0.9475 ± 0.0513` | `17.9821 ± 3.3285` | **`3.5114`** | `3.9871` | **`3.1949`** |
| **MR-STFT Only** ($0.1 \times \text{MR-STFT}$) | 123 | 11 | `2.9085 ± 0.6385` | `0.9479 ± 0.0508` | `17.8226 ± 3.4111` | **`3.5110`** | `3.9845` | **`3.1933`** |
| **Combined Loss** ($L_1 + 0.1 \times \text{MR-STFT}$) | 42 | 9 | `2.8776 ± 0.6039` | **`0.9483 ± 0.0505`** | `18.6067 ± 3.3269` | `3.5048` | `3.9928` | `3.1931` |
| **Combined Loss** ($L_1 + 0.1 \times \text{MR-STFT}$) | 123 | 11 | **`2.9110 ± 0.6348`** | **`0.9483 ± 0.0501`** | `18.1984 ± 3.4955` | `3.5022` | `3.9841` | `3.1863` |
| Historical Phase 3B (Colab L4, Combined) | 42 | 14 | `2.9180 ± 0.6487` | `0.9480 ± 0.0507` | `18.3581 ± 3.4079` | `3.5044` | `3.9900` | `3.1910` |

### Two-Seed Descriptive Summary ($k = 2$ Seeds: `42` & `123`, Two-Seed Sample SD `ddof = 1`)

| Loss Function | PESQ 2-Seed Mean ± SD (`|Δ|`) | STOI 2-Seed Mean ± SD (`|Δ|`) | SI-SDR (dB) 2-Seed Mean ± SD (`|Δ|`) | DNSMOS SIG 2-Seed Mean ± SD | DNSMOS BAK 2-Seed Mean ± SD | DNSMOS OVRL 2-Seed Mean ± SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L1 Only** | `2.7928 ± 0.0190` (`0.0269`) | `0.9455 ± 0.0002` (`0.0003`) | **`18.8273 ± 0.0227`** (`0.0321`) | `3.4400 ± 0.0053` | `3.9883 ± 0.0002` | `3.1368 ± 0.0050` |
| **MR-STFT Only** | **`2.9106 ± 0.0030`** (`0.0042`) | `0.9477 ± 0.0003` (`0.0004`) | `17.9024 ± 0.1128` (`0.1595`) | **`3.5112 ± 0.0003`** | `3.9858 ± 0.0018` | **`3.1941 ± 0.0012`** |
| **Combined Loss** | `2.8943 ± 0.0236` (`0.0334`) | **`0.9483 ± 0.0000`** (`0.0001`) | `18.4025 ± 0.2887` (`0.4083`) | `3.5035 ± 0.0019` | **`3.9884 ± 0.0062`** | `3.1897 ± 0.0048` |

*All utterance-level ($N = 824$) and two-seed ($k = 2$) standard deviations use the unbiased sample SD convention (`ddof = 1`). Zero failed evaluations across all `7,416` utterance-condition evaluations (`4,944` Seed 42/baselines + `2,472` Seed 123). Two-seed variability ($k = 2$) is descriptive only and is never pooled with utterance-level sample sizes.*

## Directory Structure

- [`Phase_7_Final_Report.md`](./Phase_7_Final_Report.md) — Complete scientific report covering Seed 42, Seed 123, two-seed stability and sensitivity analysis, and answers to all 10 Phase 7 research questions.
- [`Phase_7_Final_Consistency_Audit.md`](./Phase_7_Final_Consistency_Audit.md) — Independent numerical, provenance, manuscript, and presentation consistency QA report.
- [`checkpoints_manifest.md`](./checkpoints_manifest.md) — Exact local paths, file sizes, epochs, and SHA-256 hashes of all pretrained, historical, Seed 42 (12 files), and Seed 123 (12 files) checkpoints.
- **`experiments/`** *(Preserved Seed 42 primary outputs — untouched)*
  - [`loss_comparison_summary.csv`](./experiments/loss_comparison_summary.csv) — Overall (`all_824`) and speaker-stratified (`p232`, `p257`) Seed 42 summary metrics across 6 conditions.
  - [`per_utterance_metrics.csv`](./experiments/per_utterance_metrics.csv) — Full 4,944-row Seed 42/baseline utterance-level evaluation table (`824 × 6`).
  - [`training_history.csv`](./experiments/training_history.csv) — Unified 48-row Seed 42 per-epoch training & validation trajectory.
  - [`statistical_comparison.csv`](./experiments/statistical_comparison.csv) — 162 Seed 42 paired statistical comparisons.
  - [`error_analysis.csv`](./experiments/error_analysis.csv) — 16 representative utterances across all four disagreement regimes with direct waveform/spectral acoustic measurements.
- **`Seed123/`** *(Seed 123 preparation, configs, runner, 824-utterance evaluation & two-seed comparison)*
  - [`Seed123/README.md`](./Seed123/README.md) — Index of Seed 123 configurations, preparation checks, test-set outputs, and two-seed comparison CSV/JSON tables.
  - [`Seed123/results/seed42_vs_seed123_comparison.csv`](./Seed123/results/seed42_vs_seed123_comparison.csv) — 54-row two-seed comparison table (`3 losses × 6 metrics × 3 speaker scopes`).
  - [`Seed123/results/loss_comparison_summary_seed123.csv`](./Seed123/results/loss_comparison_summary_seed123.csv) — Seed 123 summary metrics (`all_824`, `p232`, `p257`).
  - [`Seed123/results/per_utterance_metrics_seed123.csv`](./Seed123/results/per_utterance_metrics_seed123.csv) — Full 2,472-row Seed 123 utterance-level evaluation table (`824 × 3`).
  - [`Seed123/results/training_history_seed123.csv`](./Seed123/results/training_history_seed123.csv) — Unified 48-row Seed 123 per-epoch training & validation trajectory with runtime `767`-batch SHA-256 hashes.
  - [`Seed123/results/statistical_comparison_seed123.csv`](./Seed123/results/statistical_comparison_seed123.csv) — 216 paired statistical comparisons (Seed 123 pairwise loss tests, vs. Zero-Shot, vs. Historical Phase 3B, and same-loss Seed 123 vs. Seed 42 paired sensitivity).
  - [`Seed123/data/seed123_and_two_seed_summary.json`](./Seed123/data/seed123_and_two_seed_summary.json) — Single-source-of-truth machine-readable JSON for Seed 123 and two-seed results.
- **`data/`** *(Seed 42 JSON metadata & DataLoader reconstruction manifest — untouched)*
  - [`experiment_config.json`](./data/experiment_config.json) | [`environment_info.json`](./data/environment_info.json) | [`experiment_summary.json`](./data/experiment_summary.json) | [`evaluation_checkpoints_audit.json`](./data/evaluation_checkpoints_audit.json) | [`dataloader_batch_order_manifest.json`](./data/dataloader_batch_order_manifest.json)
- **`scripts/`**
  - [`train_ablation.py`](./scripts/train_ablation.py) | [`evaluate_ablation.py`](./scripts/evaluate_ablation.py) | [`analyze_and_plot_ablation.py`](./scripts/analyze_and_plot_ablation.py) | [`verify_batch_ordering.py`](./scripts/verify_batch_ordering.py)
- **`figures/`**
  - [`fig1_training_curves.png`](./figures/fig1_training_curves.png)
  - [`fig2_ablation_metrics_comparison.png`](./figures/fig2_ablation_metrics_comparison.png)
  - [`fig3_tradeoff_and_distributions.png`](./figures/fig3_tradeoff_and_distributions.png)
  - [`fig4_error_case_spectrograms.png`](./figures/fig4_error_case_spectrograms.png)
  - [`fig5_seed42_vs_seed123_comparison.png`](./figures/fig5_seed42_vs_seed123_comparison.png) — Six-panel 300-DPI Seed 42 vs. Seed 123 comparison across PESQ, STOI, SI-SDR, DNSMOS OVRL, two-seed Pareto space, and validation PESQ convergence.
