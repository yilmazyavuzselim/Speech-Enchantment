# Phase 7 — Controlled Loss Function Ablation Study

This directory contains all reproducible scripts, structured experimental outputs, paired statistical tests, error diagnostics, figures, and final reports for **Phase 7**, isolating the individual and combined contributions of time-domain $L_1$ loss and Multi-Resolution STFT (MR-STFT) loss during Demucs `dns48` fine-tuning on Edinburgh VoiceBank-DEMAND (16 kHz).

## Key Findings at a Glance (Locked Official Test Set, $N = 824$, Two Fixed Speakers `p232`/`p257`)

| Model Condition | Selected Epoch | PESQ (WB) Mean ± SD | STOI Mean ± SD | SI-SDR (dB) Mean ± SD | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy Input | — | `1.9719 ± 0.7536` | `0.9211 ± 0.0710` | `8.4438 ± 5.6183` | `3.3226` | `3.1181` | `2.6866` |
| DNS48 Zero-Shot (`dns48-11decc9d...`) | 0 | `2.5203 ± 0.6261` | `0.9300 ± 0.0639` | `18.2466 ± 2.9808` | `3.3718` | `4.0554` | `3.1139` |
| **Exp A: L1 Only** ($L_1$) | 14 | `2.8062 ± 0.6424` | `0.9457 ± 0.0523` | **`18.8113 ± 3.3954`** | `3.4437` | `3.9881` | `3.1403` |
| **Exp B: MR-STFT Only** ($0.1 \times \text{MR-STFT}$) | 14 | **`2.9126 ± 0.6366`** | `0.9475 ± 0.0513` | `17.9821 ± 3.3285` | **`3.5114`** | `3.9871` | **`3.1949`** |
| **Exp C: Combined Control** ($L_1 + 0.1 \times \text{MR-STFT}$) | 9 | `2.8776 ± 0.6039` | **`0.9483 ± 0.0505`** | `18.6067 ± 3.3269` | `3.5048` | `3.9928` | `3.1931` |
| Historical Phase 3B (Colab L4, Combined) | 14 | `2.9180 ± 0.6487` | `0.9480 ± 0.0507` | `18.3581 ± 3.4079` | `3.5044` | `3.9900` | `3.1910` |

*All standard deviations use the unbiased sample SD convention (`ddof = 1`, $N - 1$). Zero failed evaluations across all 4,944 utterance-condition pairs.*

## Directory Structure

- [`Phase_7_Final_Report.md`](./Phase_7_Final_Report.md) — Complete scientific report addressing all 10 required Phase 7 questions.
- [`Phase_7_Final_Consistency_Audit.md`](./Phase_7_Final_Consistency_Audit.md) — Independent numerical, provenance, and manuscript consistency QA report.
- [`checkpoints_manifest.md`](./checkpoints_manifest.md) — Exact local paths, file sizes, epochs, and SHA-256 hashes of all pretrained, historical, and Phase 7 checkpoints (stored outside GitHub).
- **`experiments/`**
  - [`loss_comparison_summary.csv`](./experiments/loss_comparison_summary.csv) — Overall (`all_824`) and speaker-stratified (`p232`, `p257`) summary metrics across all 6 conditions.
  - [`per_utterance_metrics.csv`](./experiments/per_utterance_metrics.csv) — Full 4,944-row utterance-level evaluation table (`824 × 6`).
  - [`training_history.csv`](./experiments/training_history.csv) — Unified 48-row per-epoch training & validation trajectory (`3 arms × Epochs 0–15`) with batch-ordering verification hashes.
  - [`statistical_comparison.csv`](./experiments/statistical_comparison.csv) — 162 paired statistical comparisons (Wilcoxon, paired t-test, Sign test, Holm–Bonferroni, 10,000-resample speaker-stratified bootstrap 95% CIs, Cohen's $d_z$, rank-biserial $r_{rb}$).
  - [`error_analysis.csv`](./experiments/error_analysis.csv) — 16 representative utterances across all four disagreement regimes with direct waveform/spectral acoustic measurements.
- **`data/`**
  - [`experiment_config.json`](./data/experiment_config.json) — Complete frozen configuration for all three arms and historical reference.
  - [`environment_info.json`](./data/environment_info.json) — Hardware, GPU, OS, Python, and library version metadata.
  - [`experiment_summary.json`](./data/experiment_summary.json) — Single-source-of-truth structured JSON summary.
  - [`evaluation_checkpoints_audit.json`](./data/evaluation_checkpoints_audit.json) — Exact checkpoints and SHA-256 hashes evaluated on the test set.
  - [`dataloader_batch_order_manifest.json`](./data/dataloader_batch_order_manifest.json) — Complete per-epoch `767 × 15` (`184,080` chunk placements) DataLoader batch-ordering SHA-256 reconstruction manifest cross-checked against all 45 runtime batch-0 hashes.
- **`scripts/`**
  - [`train_ablation.py`](./scripts/train_ablation.py) — Strictly controlled 3-arm ablation trainer (`seed = 42`, SHA-256 verified pretrained `dns48` init).
  - [`evaluate_ablation.py`](./scripts/evaluate_ablation.py) — Unified 824-utterance PESQ, STOI, SI-SDR, and DNSMOS P.835 evaluator.
  - [`analyze_and_plot_ablation.py`](./scripts/analyze_and_plot_ablation.py) — Paired statistics, error analysis, JSON builders, and figure generator.
  - [`verify_batch_ordering.py`](./scripts/verify_batch_ordering.py) — Non-destructive full `767 × 15` DataLoader batch-order reconstruction and runtime batch-0 hash verifier.
- **`figures/`**
  - [`fig1_training_curves.png`](./figures/fig1_training_curves.png)
  - [`fig2_ablation_metrics_comparison.png`](./figures/fig2_ablation_metrics_comparison.png)
  - [`fig3_tradeoff_and_distributions.png`](./figures/fig3_tradeoff_and_distributions.png)
  - [`fig4_error_case_spectrograms.png`](./figures/fig4_error_case_spectrograms.png)
