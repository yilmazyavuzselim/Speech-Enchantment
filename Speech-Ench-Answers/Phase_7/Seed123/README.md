# Phase 7 Seed 123 — Configurations, Test-Set Evaluation, and Two-Seed Comparison

This subfolder stores all machine-readable configurations, preparation & path-verification audits, execution scripts, locked 824-utterance test-set outputs, and Seed 42 vs. Seed 123 comparison tables for the **Seed 123** replication of the Phase 7 loss-function ablation study. All Seed 42 files in `Speech-Ench-Answers/Phase_7/experiments/` and `data/` remain completely unmodified.

## Contents

- **Preparation & Path Audits (Pre-Training Records):**
  - [`Seed123_Preparation_Report.md`](./Seed123_Preparation_Report.md)
  - [`Final_PreTraining_Path_Check.md`](./Final_PreTraining_Path_Check.md)
  - [`checkpoint_identity_record.json`](./checkpoint_identity_record.json)
  - [`seed42_preservation_checklist.json`](./seed42_preservation_checklist.json)
- **Frozen Experiment Configurations (`seed = 123`):**
  - [`configs/l1_only_seed123.json`](./configs/l1_only_seed123.json)
  - [`configs/mr_stft_only_seed123.json`](./configs/mr_stft_only_seed123.json)
  - [`configs/combined_loss_seed123.json`](./configs/combined_loss_seed123.json)
- **Execution & Evaluation Scripts:**
  - [`scripts/run_seed123_arm.py`](./scripts/run_seed123_arm.py) — Standalone resumable training runner with PID lockfiles and runtime `767`-batch SHA-256 logging.
  - [`scripts/launch_seed123.ps1`](./scripts/launch_seed123.ps1) — Detached local PowerShell launcher.
  - [`scripts/evaluate_seed123.py`](./scripts/evaluate_seed123.py) — Unified 824-utterance test-set evaluator (reusing exact `evaluate_ablation.py` metric functions).
  - [`scripts/analyze_seed_comparison.py`](./scripts/analyze_seed_comparison.py) — Non-destructive Seed 42 vs. Seed 123 comparator, paired statistics runner, and Figure 5 generator.
- **Final Test-Set & Two-Seed Comparison Outputs ($N = 824$, `ddof = 1`):**
  - [`results/per_utterance_metrics_seed123.csv`](./results/per_utterance_metrics_seed123.csv) (`2,472` rows = `3 arms × 824 utterances`, `0` failed samples)
  - [`results/loss_comparison_summary_seed123.csv`](./results/loss_comparison_summary_seed123.csv) (`9` rows = `3 arms × 3 scopes`)
  - [`results/training_history_seed123.csv`](./results/training_history_seed123.csv) (`48` rows = `3 arms × Epochs 0..15`)
  - [`results/seed42_vs_seed123_comparison.csv`](./results/seed42_vs_seed123_comparison.csv) (`54` rows = `3 arms × 6 metrics × 3 scopes`)
  - [`results/statistical_comparison_seed123.csv`](./results/statistical_comparison_seed123.csv) (`216` rows = `12 paired comparisons × 6 metrics × 3 scopes`)
  - [`data/seed123_and_two_seed_summary.json`](./data/seed123_and_two_seed_summary.json) (machine-readable single-source-of-truth summary)

For the integrated narrative, tables, and scientific interpretation, see [`../Phase_7_Final_Report.md`](../Phase_7_Final_Report.md).
