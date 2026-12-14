# Phase 6B — Non-Training Experiments, Multi-Metric Audit & Streaming Benchmark

This folder contains all reproducible **non-training** experimental artifacts, scripts, CSV/JSON datasets, publication figures, and reports executed in Phase 6B using the unmodified Epoch 14 fine-tuned Causal Demucs checkpoint (`best_val_pesq.th`).

- **Main Report & Audit:** [Phase_6B_Final_Report.md](Phase_6B_Final_Report.md) | [Phase_6B_Final_Consistency_Audit.md](Phase_6B_Final_Consistency_Audit.md) | [Phase_6B_Final_Report.docx](reports/Phase_6B_Final_Report.docx)
- **Structured Experiment CSVs:**
  - [metrics_summary.csv](experiments/metrics_summary.csv) — PESQ, STOI, SI-SDR, DNSMOS P.835 summary across 4 core conditions ($N=824$)
  - [per_utterance_metrics.csv](experiments/per_utterance_metrics.csv) — All 3,296 per-utterance rows (824 × 4 conditions)
  - [si_sdr_results.csv](experiments/si_sdr_results.csv) — SI-SDR (dB) distribution per condition
  - [dnsmos_results.csv](experiments/dnsmos_results.csv) — DNSMOS P.835 (SIG, BAK, OVRL) per condition
  - [modern_models_comparison.csv](experiments/modern_models_comparison.csv) — Inference-only comparison of DeepFilterNet3 (Causal) & MetricGAN+ (Non-Causal) on $N=824$
  - [inference_benchmark.csv](experiments/inference_benchmark.csv) — CPU & GPU offline vs. 16 ms `DemucsStreamer` latency, RTF, lookahead, and memory
  - [error_analysis.csv](experiments/error_analysis.csv) — Acoustic waveform diagnostics on representative successes, degradations, and disagreements
- **JSON Metadata:** [experiment_summary.json](data/experiment_summary.json) | [experiment_config.json](data/experiment_config.json) | [environment_info.json](data/environment_info.json)
- **Literature Review (2021–2026):** [literature_review.md](literature/literature_review.md)
- **Scripts:** [calculate_metrics.py](scripts/calculate_metrics.py) | [benchmark_inference.py](scripts/benchmark_inference.py) | [compare_modern_models.py](scripts/compare_modern_models.py) | [generate_figures.py](scripts/generate_figures.py)
- **Publication Figures:** [figures/](figures/) (`fig3`, `fig4`, `fig5`, `fig6`)
