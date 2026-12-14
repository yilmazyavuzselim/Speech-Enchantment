# Speech-Ench Answers — AI-Accessible Technical Reports, Phase 6A/6B Experiments & Manuscript

This directory contains the complete project documentation, **Phase 6A/6B academic revisions and non-training experiments**, structured **CSV/JSON datasets**, **reproducible Python scripts**, **publication figures**, and the **revised academic manuscript** (`DOCX`, `PDF`, `MD`), alongside all **18 historical engineering & independent QA reports** (Phases 1A–5B).

---

## Latest Phase 6A & Phase 6B Entry Points (ChatGPT / Reviewer Quick Access)

- **Last Updated:** 2026-12-14 | **Repository:** `yilmazyavuzselim/Speech-Enchantment` (`main`)
- **Revised Academic Manuscript (Phase 6B Consistency-Audited, 11 pages, 36 verified references: 35 peer-reviewed + 1 arXiv preprint):**
  - [manuscript/Speech_Enhancement_Revised_Academic_Article.md](manuscript/Speech_Enhancement_Revised_Academic_Article.md) (Markdown summary + core tables)
  - [manuscript/Speech_Enhancement_Revised_Academic_Article.docx](manuscript/Speech_Enhancement_Revised_Academic_Article.docx) (Editable IEEE Access Word layout)
  - [manuscript/Speech_Enhancement_Revised_Academic_Article.pdf](manuscript/Speech_Enhancement_Revised_Academic_Article.pdf) (11-page PDF export)
- **Phase 6B — Non-Training Multi-Metric, Streaming RTF & Modern Model Experiments:**
  - [Phase_6B/README.md](Phase_6B/README.md) | [Phase_6B/Phase_6B_Final_Report.md](Phase_6B/Phase_6B_Final_Report.md) | [Phase_6B/Phase_6B_Final_Consistency_Audit.md](Phase_6B/Phase_6B_Final_Consistency_Audit.md) | [Phase_6B/reports/Phase_6B_Final_Report.docx](Phase_6B/reports/Phase_6B_Final_Report.docx)
  - **Key CSVs ($N=824$):** [metrics_summary.csv](Phase_6B/experiments/metrics_summary.csv) | [si_sdr_results.csv](Phase_6B/experiments/si_sdr_results.csv) | [dnsmos_results.csv](Phase_6B/experiments/dnsmos_results.csv) | [modern_models_comparison.csv](Phase_6B/experiments/modern_models_comparison.csv) | [inference_benchmark.csv](Phase_6B/experiments/inference_benchmark.csv) | [error_analysis.csv](Phase_6B/experiments/error_analysis.csv) | [per_utterance_metrics.csv](Phase_6B/experiments/per_utterance_metrics.csv)
  - **Key JSONs:** [experiment_summary.json](Phase_6B/data/experiment_summary.json) | [experiment_config.json](Phase_6B/data/experiment_config.json) | [environment_info.json](Phase_6B/data/environment_info.json)
  - **2021–2026 Literature Review:** [Phase_6B/literature/literature_review.md](Phase_6B/literature/literature_review.md)
  - **Scripts & Figures:** [Phase_6B/scripts/](Phase_6B/scripts/) | [Phase_6B/figures/](Phase_6B/figures/)
- **Phase 6A — Stage 1 Academic Revision & Stage 2 Training Feasibility Plan:**
  - [Phase_6A/Stage1_Final_Report.md](Phase_6A/Stage1_Final_Report.md) | [Phase_6A/Stage2_Feasibility_Report.md](Phase_6A/Stage2_Feasibility_Report.md) | [Phase_6A/Professor_Feedback_Compliance_Matrix.md](Phase_6A/Professor_Feedback_Compliance_Matrix.md)

### Snapshot of Latest Verified Results ($N = 824$ VoiceBank-DEMAND, Two Fixed Speakers `p232` & `p257`, Unbiased Sample SD `ddof=1`)

| System | Causal | PESQ | STOI | SI-SDR (dB) | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy Input | — | 1.9719 ± 0.7536 | 0.9211 ± 0.0710 | 8.4438 ± 5.6183 | 3.3226 | 3.1181 | 2.6866 |
| Spectral Gating | No | 1.4232 ± 0.2850 | 0.8234 ± 0.0655 | 5.3206 ± 2.6189 | 2.9304 | 3.9414 | 2.6456 |
| DNS48 Zero-Shot | Yes | 2.5203 ± 0.6261 | 0.9300 ± 0.0639 | 18.2466 ± 2.9808 | 3.3718 | 4.0554 | 3.1139 |
| **DNS48 Fine-Tuned (Ep 14)** | **Yes** | **2.9180 ± 0.6487** | **0.9480 ± 0.0507** | **18.3581 ± 3.4079** | **3.5044** | **3.9900** | **3.1910** |
| DeepFilterNet3 (`16→48→16k`) | Yes | N/A (not local) | 0.9286 ± 0.0615 | 17.6010 ± 3.3838 | 3.4432 | 4.0986 | 3.1951 |
| MetricGAN+ (`16k, 28-spk`) | No | N/A (not local) | 0.9318 ± 0.0578 | 8.5684 ± 3.8237 | 3.2649 | 3.9286 | 2.9621 |

**Hardware RTF (`best_val_pesq.th`, `RTF = processing_time / audio_duration`):** Offline GPU `0.0154` (RTX 4060), Offline CPU `0.2597` (i7-13700H), 16.0 ms 1-Frame Streaming GPU `0.8678` (P95 `27.85 ms`; total input buffer window `41.31 ms` = `37.31 ms` context + `4.00 ms` resample lookahead), 16.0 ms Streaming CPU `2.9354` (non-real-time).

---

## Quick AI Ingestion Entry Points (Historical Phases 1A – 5B)

- **[COMPLETE_PROJECT_REPORTS_AI_CONTEXT.md](COMPLETE_PROJECT_REPORTS_AI_CONTEXT.md):** Single consolidated Markdown file containing all 18 reports in chronological order for one-shot LLM / AI agent context ingestion.
- **[reports_index.json](reports_index.json):** Machine-readable JSON manifest containing structured metadata (`order`, `phase`, `role`, `title`, `summary`, `markdown_file`, and full `content_markdown`) for programmatic RAG / tool access.

---

## Chronological Report Index (Phases 1A – 5B)

| # | Project Phase | AI-Accessible Markdown Report | Source Word Document (`.docx`) | Scope & Summary |
| :---: | :--- | :--- | :--- | :--- |
| **01** | Phase 1A — Technical Research | [01_Speech_Enhancement_Technical_Research_Report.md](01_Speech_Enhancement_Technical_Research_Report.md) | `Speech_Enhancement_Technical_Research_Report.docx` | Initial literature review, dataset analysis (Edinburgh VoiceBank-DEMAND 28-speaker corpus), causal Demucs dns48 architecture examination, loss function formulation, and evaluation metric selection. |
| **02** | Phase 1B — Verification & Architectural Decisions | [02_Speech_Enhancement_Verification_and_Decisions.md](02_Speech_Enhancement_Verification_and_Decisions.md) | `Speech_Enhancement_Verification_and_Decisions.docx` | Verification of pretrained Demucs dns48 attributes (16 kHz mono, hidden=48, 18.87M parameters), 48 kHz to 16 kHz resampling specifications, and stationary spectral gating baseline parameters. |
| **03** | Phase 1C — Revised Implementation Plan | [03_Speech_Enhancement_Revised_Implementation_Plan.md](03_Speech_Enhancement_Revised_Implementation_Plan.md) | `Speech_Enhancement_Revised_Implementation_Plan.docx` | End-to-end staged implementation plan covering smoke testing, dataset acquisition, speaker-disjoint manifest creation, baseline evaluation, fine-tuning, and test evaluation safeguards. |
| **04** | Phase 1D — Pre-Implementation Final Technical Review | [04_Speech_Enhancement_Final_Technical_Review.md](04_Speech_Enhancement_Final_Technical_Review.md) | `Speech_Enhancement_Final_Technical_Review.docx` | Resolution of PyTorch 2.x Multi-Resolution STFT loss compatibility (return_complex=True, single 0.1 weight application), validation speaker holdout (p226, p287), and Google Drive persistence strategy. |
| **05** | Phase 1E — Multi-Agent Workflow Architecture | [05_Multi_Agent_Workflow_Inspection_and_Recommendation.md](05_Multi_Agent_Workflow_Inspection_and_Recommendation.md) | `Multi_Agent_Workflow_Inspection_and_Recommendation.docx` | Strict separation of privileges between the write-enabled Implementation Engineer subagent and the strictly read-only Research / QA Engineer subagent. |
| **06** | Step 2 — Dataset License & Real-Audio Smoke Test | [06_Step2_Dataset_License_and_Real_Audio_Smoke_Test_Report.md](06_Step2_Dataset_License_and_Real_Audio_Smoke_Test_Report.md) | `Step2_Dataset_License_and_Real_Audio_Smoke_Test_Report.docx` | Verification of official Edinburgh DataShare Handle 10283/2791 CC BY 4.0 license and execution of Stage 1 (synthetic) and Stage 2 (single real pair p232_001.wav) smoke tests on Google Colab NVIDIA L4 GPU. |
| **07** | Phase 2A — Full Dataset Preparation | [07_Full_Dataset_Preparation_Report.md](07_Full_Dataset_Preparation_Report.md) | `Full_Dataset_Preparation_Report.docx` | Download of all 8 official 48 kHz archives (5.26 GB), parallel resampling of 24,792 WAV files to 16 kHz 16-bit PCM mono, creation of persistent edinburgh_16k.tar (2.21 GB), and speaker-disjoint manifests (10,802 train / 770 val / 824 test). |
| **08** | Phase 2B — Independent QA Audit of Dataset Preparation | [08_Independent_QA_Audit_Full_Dataset_Preparation.md](08_Independent_QA_Audit_Full_Dataset_Preparation.md) | `Independent_QA_Audit_Full_Dataset_Preparation.docx` | Independent read-only audit verifying archive SHA-256 hashes, 0 anomalies across 12,396 utterance pairs, strict speaker isolation (Train/Val/Test disjointness), and pipeline readiness (Verdict: GO). |
| **09** | Phase 3A — DataLoader & Baseline Evaluation | [09_Phase_3A_DataLoader_and_Baseline_Evaluation_Report.md](09_Phase_3A_DataLoader_and_Baseline_Evaluation_Report.md) | `Phase_3A_DataLoader_and_Baseline_Evaluation_Report.docx` | Implementation of PyTorch Dataset/DataLoader (4.0s segments, 2.0s stride, runtime tar auto-restoration) and full evaluation of Noisy, Stationary Spectral Gating, and Zero-Shot Demucs dns48 across 770 val and 824 test utterances. |
| **10** | Phase 3A-QA — Independent QA Audit of Phase 3A | [10_Independent_QA_Audit_Phase_3A_Report.md](10_Independent_QA_Audit_Phase_3A_Report.md) | `Independent_QA_Audit_Phase_3A_Report.docx` | Independent audit verifying windowing math, absence of data leakage, spectral gating failure analysis on non-stationary noise, and baseline metric reproducibility (Verdict: APPROVED). |
| **11** | Phase 3B — Demucs dns48 Fine-Tuning | [11_Phase_3B_Demucs_FineTuning_Final_Report.md](11_Phase_3B_Demucs_FineTuning_Final_Report.md) | `Phase_3B_Demucs_FineTuning_Final_Report.docx` | 15-epoch fine-tuning of Demucs dns48 on Google Colab NVIDIA L4 GPU (lr=5e-5, batch_size=16, grad_clip=5.0), improving validation PESQ from 2.0691 (Epoch 0) to 2.5691 (Epoch 14, best_val_pesq.th). |
| **12** | Phase 3C — Independent Training QA Audit | [12_Independent_QA_Audit_Phase_3C_Training_Report.md](12_Independent_QA_Audit_Phase_3C_Training_Report.md) | `Independent_QA_Audit_Phase_3C_Training_Report.docx` | Independent verification of trainer loop, single application of 0.1 STFT loss weights, persistent Google Drive checkpoints (best_val_pesq.th Epoch 14, best_val_loss.th Epoch 9, checkpoint.th Epoch 15), and test-set protection (Verdict: APPROVED). |
| **13** | Phase 4 — Official Test-Set Evaluation | [13_Phase_4_Official_Test_Set_Evaluation_Final_Report.md](13_Phase_4_Official_Test_Set_Evaluation_Final_Report.md) | `Phase_4_Official_Test_Set_Evaluation_Final_Report.docx` | Evaluation of best_val_pesq.th (Epoch 14) on all 824 official test utterances (speakers p232 & p257), achieving 2.9180 ± 0.6483 PESQ (historical `ddof=0` SD; unified `ddof=1` SD is 0.6487 in Phase 6B) and 0.9480 ± 0.0507 STOI. |
| **14** | Phase 4C — Independent Final Test Evaluation Audit | [14_Independent_QA_Audit_Phase_4C_Final_Test_Evaluation_Report.md](14_Independent_QA_Audit_Phase_4C_Final_Test_Evaluation_Report.md) | `Independent_QA_Audit_Phase_4C_Final_Test_Evaluation_Report.docx` | Independent audit confirming Epoch 14 checkpoint provenance, non-destructive reuse of Phase 3A baselines, exact metric reproducibility across all 824 utterances, and code-level root cause of Stage 2 float32 vs Phase 3A/4 PCM_16 quantization on p232_001.wav (Verdict: APPROVED). |
| **15** | Phase 4D-Plan — Statistical Analysis Plan (SAP) | [15_Statistical_Analysis_Plan_SAP_Proposal.md](15_Statistical_Analysis_Plan_SAP_Proposal.md) | `Statistical_Analysis_Plan_SAP_Proposal.docx` | Pre-execution statistical protocol defining paired comparisons (N = 824), non-parametric assumptions, symmetry diagnostics, effect sizes, Holm-Bonferroni / Benjamini-Hochberg adjustments, and practical significance thresholds. |
| **16** | Phase 4D — Formal Statistical Hypothesis Testing & Effect-Size Report | [16_Phase_4D_Statistical_Analysis_Final_Report.md](16_Phase_4D_Statistical_Analysis_Final_Report.md) | `Phase_4D_Statistical_Analysis_Final_Report.docx` | Execution and QA verification of Paired Sign Test (p_Holm = 2.42e-139 PESQ, 3.72e-81 STOI), Wilcoxon Signed-Rank Test, Paired t-test, symmetry diagnostics, speaker-stratified 10,000-resample bootstrap 95% CIs, and non-overlapping exploratory operational threshold categories. |
| **17** | Phase 5A — Final Repository Verification & GitHub Synchronization Audit | [17_Phase_5A_Final_Repository_Verification_Report.md](17_Phase_5A_Final_Repository_Verification_Report.md) | `Phase_5A_Final_Repository_Verification_Report.docx` | Comprehensive repository structure audit, 30/30 Python syntax and 62/62 internal import checks, dependency and Demucs PyTorch 2.x compatibility review, binary RIFF/WAVE verification of all 20 audio example WAVs, fresh-clone setup assessment, and permanent local-to-GitHub synchronization protocol (Verdict: READY). |
| **18** | Phase 5B — Offline Interactive Audio Demo | [18_Phase_5B_Offline_Audio_Demo_Report.md](18_Phase_5B_Offline_Audio_Demo_Report.md) | `Phase_5B_Offline_Audio_Demo_Report.docx` | Construction and independent read-only QA verification of the 100% offline HTML5 audio demo (audio_demo/index.html, 4 test utterances x 5 conditions, 20 SHA-256 verified WAV files, 3,741,710 bytes), corrected Phase 4D aggregate statistics, and standalone portable archive (Speech_Enhancement_Offline_Audio_Demo.zip, 3,014,851 bytes) with isolated extraction and headless Edge offline verification (Verdict: APPROVED). |
