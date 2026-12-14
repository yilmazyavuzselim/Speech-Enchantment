# Phase 6A (Stage 1) — Academic Paper Revision Summary Report

**Project:** Single-Channel Speech Enhancement (VoiceBank-DEMAND, 16 kHz, Causal Demucs `dns48`)  
**Scope:** All professor-requested academic revisions that do **not** require model retraining or checkpoint modification.  
**Model Weights & Results Status:** Existing Epoch 14 checkpoint (`best_val_pesq.th`) and all Phase 3A–5B results preserved unmodified.

---

## 1. Key Revisions Completed in Phase 6A

1. **Title & Real-Time Claim Calibration:** Removed unverified `"Real-Time"` from the manuscript title and running header; distinguished causal architectural capability from empirically measured chunk-by-chunk streaming latency and RTF.
2. **Evidence-Grounded Scientific Contributions:** Rewrote Abstract, Introduction, and Conclusion to avoid claiming a novel architecture or loss function; framed contributions strictly around controlled leakage-free evaluation, symmetry-aware paired statistical diagnostics, 824-utterance error/metric-disagreement analysis, and reproducible offline audition.
3. **2021–2026 Literature Positioning & Original Demucs Comparability:** Expanded the bibliography from 22 to 32+ verified primary peer-reviewed sources (2021–2026) and explicitly explained why Défossez et al. (2020) scratch-trained VoiceBank-DEMAND scores (2.93–3.07 PESQ, 0.95 STOI) are not a direct controlled benchmark against our 26-speaker 15-epoch fine-tuning protocol.
4. **Per-Utterance Error & Metric-Disagreement Analysis ($N=824$):** Added quadrant concordance (`616` both improved, `122` PESQ↑/STOI↓, `53` PESQ↓/STOI↑, `23` both degraded, `3` material joint degradations), weak-to-moderate coupling ($r=0.3141, \rho=0.3378$), zero-shot over-suppression rescue (`p257_083`: $\Delta\text{PESQ}=+1.9962$, $\Delta\text{STOI}=+0.1524$), and short-utterance (< 2.0 s) degradation observations strictly separated from hypotheses.
5. **Two-Speaker Statistical Scope Enforcement:** Scoped all $p$-values and 95% CIs strictly to 824 utterances from two fixed speakers (`p232`, `p257`), eliminating any implication of 824 independent speakers or population-level speaker-independent generalization.
6. **Publication-Quality Figures Recreated:** Recreated Figure 3 (previously missing from exported PDF) and Figure 4 (replacing dashboard screenshot) directly from primary CSVs, and added Figure 5 (error analysis).
7. **Reproducibility Audit & Stage 2 Plan:** Documented all verified configs (`configs/config.yaml`, `src/utils/seed.py`, `requirements.txt`, `results/training_summary.json`), explicitly flagged unlogged Colab patch builds, and produced [Stage2_Feasibility_Report.md](Stage2_Feasibility_Report.md).
