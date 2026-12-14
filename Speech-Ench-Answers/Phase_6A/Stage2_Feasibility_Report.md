# Stage 2 Feasibility, Computational Cost, and Prioritized Experimental Roadmap

**Project:** Single-Channel Speech Enhancement (VoiceBank-DEMAND, 16 kHz, Causal Demucs `dns48`)  
**Status:** **PLANNING / ESTIMATION ONLY — NO STAGE 2 EXPERIMENTS HAVE BEEN EXECUTED.**  
**Anchor Telemetry (Verified in Stage 1):** Google Colab NVIDIA L4 GPU (`24 GB VRAM`), fine-tuning `dns48` (`~18.87M` params, `12,272` 4-second training chunks/epoch, `770` validation utterances): **`~270 s/epoch` (~4.5 min/epoch)**, **`4,189.64 MB` peak allocated VRAM**, `~67.5 min` for 15 epochs (`results/training_summary.json`). Full validation pass (`770` utterances = `0.633 h`) including PESQ/STOI computation took `40.45 s` (`248.87 MB` peak VRAM).

---

## 1. Executive Summary of Candidate Stage 2 Experiments

| ID | Experiment / Analysis | Training Required? | Priority | Compute Tier | Est. GPU/CPU Runtime (Range) | Est. Dev Effort |
| :-: | :--- | :---: | :---: | :--- | :--- | :---: |
| **E0** | **Inference-Only Additional Metrics (SI-SDR + DNSMOS P.835 on $N=824$)** | **No** (Inference-only) | **Essential** | 1× L4/T4 GPU (or local RTX 4060) | **10–25 min** (incl. 824 WAV regen + ONNX DNSMOS) | 2–3 h |
| **E** | **Genuine Streaming / Real-Time RTF, Latency & Memory Benchmark** | **No** (Inference-only) | **Essential** (if claiming RT) / **Recommended** | Target CPU (e.g., i7-13700H) + GPU (L4 / RTX 4060) | **15–45 min** (warm-up + repeated chunked runs) | 3–5 h |
| **D** | **Comparisons with Recent Models (2022–2025): DeepFilterNet3, MP-SENet, CMGAN, SEMamba** | **No** (Pretrained inference-only) | **Essential** | 1× L4/T4 GPU (or RTX 4060) | **20–60 min** total inference for 3–4 models | 4–8 h |
| **A** | **Loss Function Ablation (L1-only vs. MR-STFT-only vs. L1+MR-STFT)** | **Yes** (2 new 15-ep runs) | **Recommended** | 1× NVIDIA L4 GPU | **2.2–2.8 h** (2 runs × 15 epochs + test eval) | 2–3 h |
| **B** | **Multi-Seed Fine-Tuning Repetitions (≥ 3 Seeds: 42, 123, 456)** | **Yes** (2 new 15-ep runs) | **Recommended** | 1× NVIDIA L4 GPU | **2.2–2.8 h** (2 additional seeds × 15 epochs) | 1.5–2.5 h |
| **C** | **Training Causal Demucs `dns48` From Scratch on VoiceBank-DEMAND** | **Yes** (60–100+ epochs) | **Optional** | 1× NVIDIA L4 / A100 GPU | **4.5–9.0 h** (L4) or **2.0–4.0 h** (A100) | 3–4 h |

---

## 2. Detailed Experiment-by-Experiment Evaluation

### Pre-Stage-2 Quick Win (E0): Full 824-Utterance SI-SDR and DNSMOS P.835 (Inference-Only)
- **Scientific Purpose:** Broaden objective evaluation beyond PESQ and STOI by adding reference-based waveform fidelity (**SI-SDR**, Le Roux et al., ICASSP 2019) and non-intrusive perceptual quality (**DNSMOS P.835** SIG/BAK/OVRL, Reddy et al., ICASSP 2022).
- **Expected Contribution:** Directly answers reviewer requests for multi-dimensional objective assessment and verifies whether fine-tuning gains hold under non-intrusive perceptual estimation (not calibrated to PESQ).
- **Implementation & Data:** Reload locked `edinburgh_16k.tar` (824 test WAV pairs) + `best_val_pesq.th` on Colab GPU (or local RTX 4060 once PyTorch/`denoiser` is installed). Generate/cache all 824 enhanced WAVs for Noisy, Spectral Gating, Zero-Shot `dns48`, and Fine-Tuned `dns48`; compute SI-SDR in PyTorch/NumPy and DNSMOS P.835 via official Microsoft ONNX weights (`onnxruntime`).
- **Compute & Time:** **Inference-only.** ~10–25 minutes total on a single L4/T4/RTX 4060 GPU.
- **Risks:** Low. Requires ensuring exact 16 kHz alignment and distinguishing DNSMOS (non-intrusive estimate) from reference-based PESQ/SI-SDR.
- **Recommendation:** **Essential** (highest scientific return per minute of compute).

---

### Experiment A: Loss Function Ablation (L1-Only, MR-STFT-Only, L1 + MR-STFT)
- **Scientific Purpose:** Quantify the isolated contribution of time-domain L1 versus Multi-Resolution STFT (`L_sc + L_mag`) during domain-adaptive fine-tuning of `dns48`.
- **Expected Contribution:** Establishes whether spectral convergence/log-magnitude penalties are strictly required during fine-tuning or whether L1-only suffices, eliminating ambiguity in the composite loss design.
- **Implementation & Data:** Reuse `src/training/trainer.py` and `configs/config.yaml` with `seed=42` and identical 26-speaker train / 2-speaker val splits:
  1. `L1-only`: `l1_weight=1.0`, `stft_loss=false` (15 epochs)
  2. `MR-STFT-only`: `l1_weight=0.0`, `stft_sc_factor=0.1` (or `1.0`), `stft_mag_factor=0.1` (or `1.0`) (15 epochs)
  3. Existing baseline: `L1 + 0.1·L_sc + 0.1·L_mag` (already completed — reuse verbatim).
- **Hardware & Runtime:** 1× NVIDIA L4 GPU (`~4.2 GB VRAM`). Each 15-epoch run takes ~65–75 min → **2.2–2.8 GPU hours total** for the 2 new runs + test evaluation. (On T4 GPU: ~4.5–5.5 h; on local RTX 4060 8 GB: ~3.0–4.0 h).
- **Development Effort:** **2–3 hours** (minor config/CLI flag updates + evaluation table integration).
- **Risks:** `MR-STFT-only` without time-domain L1 can exhibit phase/DC drift or scale instability; requires gradient-norm monitoring and learning-rate sanity check.
- **Recommendation:** **Recommended** (strongly strengthens methodological rigor for journal/conference revision).

---

### Experiment B: Multi-Seed Fine-Tuning Repetitions (≥ 3 Random Seeds)
- **Scientific Purpose:** Measure training stochasticity (data shuffling, worker seeding, Adam trajectory) and verify that the +0.3977 PESQ / +0.0179 STOI improvement is not a lucky single-seed (`seed=42`) artifact.
- **Expected Contribution:** Enables reporting **mean ± SD across 3 independent fine-tuning seeds** (e.g., `seed ∈ {42, 123, 456}`), directly resolving single-seed reproducibility concerns.
- **Implementation & Data:** Run `scripts/06_finetune_demucs.py` identically for `seed=123` and `seed=456` (reusing verified `seed=42` checkpoint), select each run's `best_val_pesq.th` on the 770-utterance validation split, and evaluate on the locked 824-utterance test set.
- **Hardware & Runtime:** 1× NVIDIA L4 GPU. 2 additional 15-epoch runs → **2.2–2.8 GPU hours total**.
- **Development Effort:** **1.5–2.5 hours** (automated multi-seed runner + aggregate mean/SD reporting).
- **Risks:** Low. Main risk is Colab session timeout (~90–120 min idle/runtime cap), mitigated by per-epoch Drive checkpointing already implemented in `trainer.py`.
- **Recommendation:** **Recommended** (clean, low-risk, high credibility boost).

---

### Experiment C: Training Causal Demucs `dns48` From Scratch on VoiceBank-DEMAND
- **Scientific Purpose:** Separate the value of **DNS 2020 pretraining + 15-epoch fine-tuning** from **training the same causal `dns48` architecture from random initialization** on the exact same 26-speaker VoiceBank-DEMAND split.
- **Expected Contribution:** Answers whether DNS pretraining genuinely improves generalization under our leakage-free split and provides a controlled comparison against Défossez et al. (2020) without split/augmentation confounds.
- **Implementation & Data:** Initialize `Demucs(hidden=48, causal=True, ...)` randomly (no pretrained weights), adjust learning rate (`lr=3e-4` per Défossez et al. 2020, vs. `5e-5` used for fine-tuning), and train for **60–100 epochs** until validation PESQ plateaus.
- **Hardware & Runtime:** At `~270 s/epoch` on NVIDIA L4:
  - 60 epochs: **~4.5 GPU hours**
  - 100 epochs: **~7.5–9.0 GPU hours** (or **~2.0–4.0 h** on A100).
- **Development Effort:** **3–4 hours** (LR schedule/warmup tuning + scratch initialization flag + checkpoint management).
- **Risks:** Medium–High. Training from scratch on only 8.76 hours of audio without synthetic Remix/Shift/BandMask augmentation risks overfitting or under-converging; Colab session limits require multi-session resume discipline.
- **Recommendation:** **Optional** (high compute cost relative to incremental insight; perform only if reviewers insist on pretraining-vs.-scratch isolation).

---

### Experiment D: Controlled Comparisons with Recent Models (2022–2025) — Inference-Only Feasibility
- **Scientific Purpose:** Situate fine-tuned causal `dns48` against modern 2022–2025 architectures evaluated under the **exact same 824-utterance test set, 16 kHz PCM_16 files, and metric implementations** (PESQ, STOI, SI-SDR, DNSMOS).
- **Pretrained Checkpoint Availability & Inference-Only Feasibility:**
  1. **DeepFilterNet2 / DeepFilterNet3 (Schröter et al., 2022–2023; Causal, 48 kHz native):** Official MIT/Apache-2.0 PyTorch/Rust checkpoints publicly available (`pip install deepfilternet`). *Protocol note:* operates natively at 48 kHz (requires resampling 16 kHz→48 kHz→16 kHz or evaluating on 48 kHz VoiceBank-DEMAND with explicit disclosure). **Inference-only: Feasible.**
  2. **MP-SENet (Lu et al., Interspeech 2023; Non-causal, 16 kHz):** Official GitHub repo (`yxlu-0102/MP-SENet`) provides pretrained VoiceBank-DEMAND 16 kHz checkpoints. **Inference-only: Feasible** (must explicitly label as *non-causal* and trained on 28 VoiceBank-DEMAND speakers).
  3. **CMGAN (Cao et al., Interspeech 2022; Non-causal, 16 kHz):** Official GitHub repo (`ruizhecao96/CMGAN`) provides pretrained VoiceBank-DEMAND 16 kHz weights. **Inference-only: Feasible** (non-causal).
  4. **SEMamba (Chao et al., IEEE SLT 2024; Non-causal/Causal, 16 kHz):** Official repo (`RoyChao19477/SEMamba`) provides pretrained weights, though `mamba-ssm` requires Linux + CUDA ≥ 11.8 compilation (easiest on Colab L4/A100, harder on Windows). **Inference-only: Feasible on Linux/Colab GPU.**
- **Hardware & Runtime:** **Inference-only (Zero Training).** **20–60 minutes total** on 1× L4/T4 GPU across 3–4 models for all 824 utterances.
- **Development Effort:** **4–8 hours** (separate virtual environments/containers to avoid dependency conflicts across `mamba-ssm`, `deepfilternet`, and `denoiser`).
- **Risks:** Medium. Pretrained public checkpoints (MP-SENet, CMGAN, SEMamba) were trained on all 28 VoiceBank-DEMAND training speakers (not our 26-speaker split), and most are non-causal — comparisons must explicitly annotate causality and training-split differences.
- **Recommendation:** **Essential** (evaluating at least 1 modern causal model like DeepFilterNet3 + 1–2 modern non-causal SOTA models like MP-SENet/CMGAN under identical metrics dramatically elevates journal competitiveness at very low compute cost).

---

### Experiment E: Genuine Streaming / Real-Time Benchmark (RTF, Latency, Memory)
- **Scientific Purpose:** Empirically verify whether fine-tuned `dns48` meets real-time streaming constraints (RTF < 1.0, algorithmic + compute latency, and peak RAM/VRAM) on both CPU and GPU.
- **Expected Contribution:** Replaces architectural causality assumptions with reproducible hardware measurements (allowing "Real-Time" to be legitimately supported or accurately bounded by hardware class).
- **Implementation & Protocol:**
  - Use official `denoiser.dsp.Streamer` (frame-by-frame causal chunking, matching Demucs stride/lookahead) on `best_val_pesq.th`.
  - Document exact hardware (CPU model/threads, GPU model, CUDA/PyTorch versions), audio lengths (e.g., 2 s, 5 s, 10 s test utterances), **warm-up passes** (≥ 10 iterations excluded from timing), **repeated measurements** (≥ 50 iterations with `torch.cuda.synchronize()` on GPU and `time.perf_counter()` on CPU), **RTF = wall-clock processing time / audio duration**, **algorithmic lookahead + per-frame compute latency (ms)**, and **peak RSS RAM / CUDA VRAM**.
  - Explicitly separate **offline full-utterance inference** from **chunk-by-chunk streaming inference**.
- **Hardware & Runtime:** Local CPU (`Intel Core i7-13700H`, 1-thread & multi-thread) + Local GPU (`RTX 4060 Laptop`) + Colab GPU (`NVIDIA L4`). **15–45 minutes** execution time.
- **Development Effort:** **3–5 hours** (streaming harness + JSON telemetry logging + table/figure generation).
- **Risks:** Low. Requires setting up a clean Python/PyTorch/`denoiser` environment and retrieving `best_val_pesq.th` from Google Drive.
- **Recommendation:** **Essential** if restoring "Real-Time" to the paper; **Recommended** otherwise to strengthen deployment discussion.

---

## 3. Prioritized Stage 2 Execution Roadmap

| Phase | Included Experiments | Total Compute Time | Dev Effort | Rationale |
| :---: | :--- | :---: | :---: | :--- |
| **Phase 2A (Zero-Training High-ROI)** | **E0** (SI-SDR + DNSMOS P.835) + **E** (Streaming RTF/Latency) + **D** (DeepFilterNet3 & MP-SENet/CMGAN inference) | **~0.8–2.0 h** | 9–16 h | Zero retraining; resolves metric breadth, streaming proof, and 2022–2025 baseline comparisons in one Colab/local session. |
| **Phase 2B (Core Rigor Training)** | **A** (L1-only & MR-STFT-only ablation) + **B** (2 additional seeds: 123, 456) | **~4.5–5.6 h** (L4 GPU) | 3.5–5.5 h | Directly validates loss design and multi-seed stability on the exact 26/2/2 split. |
| **Phase 2C (Optional Deep Dive)** | **C** (Train `dns48` from scratch, 60–100 epochs) | **~4.5–9.0 h** (L4 GPU) | 3–4 h | Optional isolation of DNS pretraining benefit; execute only if target venue demands scratch baseline. |

*No Stage 2 experiment will be initiated without explicit user approval.*
