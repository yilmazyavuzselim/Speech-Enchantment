# Phase 6B Final Report — Non-Training Experiments, Consistency Audit, and GitHub Synchronization

**Project:** Single-Channel Speech Enhancement (VoiceBank-DEMAND, 16 kHz, Causal Demucs `dns48`)  
**Repository:** `yilmazyavuzselim/Speech-Enchantment` (Branch: `main`)  
**Strict Compliance:** Zero model training, zero fine-tuning, zero weight modification, and zero alteration of original Phase 3A–5B artifacts.  
**Standard Deviation Convention:** All condition-level and paired SDs in Phase 6B use **unbiased sample SD (`ddof=1`, $N-1=823$)** computed directly from `experiments/per_utterance_metrics.csv` and `experiments/modern_models_per_utterance.csv`. Historical Phase 4 JSON summaries used population SD (`ddof=0`, $N=824$), differing by $\sqrt{824/823} \approx 1.0006$ (at most `0.0004` in PESQ SD and `0.0001` in STOI SD). See [Phase_6B_Final_Consistency_Audit.md](Phase_6B_Final_Consistency_Audit.md).

---

## 1. Gerçekleştirilen Çalışmalar (Completed Work)

Existing unmodified Epoch 14 checkpoint (`best_val_pesq.th`, `226,478,148` bytes) and the locked 824-utterance 16 kHz VoiceBank-DEMAND test set (`edinburgh_16k.tar`) were evaluated locally (read-only) on **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** and **Intel Core i7-13700H (14c/20t, 31.75 GB RAM)** using Python `3.11.18` + PyTorch `2.6.0+cu124`:

1. Computed **SI-SDR (dB)** and **DNSMOS P.835 (SIG, BAK, OVRL)** across all **824/824** test utterances for all four core conditions (`noisy`, `spectral_gating`, `dns48_zeroshot`, `dns48_finetuned`).
2. Benchmarked **offline full-utterance** AND **chunk-by-chunk causal streaming (`DemucsStreamer`, `stride=16.00 ms`, `total_length=41.31 ms` input buffer window)** on both GPU and CPU.
3. Executed **zero-training inference comparisons** on the exact same 824 aligned test utterances using pretrained causal **DeepFilterNet3** and non-causal **MetricGAN+**.
4. Expanded **824-utterance error analysis** with directly measured acoustic waveform diagnostics strictly separated from explanatory hypotheses.
5. Updated the **2021–2026 literature review** separating **peer-reviewed publications** from **arXiv preprints** (`36` verified references in the manuscript: `35` peer-reviewed + `1` explicitly labeled arXiv preprint `[36]`).
6. Synchronized the revised manuscript (`DOCX`, `PDF`, `MD`), reports (`MD`, `DOCX`), CSV/JSON files, scripts, and figures to GitHub and Desktop.

---

## 2. Hesaplanan Yeni Metrikler: SI-SDR ve DNSMOS P.835 ($N = 824$, `ddof=1`)

All four core conditions were evaluated on the exact same 824 utterances (`0` missing samples; source: [metrics_summary.csv](experiments/metrics_summary.csv), [si_sdr_results.csv](experiments/si_sdr_results.csv), [dnsmos_results.csv](experiments/dnsmos_results.csv)).

| Condition ($N=824$) | PESQ Mean ± SD | STOI Mean ± SD | SI-SDR dB Mean ± SD (Med) | SI-SDR Min / Max | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL Mean ± SD (Med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Noisy Input** | 1.9719 ± 0.7536 | 0.9211 ± 0.0710 | 8.4438 ± 5.6183 (7.3856) | -3.1235 / 17.0967 | 3.3226 | 3.1181 | 2.6866 ± 0.5455 (2.8325) |
| **Spectral Gating** | 1.4232 ± 0.2850 | 0.8234 ± 0.0655 | 5.3206 ± 2.6189 (5.0170) | -4.2702 / 12.4606 | 2.9304 | 3.9414 | 2.6456 ± 0.3208 (2.6922) |
| **DNS48 Zero-Shot** | 2.5203 ± 0.6261 | 0.9300 ± 0.0639 | 18.2466 ± 2.9808 (18.3888) | 5.6200 / 26.2182 | 3.3718 | **4.0554** | 3.1139 ± 0.2333 (3.1566) |
| **DNS48 Fine-Tuned (Ep 14)** | **2.9180 ± 0.6487** | **0.9480 ± 0.0507** | **18.3581 ± 3.4079 (18.4782)** | 6.5867 / 28.1167 | **3.5044** | 3.9900 | **3.1910 ± 0.1993 (3.2251)** |

### Paired Fine-Tuned minus Zero-Shot Analysis ($N=824$, Two Fixed Speakers `p232` & `p257`)
- **SI-SDR:** Mean `+0.1114 ± 2.1872 dB` (Med `+0.1101`, Min `-8.0464`, Max `+9.9013 dB`), improved on **`443/824` (`53.76%`)**.
- **DNSMOS P.835 SIG:** Mean **`+0.1326 ± 0.1330`** (Med `+0.1092`), improved on **`759/824` (`92.11%`)**.
- **DNSMOS P.835 BAK:** Mean **`-0.0653 ± 0.1699`** (Med `-0.0478`), improved on `258/824` (`31.31%`).
- **DNSMOS P.835 OVRL:** Mean **`+0.0771 ± 0.1449`** (Med `+0.0659`), improved on **`613/824` (`74.39%`)**.

**Interpretation:** DNSMOS P.835 is a **non-intrusive** neural perceptual estimate (not a clean-reference metric). Fine-tuning left raw waveform SI-SDR nearly neutral (`+0.1114 dB`) while substantially raising speech quality (`SIG +0.1326`, 92.11% wins) and overall perceptual estimate (`OVRL +0.0771`, 74.39% wins) alongside a slight reduction in background score (`BAK -0.0653`).

---

## 3. Güncel Modellerle Karşılaştırma Sonuçları ($N = 824$, Inference-Only, `ddof=1`)

Source: [modern_models_comparison.csv](experiments/modern_models_comparison.csv). All models were evaluated on the exact same `824` utterance IDs, length-aligned (truncated/zero-padded to clean reference sample count) and clipped to `[-1, 1]`. Because local `pesq==0.0.4` compilation requires MSVC Build Tools, PESQ is marked `N/A (not local)` for external models; literature PESQ context is reported strictly in [literature_review.md](literature/literature_review.md) and excluded from direct experimental comparison columns.

| Model | Causal | Sampling & Training Caveat | PESQ (Local) | STOI Mean ± SD | SI-SDR dB Mean ± SD | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DNS48 Fine-Tuned (Ours)** | **Yes** | Native 16 kHz; 26-spk FT (15 ep) | **2.9180 ± 0.6487** | **0.9480 ± 0.0507** | **18.3581 ± 3.4079** | **3.5044** | 3.9900 | 3.1910 |
| **DeepFilterNet3** (`0.5.6`) | **Yes** | `16→48→16 kHz` resample; DNS+VB | N/A (not local) | 0.9286 ± 0.0615 | 17.6010 ± 3.3838 | 3.4432 | **4.0986** | **3.1951** |
| **MetricGAN+** (`sb 1.1.2`) | **No** | Native 16 kHz; 28-spk VB-DEMAND | N/A (not local) | 0.9318 ± 0.0578 | 8.5684 ± 3.8237 | 3.2649 | 3.9286 | 2.9621 |

**Interpretation:** On the identical 824 test files, fine-tuned `dns48` exceeded DeepFilterNet3 on STOI (`0.9480` vs. `0.9286`), SI-SDR (`18.3581` vs. `17.6010 dB`), and DNSMOS SIG (`3.5044` vs. `3.4432`) with comparable OVRL (`3.1910` vs. `3.1951`), and exceeded MetricGAN+ across STOI, SI-SDR, and DNSMOS OVRL. A plausible contributing factor for MetricGAN+'s lower SI-SDR (`8.5684 dB`), consistent with prior literature, is that MetricGAN+ optimizes a spectral-mask PESQ surrogate rather than a waveform-fidelity objective; isolating magnitude versus phase effects would require dedicated ablation.

---

## 4. RTF, Gecikme ve `DemucsStreamer` Pencere Analizi

**Exact Definitions (verified directly in `denoiser/demucs.py`):**
- **`RTF = processing_time_sec / audio_duration_sec`**.
- **`P95 Latency`:** 95th percentile of timed wall-clock compute time per utterance (offline) or per chunk (streaming) after warm-up (`torch.cuda.synchronize()` on GPU).
- **`chunk_stride`:** `256 samples (16.00 ms)` output hop emitted per `num_frames=1` step.
- **`frame_length = demucs.valid_length(1)`:** `597 samples (37.31 ms)` minimum encoder/decoder input context window.
- **`resample_lookahead`:** `64 samples (4.00 ms)` explicit resampler future lookahead.
- **`total_length = frame_length + resample_lookahead`:** `661 samples (41.31 ms)` — the **total input buffering/context window** required in `DemucsStreamer.pending` before emitting one `16.00 ms` chunk (i.e., `16.00 ms` stride + `25.31 ms` extra buffering beyond the emitted chunk; **NOT** `41.31 ms` of pure future lookahead added on top of `16.00 ms`).

| Mode | Hardware | Stride / Total Input Window | Audio (s) | Mean / Median (ms) | P95 (ms) | RTF | Peak VRAM / RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline Full-Utt ($N=100$) | RTX 4060 Laptop GPU | Full / 0 ms | 253.23 | 39.07 / 33.24 | 79.04 | **0.0154** | 199.28 MB / 1,212 MB |
| Offline Full-Utt ($N=40$) | Intel i7-13700H CPU | Full / 0 ms | 97.91 | 635.73 / 555.13 | 1,107.97 | **0.2597** | — / 1,500 MB |
| Streaming 1-Frame (625 ch) | RTX 4060 Laptop GPU | 16.0 / 41.31 ms | 10.00 | 13.89 / 11.59 | **27.85** | **0.8678** | 126.08 MB / 1,257 MB |
| Streaming 1-Frame (625 ch) | Intel i7-13700H CPU | 16.0 / 41.31 ms | 10.00 | 46.97 / 45.50 | **81.46** | **2.9354** | — / 1,302 MB |

---

## 5. Hata Analizi (Doğrudan Gözlemler vs. Olası Açıklamalar)

Across all 824 utterances: **616 (74.76%)** improved on both PESQ and STOI; **122 (14.81%)** PESQ↑/STOI↓ (+10 ties); **53 (6.43%)** PESQ↓/STOI↑; **23 (2.79%)** both degraded (only `3` materially on both). Source: [error_analysis.csv](experiments/error_analysis.csv).
- **Direct Observations:** (1) `p257_083` (`bus` 17.5 dB) recovered from noisy PESQ `4.0215` → zero-shot `1.7045` → fine-tuned `3.7007` (`+1.9962` PESQ, `+0.1524` STOI, `+3.8632 dB` SI-SDR, RMS `+0.011 dB` vs. clean); (2) `p257_239` and `p257_407` (`PESQ↓ / STOI↑`) exhibited `+21.39 dB` and `+35.53 dB` higher silent-frame energy than zero-shot; (3) all five worst STOI drops (`p257_335`, `p232_242`, `p232_187`, `p232_048`, `p257_427`) occurred on clips `< 2.0 s` with `+2.95` to `+9.48 dB` excess 250 ms onset energy and negative ΔSI-SDR (`-0.41` to `-7.92 dB`).
- **Possible Explanations / Hypotheses (Unverified Without Targeted Ablation / Listening):** Relaxed silent-frame attenuation (consistent with aggregate DNSMOS `BAK -0.0653`) may raise pause noise penalized by PESQ while preserving speech articulation; short utterances may provide limited context for causal LSTM state warm-up at clip start.

---

## 6. İstatistiksel Değerlendirme ve İki Konuşmacı Sınırı

All paired tests (`p_Holm = 2.42e-139` PESQ, `3.72e-81` STOI; `d_z = 1.1231` / `0.6458`; 10,000-resample speaker-stratified bootstrap 95% CIs) quantify **utterance-level consistency within the 824 test utterances from two fixed speakers (`p232`, `p257`)**. Neither paired p-values nor within-speaker bootstrap CIs establish speaker-independent population generalization across unseen speakers, accents, or languages.

---

## 7. Literatür Güncellemeleri (2021–2026)

Expanded to **36 verified manuscript references** (`35` peer-reviewed + `1` explicitly labeled arXiv preprint `[36]`), with peer-reviewed papers and arXiv preprints strictly separated in [literature_review.md](literature/literature_review.md).

---

## 8. Eğitim Gerektiren Stage 2 Çalışmalarının Maliyet ve Öncelik Değerlendirmesi

| Experiment | GPU Requirement | Est. Runtime | Difficulty | Expected Contribution | Priority |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **L1-only Ablation** (15 ep) | 1× L4 / RTX 4060 | 1.1–1.4 h (L4) / 1.5–2.0 h (4060) | Low | Isolates waveform L1 contribution | **Recommended** |
| **MR-STFT-only Ablation** (15 ep) | 1× L4 / RTX 4060 | 1.1–1.4 h (L4) / 1.5–2.0 h (4060) | Medium | Completes 3-way loss ablation | **Recommended** |
| **2 Additional Seeds (`123, 456`)** | 1× L4 / RTX 4060 | 2.2–2.8 h (L4) / 3.0–4.0 h (4060) | Low | Reports 3-seed mean ± SD | **Recommended** |
| **Scratch Training `dns48`** (60–100 ep) | 1× L4 / A100 | 4.5–9.0 h (L4) / 2.0–4.0 h (A100) | Medium–High | Separates DNS pretraining benefit | **Optional** |
| **Linux/Colab SOTA Inference + `pesq==0.0.4`** | 1× L4 / T4 | 0.5–1.0 h (inference-only) | Medium | Adds exact local PESQ for DFNet3, MetricGAN+, MP-SENet, SEMamba | **Recommended** |
