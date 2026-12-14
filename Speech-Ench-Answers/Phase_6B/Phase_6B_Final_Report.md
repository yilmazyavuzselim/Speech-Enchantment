# Phase 6B Final Report — Non-Training Experiments, Academic Improvements, and GitHub Synchronization

**Project:** Single-Channel Speech Enhancement (VoiceBank-DEMAND, 16 kHz, Causal Demucs `dns48`)  
**Repository:** `yilmazyavuzselim/Speech-Enchantment` (Branch: `main`)  
**Strict Compliance:** Zero model training, zero fine-tuning, zero weight modification, and zero alteration of original Phase 3A–5B artifacts.

---

## 1. Gerçekleştirilen Çalışmalar (Completed Work)

Existing unmodified Epoch 14 checkpoint (`best_val_pesq.th`, `226,478,148` bytes, retrieved read-only from Google Drive into local scratch cache) and the locked 824-utterance 16 kHz VoiceBank-DEMAND test set (`edinburgh_16k.tar`, extracted read-only to scratch) were evaluated locally on **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** and **Intel Core i7-13700H (14c/20t, 31.75 GB RAM)** using an isolated Python 3.11.18 + PyTorch `2.6.0+cu124` environment:

1. Computed **SI-SDR (dB)** and **DNSMOS P.835 (SIG, BAK, OVRL)** across all **824/824** test utterances for all four core conditions (`noisy`, `spectral_gating`, `dns48_zeroshot`, `dns48_finetuned`).
2. Benchmarked **offline full-utterance** AND **chunk-by-chunk causal streaming (`DemucsStreamer`, 16.0 ms stride, 41.31 ms lookahead)** inference latency, RTF, P95 latency, and memory on both **GPU and CPU**.
3. Executed **zero-training inference comparisons** on the exact same 824 test utterances using one modern **causal** model (**DeepFilterNet3**, 2023) and one **non-causal** model (**MetricGAN+**, 2021 via SpeechBrain).
4. Expanded **824-utterance error analysis** with measured acoustic waveform diagnostics (RMS level ratio, 250 ms onset leakage, silent-frame residual noise floor).
5. Updated the **2021–2026 literature review** (36 verified primary references, including 2025–2026 Interspeech/ICASSP/arXiv studies).
6. Updated the **revised academic manuscript** (`DOCX`, `PDF`, `MD`), regenerated publication-quality figures (`Figures 3–6`), and synchronized the full structured repository to GitHub.

---

## 2. Hesaplanan Yeni Metrikler: SI-SDR ve DNSMOS P.835 ($N = 824$)

All four core conditions were evaluated on the exact same 824 official test utterances (`0` missing/failed samples; source: [metrics_summary.csv](experiments/metrics_summary.csv), [si_sdr_results.csv](experiments/si_sdr_results.csv), [dnsmos_results.csv](experiments/dnsmos_results.csv)).

| Condition ($N=824$) | PESQ Mean ± SD | STOI Mean ± SD | SI-SDR dB Mean ± SD (Med) | SI-SDR Min / Max | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL Mean ± SD (Med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Noisy Input** | 1.9719 ± 0.7532 | 0.9211 ± 0.0709 | 8.4438 ± 5.6183 (7.3856) | -3.12 / 17.10 | 3.3226 | 3.1181 | 2.6866 ± 0.5455 (2.8325) |
| **Spectral Gating** | 1.4232 ± 0.2848 | 0.8234 ± 0.0655 | 5.3206 ± 2.6189 (5.0170) | -4.27 / 12.46 | 2.9304 | 3.9414 | 2.6456 ± 0.3208 (2.6922) |
| **DNS48 Zero-Shot** | 2.5203 ± 0.6258 | 0.9300 ± 0.0638 | 18.2466 ± 2.9808 (18.3888) | 5.62 / 26.22 | 3.3718 | **4.0554** | 3.1139 ± 0.2333 (3.1566) |
| **DNS48 Fine-Tuned (Ep 14)** | **2.9180 ± 0.6483** | **0.9480 ± 0.0507** | **18.3581 ± 3.4079 (18.4782)** | 6.59 / 28.12 | **3.5044** | 3.9900 | **3.1910 ± 0.1993 (3.2251)** |

### Paired Fine-Tuned minus Zero-Shot Analysis ($N=824$)
- **SI-SDR:** Mean `+0.1114 dB` (SD `2.1872`, Med `+0.1101`, Range `-8.05` to `+9.90 dB`), improved on **`443/824` (`53.76%`)** utterances.
- **DNSMOS P.835 SIG (Speech Quality):** Mean **`+0.1326`** (SD `0.1330`, Med `+0.1092`), improved on **`759/824` (`92.11%`)** utterances.
- **DNSMOS P.835 BAK (Background Quality):** Mean **`-0.0653`** (SD `0.1699`, Med `-0.0478`), improved on `258/824` (`31.31%`) utterances.
- **DNSMOS P.835 OVRL (Overall Perceptual Quality):** Mean **`+0.0771`** (SD `0.1449`, Med `+0.0659`), improved on **`613/824` (`74.39%`)** utterances.

**Scientific Interpretation:** PESQ, STOI, SI-SDR, and DNSMOS P.835 measure distinct acoustic dimensions (DNSMOS P.835 is a **non-intrusive** neural ITU-T P.835 estimator, not a clean-reference metric). Fine-tuning with L1 + 0.1·MR-STFT primarily **improved speech naturalness (`SIG +0.1326`, 92.11% wins; `PESQ +0.3977`, 90.78% wins)** while leaving raw waveform SI-SDR nearly neutral (`+0.11 dB`) and slightly relaxing aggressive zero-shot background gating (`BAK -0.0653`), yielding a strong net overall quality improvement (`OVRL +0.0771`).

---

## 3. Güncel Modellerle Karşılaştırma Sonuçları ($N = 824$, Inference-Only)

Source: [modern_models_comparison.csv](experiments/modern_models_comparison.csv).

| Model | Causal | Protocol / Caveat | STOI Mean ± SD | SI-SDR dB Mean ± SD | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | Published Lit. PESQ* |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DNS48 Fine-Tuned (Ours)** | **Yes** | 16 kHz, 26-spk FT (15 ep) | **0.9480 ± 0.0507** | **18.3581 ± 3.4079** | **3.5044** | 3.9900 | 3.1910 | 2.9180 (measured) |
| **DeepFilterNet3** (2023) | **Yes** | Pretrained 48 kHz (`16k→48k→16k`) | 0.9286 ± 0.0615 | 17.6010 ± 3.3838 | 3.4432 | **4.0986** | **3.1951** | 3.17 (literature) |
| **MetricGAN+** (2021) | **No** | Pretrained SpeechBrain 16 kHz, 28-spk VB | 0.9318 ± 0.0578 | 8.5684 ± 3.8237 | 3.2649 | 3.9286 | 2.9621 | 3.15 (literature) |

*\*Published PESQ shown strictly for literature context because local `pesq==0.0.4` Cython compilation requires MSVC C++ Build Tools; STOI, SI-SDR, and DNSMOS P.835 were computed identically on all 824 WAVs.*  
**Key Finding:** Non-causal MetricGAN+ (optimized directly for PESQ) suffers nearly a **10 dB SI-SDR drop** (`8.57 dB`) and lower DNSMOS OVRL (`2.9621`) due to magnitude-only masking with noisy phase, whereas causal Fine-Tuned `dns48` matches causal DeepFilterNet3 on overall DNSMOS (`3.1910` vs. `3.1951`) while outperforming it on STOI (`0.9480` vs. `0.9286`), SI-SDR (`18.36` vs. `17.60 dB`), and speech quality (`SIG 3.5044` vs. `3.4432`).

---

## 4. RTF, Gecikme ve Gerçek Zamanlı Çalışma Analizi

Definition: `RTF = processing_time_sec / audio_duration_sec` (source: [inference_benchmark.csv](experiments/inference_benchmark.csv), [environment_info.json](data/environment_info.json)).

| Mode | Hardware | Chunk / Lookahead | Audio (s) | Mean / Median (ms) | P95 (ms) | RTF | Peak VRAM / RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline Full-Utt ($N=100$) | RTX 4060 Laptop GPU | Full / 0 ms | 253.23 | 39.07 / 33.24 | 79.04 | **0.0154** | 199.28 MB / 1,212 MB |
| Offline Full-Utt ($N=40$) | Intel i7-13700H CPU | Full / 0 ms | 97.91 | 635.73 / 555.13 | 1,107.97 | **0.2597** | — / 1,500 MB |
| Streaming 1-Frame (625 ch) | RTX 4060 Laptop GPU | 16.0 ms / 41.31 ms | 10.00 | 13.89 / 11.59 | **27.85** | **0.8678** | 126.08 MB / 1,257 MB |
| Streaming 1-Frame (625 ch) | Intel i7-13700H CPU | 16.0 ms / 41.31 ms | 10.00 | 46.97 / 45.50 | **81.46** | **2.9354** | — / 1,302 MB |

**Streaming Assessment:** Although offline RTF is well below `1.0` on both GPU (`0.0154`) and CPU (`0.2597`), single-frame 16 ms causal streaming via `DemucsStreamer` (`41.31 ms` algorithmic lookahead window) yields **P95 GPU chunk latency of `27.85 ms` (> 16 ms hop)** and **CPU streaming RTF of `2.9354` (> 1.0, non-real-time)** due to per-frame Python/PyTorch overhead. Consequently, "Real-Time" remains removed from the manuscript title.

---

## 5. Hata Analizi ve Kötüleşen Örnekler

Across all 824 utterances: **616 (74.76%)** improved on both PESQ and STOI; **122 (14.81%)** PESQ↑/STOI↓ (+10 ties); **53 (6.43%)** PESQ↓/STOI↑; **23 (2.79%)** both degraded (only `3` materially on both). Direct waveform diagnostics ([error_analysis.csv](experiments/error_analysis.csv)) confirmed:
- **Zero-Shot Over-Suppression Rescue:** `p257_083` (`bus` 17.5 dB) gained `+1.9962` PESQ, `+0.1524` STOI, `+3.86 dB` SI-SDR, restoring clean RMS alignment (`+0.011 dB`).
- **Silent-Frame Residual Noise (`PESQ↓ / STOI↑`):** `p257_239` (`+21.39 dB` silent residual vs. ZS) and `p257_407` (`+35.53 dB` silent residual) explain why PESQ penalized residual noise while STOI improved (`+0.0955`, `+0.0756`).
- **Short-Utterance Onset Leakage (`STOI↓` & Joint Drops):** Every worst STOI drop (`p257_335`, `p232_242`, `p232_187`, `p232_048`, `p257_427`) occurred on clips `< 2.0 s` with `+2.95` to `+9.48 dB` excess 250 ms onset energy and negative ΔSI-SDR (`-0.41` to `-7.92 dB`).

---

## 6. İstatistiksel Değerlendirme ve İki Konuşmacı Sınırı

All Phase 4D paired tests (`p_Holm = 2.42e-139` PESQ, `3.72e-81` STOI; `d_z = 1.1231` / `0.6458`; 10,000-resample speaker-stratified bootstrap 95% CIs) remain mathematically valid, and **every claim in the revised manuscript is strictly bounded to 824 utterances from two fixed speakers (`p232`, `p257`)**—never claiming 824 independent speakers or speaker-independent generalization.

---

## 7. Literatür Güncellemeleri (2021–2026)

Expanded bibliography to **36 verified primary references** (1:1 citation match), adding 2021–2026 milestones: MetricGAN+ (2021), DeepFilterNet1–3 (2022–2023), DNSMOS P.835 (2022), CMGAN (2022), MP-SENet (2023), SGMSE+ (2023), ICASSP 2023 DNS Challenge (2024), SEMamba (2024), URGENT Challenge (2024), Codec-SE (ICASSP 2025), `aTENNuate` raw-audio SSM (Interspeech 2025), Demographic/Language SE Audit (Interspeech 2025), and `RT-SEMamba` (2026). See [literature_review.md](literature/literature_review.md).

---

## 8. Yapılamayan Çalışmalar ve Nedenleri

- **Local PESQ for External Models (DeepFilterNet3, MetricGAN+):** `pesq==0.0.4` requires Microsoft Visual C++ 14.0+ Build Tools to compile Cython on Windows; therefore STOI, SI-SDR, and DNSMOS P.835 were computed identically on all 824 WAVs while published PESQ is cited strictly as literature context.
- **Training-Required Experiments:** Loss ablations, multi-seed fine-tuning, and scratch training were prohibited in Phase 6B and remain in the Stage 2 roadmap below.

---

## 9. Sonraki Aşama (Eğitim Gerektiren Çalışmalar) Maliyet ve Öncelik Değerlendirmesi

Anchored on verified Colab NVIDIA L4 GPU telemetry (`~270 s/epoch`, `4,189.64 MB` VRAM):

| Experiment | GPU Requirement | Est. Runtime | Tech. Difficulty | Scientific Contribution | Priority |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **L1-only Ablation** (15 ep) | 1× L4 (or RTX 4060) | 1.1–1.4 h (L4) / 1.5–2.0 h (4060) | Low | Isolates waveform L1 vs. MR-STFT contribution | **Recommended** |
| **MR-STFT-only Ablation** (15 ep) | 1× L4 (or RTX 4060) | 1.1–1.4 h (L4) / 1.5–2.0 h (4060) | Medium (DC/phase drift risk) | Completes 3-way loss ablation with existing L1+MR-STFT | **Recommended** |
| **2 Additional Random Seeds** (`123, 456`, 15 ep each) | 1× L4 (or RTX 4060) | 2.2–2.8 h (L4) / 3.0–4.0 h (4060) | Low | Quantifies mean ± SD across 3 seeds | **Recommended** |
| **Scratch Training `dns48`** (60–100 ep) | 1× L4 / A100 | 4.5–9.0 h (L4) / 2.0–4.0 h (A100) | Medium–High | Separates DNS pretraining value from scratch 26-spk training | **Optional** |
| **Additional SOTA Inference** (MP-SENet, CMGAN, SEMamba on Linux/Colab) | 1× L4 / T4 | 0.5–1.0 h (incl. Linux `pesq==0.0.4`) | Medium (`mamba-ssm` CUDA env) | Adds full PESQ + STOI + SI-SDR + DNSMOS across 2022–2024 SOTA | **Recommended** |
