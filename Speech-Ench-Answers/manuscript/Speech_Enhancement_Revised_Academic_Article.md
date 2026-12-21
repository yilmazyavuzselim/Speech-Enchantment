# Domain-Adapted Waveform Speech Enhancement via Fine-Tuning Causal Demucs: Controlled Multi-Metric Evaluation, Loss Ablation, Streaming Latency Audit, and Error Analysis on VoiceBank-DEMAND

**Editable Manuscript Formats:** [DOCX](Speech_Enhancement_Revised_Academic_Article.docx) | [PDF](Speech_Enhancement_Revised_Academic_Article.pdf)  
**Status:** Phase 7 Revised & Consistency-Audited Manuscript (unpublished academic project article; 36 verified references: 35 peer-reviewed + 1 explicitly labeled arXiv preprint `[36]`).  
**Standard Deviation Convention:** All condition-level and paired SD values uniformly use **unbiased sample SD (`ddof=1`, $N-1=823$)** derived directly from `Phase_6B/experiments/` and `Phase_7/experiments/`.

---

## Abstract

Pretrained neural waveform speech enhancers provide strong zero-shot denoising, yet acoustic mismatch between pretraining corpora and target environments can leave substantial headroom or cause over-suppression of clean speech. Rather than proposing a novel architecture or loss function, this study presents a controlled, leakage-free empirical evaluation, loss-function ablation, symmetry-aware paired statistical analysis, multi-metric audit, streaming latency benchmark, and per-utterance error analysis of domain-adaptive fine-tuning for causal Demucs (`dns48`) on the 16 kHz VoiceBank-DEMAND corpus (`12,396` pairs; 26 training, 2 validation, and 2 locked test speakers contributing `824` utterances across 5 unseen noises and 4 SNRs). Fifteen-epoch fine-tuning with a composite L1 plus multi-resolution STFT (MR-STFT) loss raised validation wideband PESQ from `2.0691` to `2.5691` (Epoch 14). On the locked 824-utterance test set (`ddof=1`), Epoch 14 fine-tuned `dns48` achieved wideband PESQ `2.9180 ± 0.6487`, STOI `0.9480 ± 0.0507`, SI-SDR `18.3581 ± 3.4079 dB`, and non-intrusive DNSMOS P.835 OVRL `3.1910 ± 0.2072` (SIG `3.5044`, BAK `3.9900`)—outperforming noisy speech (`1.9719 / 0.9211 / 8.4438 dB / 2.6866`), stationary spectral gating (`1.4232 / 0.8234 / 5.3206 dB / 2.6456`), and zero-shot `dns48` (`2.5203 / 0.9300 / 18.2466 dB / 3.1139`). Within these 824 utterances from two fixed speakers, paired testing confirmed utterance-level PESQ (`+0.3977`, 90.78% wins, `p_Holm = 2.42e-139`) and STOI (`+0.0179`, 81.19% wins, `p_Holm = 3.72e-81`) gains without claiming speaker-independent generalization. A controlled three-arm loss ablation starting from the identical pretrained `dns48` weights (`seed=42`, `45/45` runtime batch-0 hashes and full `767 × 15` ordering verified via deterministic `DataLoader` reconstruction) isolated complementary roles: L1-only maximized waveform fidelity (SI-SDR `18.8113 dB`) but trailed on PESQ (`2.8062`) and DNSMOS OVRL (`3.1403`); MR-STFT-only drove perceptual quality (PESQ `2.9126`, DNSMOS OVRL `3.1949`) but degraded SI-SDR below zero-shot (`17.9821 dB`, `-0.2645 dB`, `p_Holm = 8.47e-06`); combining `L1 + 0.1·MR-STFT` (controlled Epoch 9) achieved the highest STOI (`0.9483`) and recovered `+0.6245 dB` SI-SDR over MR-STFT-only (`18.6067 dB`, 93.7% wins, `p_Holm = 3.92e-125`) while maintaining DNSMOS OVRL (`3.1931`). Hardware benchmarking exposed a sharp offline-vs.-streaming gap: offline RTF reached `0.0154` (RTX 4060 GPU) and `0.2597` (i7-13700H CPU), whereas 16.0 ms single-frame streaming via `DemucsStreamer` (`total_length = 41.31 ms` = `37.31 ms` context + `4.00 ms` resample lookahead) yielded RTF `0.8678` (GPU, P95 `27.85 ms`) and `2.9354` (CPU).

---

## Core Quantitative Tables (Unified `ddof=1` Sources: `Phase_6B/experiments/` & `Phase_7/experiments/`)

### Table 4: Multi-Metric Official Test-Set Benchmark ($N = 824$, Two Fixed Speakers `p232` & `p257`)

| System / Condition | Causal | PESQ (Mean ± SD) | STOI (Mean ± SD) | SI-SDR dB (Mean ± SD) | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy Input | — | `1.9719 ± 0.7536` | `0.9211 ± 0.0710` | `8.4438 ± 5.6183` | `3.3226` | `3.1181` | `2.6866` |
| Spectral Gating `[6]` | No | `1.4232 ± 0.2850` | `0.8234 ± 0.0655` | `5.3206 ± 2.6189` | `2.9304` | `3.9414` | `2.6456` |
| DNS48 Zero-Shot `[10]` | Yes | `2.5203 ± 0.6261` | `0.9300 ± 0.0639` | `18.2466 ± 2.9808` | `3.3718` | `4.0554` | `3.1139` |
| **DNS48 Fine-Tuned (Ep 14)** | **Yes** | **`2.9180 ± 0.6487`** | **`0.9480 ± 0.0507`** | **`18.3581 ± 3.4079`** | **`3.5044`** | **`3.9900`** | **`3.1910`** |
| DeepFilterNet3 `[25]` (`16→48→16k`) | Yes | `N/A (not local)` | `0.9286 ± 0.0615` | `17.6010 ± 3.3838` | `3.4432` | `4.0986` | `3.1951` |
| MetricGAN+ `[24]` (`16k, 28-spk`) | No | `N/A (not local)` | `0.9318 ± 0.0578` | `8.5684 ± 3.8237` | `3.2649` | `3.9286` | `2.9621` |

### Table 9: Phase 7 Controlled Loss Function Ablation ($N = 824$, Unbiased Sample SD `ddof=1`)

| Model Arm (Val Ep) | PESQ All (`p232` / `p257`) | STOI All (`p232` / `p257`) | SI-SDR dB All (`p232` / `p257`) | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DNS48 Zero-Shot (Ep 0) | `2.5203 ± 0.6261` (`2.654 / 2.399`) | `0.9300 ± 0.0639` (`0.940 / 0.921`) | `18.2466 ± 2.9808` (`19.13 / 17.44`) | `3.3718` | `4.0554` | `3.1139` |
| Exp A: L1 Only (Ep 14) | `2.8062 ± 0.6424` (`2.927 / 2.696`) | `0.9457 ± 0.0523` (`0.950 / 0.941`) | **`18.8113 ± 3.3954`** (`19.67 / 18.03`) | `3.4437` | `3.9881` | `3.1403` |
| Exp B: MR-STFT Only (Ep 14) | **`2.9126 ± 0.6366`** (`3.035 / 2.801`) | `0.9475 ± 0.0513` (`0.950 / 0.945`) | `17.9821 ± 3.3285` (`18.84 / 17.20`) | **`3.5114`** | `3.9871` | **`3.1949`** |
| **Exp C: Combined Ctrl (Ep 9)** | `2.8776 ± 0.6039` (`2.991 / 2.774`) | **`0.9483 ± 0.0505`** (`0.951 / 0.946`) | `18.6067 ± 3.3269` (`19.50 / 17.79`) | `3.5048` | `3.9928` | `3.1931` |
| Historical Ph3B Combined (Ep 14) | `2.9180 ± 0.6487` (`3.035 / 2.811`) | `0.9480 ± 0.0507` (`0.950 / 0.946`) | `18.3581 ± 3.4079` (`19.23 / 17.57`) | `3.5044` | `3.9900` | `3.1910` |

### Table 10: Paired Holm–Bonferroni Statistical Comparisons ($N = 824$, 54-Test Family)

| Comparison (A − B) | Metric | Mean Diff [95% Boot CI] | Win A (%) | Cohen's $d_z$ / $r_{rb}$ | $p_{\text{Holm}}$ (Wilcoxon) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| L1 Only − Combined Ctrl | PESQ / STOI | `-0.0714 [-0.0869, -0.0557]` / `-0.0027` | `36.2 / 39.8` | `-0.3158 / -0.3670` (PESQ) | `1.70e-18` / `3.03e-11` |
| L1 Only − Combined Ctrl | SI-SDR / OVRL | `+0.2046 [+0.1325, +0.2785]` / `-0.0527` | `67.2 / 25.6` | `+0.1923 / +0.3346` (SI-SDR) | `2.03e-15` / `6.97e-54` |
| MR-STFT − Combined Ctrl | PESQ / STOI | `+0.0350 [+0.0239, +0.0455]` / `-0.0008` | `68.9 / 39.7` | `+0.2232 / +0.4945` (PESQ) | `2.82e-33` / `7.52e-04` |
| **MR-STFT − Combined Ctrl** | **SI-SDR / OVRL** | **`-0.6245 [-0.6629, -0.5875]` / `+0.0019`** | **`6.3 / 51.9`** | **`-1.1377 / -0.9635` (SI-SDR)** | **`3.92e-125` / `1.000` (n.s.)** |
| L1 Only − MR-STFT Only | PESQ / SI-SDR | `-0.1064 [-0.1241, -0.0889]` / `+0.8291` | `29.4 / 84.0` | `+0.7296 / +0.7766` (SI-SDR) | `1.56e-37` / `1.88e-81` |
| Combined Ctrl − Hist. Ep14 | PESQ / SI-SDR | `-0.0404 [-0.0516, -0.0286]` / `+0.2486` | `31.7 / 72.1` | `+0.4907 / +0.5952` (SI-SDR) | `1.03e-34` / `4.88e-48` |

---

*Full formatted IEEE Access–style text, Equations (1)–(4), Figures 1–7, Tables 1–10, and 36 verified primary references (`[1]`–`[36]`) are contained in [Speech_Enhancement_Revised_Academic_Article.docx](Speech_Enhancement_Revised_Academic_Article.docx) and [Speech_Enhancement_Revised_Academic_Article.pdf](Speech_Enhancement_Revised_Academic_Article.pdf).*
