# Domain-Adapted Waveform Speech Enhancement via Fine-Tuning Causal Demucs: Controlled Multi-Metric Evaluation, Loss Ablation, Streaming Latency Audit, and Error Analysis on VoiceBank-DEMAND

**Editable Manuscript Formats:** [DOCX](Speech_Enhancement_Revised_Academic_Article.docx) | [PDF](Speech_Enhancement_Revised_Academic_Article.pdf)  
**Status:** Phase 7 Two-Seed Revised & Consistency-Audited Manuscript (unpublished academic project article; 36 verified references: 35 peer-reviewed + 1 explicitly labeled arXiv preprint `[36]`).  
**Standard Deviation Convention:** All utterance-level ($N = 824$, $N - 1 = 823$) and descriptive two-seed ($k = 2$) SD values uniformly use **unbiased sample SD (`ddof = 1`)** derived directly from `Phase_6B/experiments/`, `Phase_7/experiments/`, and `Phase_7/Seed123/results/`.

---

## Abstract

Pretrained neural waveform speech enhancers provide strong zero-shot denoising, yet acoustic mismatch between pretraining corpora and target environments can leave substantial headroom or cause over-suppression of clean speech. Rather than proposing a novel architecture or loss function, this study presents a controlled, leakage-free empirical evaluation, two-seed loss-function ablation, symmetry-aware paired statistical analysis, multi-metric audit, streaming latency benchmark, and per-utterance error analysis of domain-adaptive fine-tuning for causal Demucs (`dns48`) on the 16 kHz VoiceBank-DEMAND corpus (`12,396` pairs; 26 training, 2 validation, and 2 locked test speakers contributing `824` utterances across 5 unseen noises and 4 SNRs). Fifteen-epoch fine-tuning with a composite L1 plus multi-resolution STFT (MR-STFT) loss raised validation wideband PESQ from `2.0691` to `2.5691` (Epoch 14). On the locked 824-utterance test set (`ddof=1`), Epoch 14 fine-tuned `dns48` achieved wideband PESQ `2.9180 ± 0.6487`, STOI `0.9480 ± 0.0507`, SI-SDR `18.3581 ± 3.4079 dB`, and non-intrusive DNSMOS P.835 OVRL `3.1910 ± 0.1993` (SIG `3.5044`, BAK `3.9900`)—outperforming noisy speech (`1.9719 / 0.9211 / 8.4438 dB / 2.6866`), stationary spectral gating (`1.4232 / 0.8234 / 5.3206 dB / 2.6456`), and zero-shot `dns48` (`2.5203 / 0.9300 / 18.2466 dB / 3.1139`). Within these 824 utterances from two fixed speakers, paired testing confirmed utterance-level PESQ (`+0.3977`, 90.78% wins, `p_Holm = 2.42e-139`) and STOI (`+0.0179`, 81.19% wins, `p_Holm = 3.72e-81`) gains without claiming speaker-independent generalization. A controlled three-arm loss ablation starting from the identical pretrained `dns48` weights across two independent random seeds (`seed=42` and `seed=123`, six runs with verified within-seed `767 × 15` batch-order parity) confirmed consistent complementary trade-offs: L1-only maximized waveform fidelity in both seeds (SI-SDR `18.8113` and `18.8434 dB`, two-seed mean `18.8273 ± 0.0227 dB`, Rank `#1`) while trailing on PESQ (`2.8062` / `2.7794`) and DNSMOS OVRL (`3.1403` / `3.1333`); MR-STFT-only drove perceptual quality with minimal seed sensitivity (PESQ `2.9126` / `2.9085`, two-seed mean `2.9106 ± 0.0030`; DNSMOS OVRL `3.1949` / `3.1933`, Rank `#1`) but degraded SI-SDR below zero-shot in both seeds (`17.9821` and `17.8226 dB`, `-0.2645` and `-0.4240 dB`, `p_Holm ≤ 8.47e-06`); combining `L1 + 0.1·MR-STFT` ranked `#1` on STOI in both seeds (`0.9483` / `0.9483`), consistently recovered SI-SDR over MR-STFT-only (`+0.6245 dB` at Epoch 9 in Seed 42; `+0.3758 dB` at Epoch 11 in Seed 123, both `p_Holm ≤ 4.31e-103`), and matched MR-STFT-only PESQ when selected at matched Epoch 11 (`2.9110` vs. `2.9085`, `p_Holm = 0.214` n.s.), while exposing validation-plateau sensitivity along Epochs 9–14. Inference-only comparison against pretrained causal DeepFilterNet3 and non-causal MetricGAN+, alongside hardware benchmarking (`DemucsStreamer` 16 ms GPU RTF `0.8678`, P95 `27.85 ms`; CPU RTF `2.9354`), clarifies modern multi-metric and real-time deployment trade-offs.

---

## Core Quantitative Tables (Unified `ddof=1` Sources: `Phase_6B/experiments/`, `Phase_7/experiments/` & `Phase_7/Seed123/results/`)

### Table 4: Multi-Metric Official Test-Set Benchmark ($N = 824$, Two Fixed Speakers `p232` & `p257`)

| System / Condition | Causal | PESQ (Mean ± SD) | STOI (Mean ± SD) | SI-SDR dB (Mean ± SD) | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy Input | — | `1.9719 ± 0.7536` | `0.9211 ± 0.0710` | `8.4438 ± 5.6183` | `3.3226` | `3.1181` | `2.6866` |
| Spectral Gating `[6]` | No | `1.4232 ± 0.2850` | `0.8234 ± 0.0655` | `5.3206 ± 2.6189` | `2.9304` | `3.9414` | `2.6456` |
| DNS48 Zero-Shot `[10]` | Yes | `2.5203 ± 0.6261` | `0.9300 ± 0.0639` | `18.2466 ± 2.9808` | `3.3718` | `4.0554` | `3.1139` |
| **DNS48 Fine-Tuned (Ep 14)** | **Yes** | **`2.9180 ± 0.6487`** | **`0.9480 ± 0.0507`** | **`18.3581 ± 3.4079`** | **`3.5044`** | **`3.9900`** | **`3.1910`** |
| DeepFilterNet3 `[25]` (`16→48→16k`) | Yes | `N/A (not local)` | `0.9286 ± 0.0615` | `17.6010 ± 3.3838` | `3.4432` | `4.0986` | `3.1951` |
| MetricGAN+ `[24]` (`16k, 28-spk`) | No | `N/A (not local)` | `0.9318 ± 0.0578` | `8.5684 ± 3.8237` | `3.2649` | `3.9286` | `2.9621` |

### Table 9: Phase 7 Controlled Two-Seed Loss Function Ablation ($N = 824$, Unbiased Sample SD `ddof=1`)

| Model Condition (Seed / Val Ep) | PESQ (Mean ± SD) | STOI (Mean ± SD) | SI-SDR dB (Mean ± SD) | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DNS48 Zero-Shot (— / Ep 0) | `2.5203 ± 0.6261` | `0.9300 ± 0.0639` | `18.2466 ± 2.9808` | `3.3718` | `4.0554` | `3.1139` |
| L1 Only (Seed 42 / Ep 14) | `2.8062 ± 0.6424` | `0.9457 ± 0.0523` | **`18.8113 ± 3.3954`** | `3.4437` | `3.9881` | `3.1403` |
| L1 Only (Seed 123 / Ep 11) | `2.7794 ± 0.6174` | `0.9454 ± 0.0523` | **`18.8434 ± 3.4971`** | `3.4362` | `3.9884` | `3.1333` |
| *L1 Only Two-Seed Mean ± SD (`k=2`)* | *`2.7928 ± 0.0190`* | *`0.9455 ± 0.0002`* | *`18.8273 ± 0.0227`* | *`3.4400 ± 0.0053`* | *`3.9883 ± 0.0002`* | *`3.1368 ± 0.0050`* |
| MR-STFT Only (Seed 42 / Ep 14) | **`2.9126 ± 0.6366`** | `0.9475 ± 0.0513` | `17.9821 ± 3.3285` | **`3.5114`** | `3.9871` | **`3.1949`** |
| MR-STFT Only (Seed 123 / Ep 11) | `2.9085 ± 0.6385` | `0.9479 ± 0.0508` | `17.8226 ± 3.4111` | **`3.5110`** | `3.9845` | **`3.1933`** |
| *MR-STFT Only Two-Seed Mean ± SD (`k=2`)* | *`2.9106 ± 0.0030`* | *`0.9477 ± 0.0003`* | *`17.9024 ± 0.1128`* | *`3.5112 ± 0.0003`* | *`3.9858 ± 0.0018`* | *`3.1941 ± 0.0012`* |
| **Combined Loss (Seed 42 / Ep 9)** | `2.8776 ± 0.6039` | **`0.9483 ± 0.0505`** | `18.6067 ± 3.3269` | `3.5048` | `3.9928` | `3.1931` |
| **Combined Loss (Seed 123 / Ep 11)** | **`2.9110 ± 0.6348`** | **`0.9483 ± 0.0501`** | `18.1984 ± 3.4955` | `3.5022` | `3.9841` | `3.1863` |
| ***Combined Loss Two-Seed Mean ± SD (`k=2`)*** | ***`2.8943 ± 0.0236`*** | ***`0.9483 ± 0.0000`*** | ***`18.4025 ± 0.2887`*** | ***`3.5035 ± 0.0019`*** | ***`3.9884 ± 0.0062`*** | ***`3.1897 ± 0.0048`*** |
| Historical Ph3B Combined (Colab L4 / Ep 14) | `2.9180 ± 0.6487` | `0.9480 ± 0.0507` | `18.3581 ± 3.4079` | `3.5044` | `3.9900` | `3.1910` |

### Table 10: Utterance-Level Paired Holm–Bonferroni Statistical Comparisons ($N = 824$, 54-Test Family Within Each Seed)

| Comparison (A − B) | Seed | Metric | Mean Diff [95% Boot CI] | Win A (%) | Cohen's $d_z$ / $r_{rb}$ | $p_{\text{Holm}}$ (Wilcoxon) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| L1 Only − Combined Loss | 42 | PESQ / SI-SDR | `-0.0714 [-0.0869, -0.0557]` / `+0.2046` | `36.2 / 67.2` | `-0.3158` (PESQ) / `+0.1923` (SDR) | `1.70e-18` / `2.03e-15` |
| L1 Only − Combined Loss | 123 | PESQ / SI-SDR | `-0.1317 [-0.1472, -0.1162]` / `+0.6450` | `23.8 / 83.4` | `-0.5729` (PESQ) / `+0.7429` (SDR) | `1.99e-61` / `1.18e-82` |
| **MR-STFT − Combined Loss** | **42** | **PESQ / SI-SDR** | **`+0.0350 [+0.0239, +0.0455]` / `-0.6245`** | **`68.9 / 6.3`** | **`+0.2232` (PESQ) / `-1.1377` (SDR)** | **`2.82e-33` / `3.92e-125`** |
| **MR-STFT − Combined Loss** | **123** | **PESQ / SI-SDR** | **`-0.0026 [-0.0102, +0.0039]` / `-0.3758`** | **`53.8 / 9.5`** | **`-0.0254` (PESQ) / `-0.8363` (SDR)** | **`0.214` (n.s.) / `4.31e-103`** |
| L1 Only − MR-STFT Only | 42 | PESQ / SI-SDR | `-0.1064 [-0.1241, -0.0889]` / `+0.8291` | `29.4 / 84.0` | `-0.4142` (PESQ) / `+0.7296` (SDR) | `1.56e-37` / `1.88e-81` |
| L1 Only − MR-STFT Only | 123 | PESQ / SI-SDR | `-0.1291 [-0.1459, -0.1121]` / `+1.0208` | `25.1 / 90.2` | `-0.5194` (PESQ) / `+0.9676` (SDR) | `1.94e-54` / `7.07e-106` |
| MR-STFT Only − Zero-Shot | 42 / 123 | SI-SDR (dB) | `-0.2645` (S42) / `-0.4240` (S123) | `40.3 / 36.3` | `-0.1301` (S42) / `-0.1918` (S123) | `8.47e-06` / `2.25e-11` |

---

*Full formatted IEEE Access–style text, Equations (1)–(4), Figures 1–7 (including six-panel two-seed Figure 7), Tables 1–10, and 36 verified primary references (`[1]`–`[36]`) are contained in [Speech_Enhancement_Revised_Academic_Article.docx](Speech_Enhancement_Revised_Academic_Article.docx) and [Speech_Enhancement_Revised_Academic_Article.pdf](Speech_Enhancement_Revised_Academic_Article.pdf).*
