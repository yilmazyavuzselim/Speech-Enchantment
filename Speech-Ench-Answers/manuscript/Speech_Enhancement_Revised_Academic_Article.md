# Domain-Adapted Waveform Speech Enhancement via Fine-Tuning Causal Demucs: Controlled Multi-Metric Evaluation, Streaming Latency Audit, and Error Analysis on VoiceBank-DEMAND

**Editable Manuscript Formats:** [DOCX](Speech_Enhancement_Revised_Academic_Article.docx) | [PDF (10 pages)](Speech_Enhancement_Revised_Academic_Article.pdf)  
**Status:** Phase 6B Revised Academic Manuscript (unpublished project article; editable author placeholders preserved).

---

## Abstract

Pretrained neural waveform speech enhancers provide strong zero-shot denoising, yet acoustic mismatch between pretraining corpora and target environments can leave substantial headroom or cause over-suppression of clean speech. Rather than proposing a novel architecture or loss function, this study presents a controlled, leakage-free empirical evaluation, symmetry-aware paired statistical analysis, multi-metric audit, streaming latency benchmark, and per-utterance error analysis of domain-adaptive fine-tuning for causal Demucs (`dns48`) on the 16 kHz VoiceBank-DEMAND corpus (`12,396` pairs; 26 training, 2 validation, and 2 locked test speakers contributing `824` utterances across 5 unseen noises and 4 SNRs). Fifteen-epoch fine-tuning with a composite L1 plus multi-resolution STFT loss raised validation wideband PESQ from `2.0691` to `2.5691` (Epoch 14). On the locked 824-utterance test set, fine-tuned `dns48` achieved wideband PESQ `2.9180 ± 0.6483`, STOI `0.9480 ± 0.0507`, SI-SDR `18.3581 ± 3.4079 dB`, and non-intrusive DNSMOS P.835 OVRL `3.1910 ± 0.1993` (SIG `3.5044`, BAK `3.9900`)—outperforming noisy speech (`1.9719 / 0.9211 / 8.44 dB / 2.6866`), stationary spectral gating (`1.4232 / 0.8234 / 5.32 dB / 2.6456`), and zero-shot `dns48` (`2.5203 / 0.9300 / 18.25 dB / 3.1139`). Within this two-speaker benchmark, paired testing against zero-shot confirmed robust PESQ (`+0.3977`, 90.78% wins, `p_Holm = 2.42e-139`) and STOI (`+0.0179`, 81.19% wins, `p_Holm = 3.72e-81`) gains, while DNSMOS revealed that fine-tuning primarily improved speech naturalness (SIG `+0.1326`, 92.11% wins) with a slight relaxation in background suppression (BAK `-0.0653`). Inference-only comparison on the same 824 utterances showed fine-tuned `dns48` exceeded pretrained causal DeepFilterNet3 on STOI (`0.9480` vs. `0.9286`) and SI-SDR (`18.36` vs. `17.60 dB`) with comparable DNSMOS OVRL (`3.1910` vs. `3.1951`), and surpassed non-causal MetricGAN+ across STOI (`0.9318`), SI-SDR (`8.57 dB`), and DNSMOS OVRL (`2.9621`). Hardware benchmarking exposed a critical offline-vs.-streaming gap: offline RTF reached `0.0154` (RTX 4060 GPU) and `0.2597` (i7-13700H CPU), whereas 16 ms single-frame causal streaming via `DemucsStreamer` (`41.31 ms` lookahead) yielded RTF `0.8678` (GPU, P95 `27.85 ms`) and `2.9354` (CPU), demonstrating why offline RTF < 1.0 does not guarantee end-to-end streaming real-time operation.

---

## Core Quantitative Tables (Verified Against Phase 4 & Phase 6B CSVs)

### Table 4: Multi-Metric Official Test-Set Benchmark ($N = 824$)

| System / Condition | Causal | PESQ (Mean ± SD) | STOI (Mean ± SD) | SI-SDR dB (Mean ± SD) | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy Input | — | `1.9719 ± 0.7532` | `0.9211 ± 0.0709` | `8.4438 ± 5.6183` | `3.3226` | `3.1181` | `2.6866` |
| Spectral Gating [6] | No | `1.4232 ± 0.2848` | `0.8234 ± 0.0655` | `5.3206 ± 2.6189` | `2.9304` | `3.9414` | `2.6456` |
| DNS48 Zero-Shot [10] | Yes | `2.5203 ± 0.6258` | `0.9300 ± 0.0638` | `18.2466 ± 2.9808` | `3.3718` | `4.0554` | `3.1139` |
| **DNS48 Fine-Tuned (Ep 14)** | **Yes** | **`2.9180 ± 0.6483`** | **`0.9480 ± 0.0507`** | **`18.3581 ± 3.4079`** | **`3.5044`** | **`3.9900`** | **`3.1910`** |
| DeepFilterNet3 [25] (48k→16k) | Yes | *(Lit: 3.17)* | `0.9286 ± 0.0615` | `17.6010 ± 3.3838` | `3.4432` | `4.0986` | `3.1951` |
| MetricGAN+ [24] (28-spk VB) | No | *(Lit: 3.15)* | `0.9318 ± 0.0578` | `8.5684 ± 3.8237` | `3.2649` | `3.9286` | `2.9621` |

### Table 5: Hardware RTF, Latency, and Streaming Audit (`best_val_pesq.th`)

| Mode | Hardware | Chunk / Lookahead | Audio (s) | Mean / Med (ms) | P95 (ms) | RTF | Peak VRAM / RSS (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline Full-Utt ($N=100$) | RTX 4060 Laptop GPU | Full / 0 ms | 253.23 | 39.07 / 33.24 | 79.04 | **0.0154** | 199.28 VRAM / 1,212 RSS |
| Offline Full-Utt ($N=40$) | Intel i7-13700H CPU | Full / 0 ms | 97.91 | 635.73 / 555.13 | 1,107.97 | **0.2597** | — / 1,500 RSS |
| Streaming 1-Frame (625 ch) | RTX 4060 Laptop GPU | 16.0 / 41.31 ms | 10.00 | 13.89 / 11.59 | **27.85** | **0.8678** | 126.08 VRAM / 1,257 RSS |
| Streaming 1-Frame (625 ch) | Intel i7-13700H CPU | 16.0 / 41.31 ms | 10.00 | 46.97 / 45.50 | **81.46** | **2.9354** | — / 1,302 RSS |

---

*Full 10-page formatted IEEE Access–style text, Equations (1)–(4), Figures 1–6, Tables 1–8, and 36 verified primary references (1979–2026) are contained in [Speech_Enhancement_Revised_Academic_Article.docx](Speech_Enhancement_Revised_Academic_Article.docx) and [Speech_Enhancement_Revised_Academic_Article.pdf](Speech_Enhancement_Revised_Academic_Article.pdf), with underlying machine-readable CSV/JSON tables in [../Phase_6B/experiments/](../Phase_6B/experiments/).*
