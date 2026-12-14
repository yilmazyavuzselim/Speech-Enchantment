# Domain-Adapted Waveform Speech Enhancement via Fine-Tuning Causal Demucs: Controlled Multi-Metric Evaluation, Streaming Latency Audit, and Error Analysis on VoiceBank-DEMAND

**Editable Manuscript Formats:** [DOCX](Speech_Enhancement_Revised_Academic_Article.docx) | [PDF (11 pages)](Speech_Enhancement_Revised_Academic_Article.pdf)  
**Status:** Phase 6B Final Consistency-Audited Manuscript (unpublished project article; 36 verified references: 35 peer-reviewed + 1 explicitly labeled arXiv preprint `[36]`).  
**Standard Deviation Convention:** All condition-level and paired SD values uniformly use **unbiased sample SD (`ddof=1`, $N-1=823$)** derived directly from `Phase_6B/experiments/per_utterance_metrics.csv` and `modern_models_per_utterance.csv` (earlier historical Phase 4 JSON summaries used `ddof=0`, differing by at most `0.0004` in PESQ SD and `0.0001` in STOI SD).

---

## Abstract

Pretrained neural waveform speech enhancers provide strong zero-shot denoising, yet acoustic mismatch between pretraining corpora and target environments can leave substantial headroom or cause over-suppression of clean speech. Rather than proposing a novel architecture or loss function, this study presents a controlled, leakage-free empirical evaluation, symmetry-aware paired statistical analysis, multi-metric audit, streaming latency benchmark, and per-utterance error analysis of domain-adaptive fine-tuning for causal Demucs (`dns48`) on the 16 kHz VoiceBank-DEMAND corpus (`12,396` pairs; 26 training, 2 validation, and 2 locked test speakers contributing `824` utterances across 5 unseen noises and 4 SNRs). Fifteen-epoch fine-tuning with a composite L1 plus multi-resolution STFT loss raised validation wideband PESQ from `2.0691` to `2.5691` (Epoch 14). On the locked 824-utterance test set (`ddof=1`), fine-tuned `dns48` achieved wideband PESQ `2.9180 ± 0.6487`, STOI `0.9480 ± 0.0507`, SI-SDR `18.3581 ± 3.4079 dB`, and non-intrusive DNSMOS P.835 OVRL `3.1910 ± 0.1993` (SIG `3.5044`, BAK `3.9900`)—outperforming noisy speech (`1.9719 / 0.9211 / 8.4438 dB / 2.6866`), stationary spectral gating (`1.4232 / 0.8234 / 5.3206 dB / 2.6456`), and zero-shot `dns48` (`2.5203 / 0.9300 / 18.2466 dB / 3.1139`). Within these 824 utterances from two fixed speakers, paired testing against zero-shot confirmed utterance-level PESQ (`+0.3977`, 90.78% wins, `p_Holm = 2.42e-139`) and STOI (`+0.0179`, 81.19% wins, `p_Holm = 3.72e-81`) gains without claiming speaker-independent population generalization; DNSMOS sub-scores showed speech-quality improvement (SIG `+0.1326`, 92.11% wins) alongside a slight background-score reduction (BAK `-0.0653`). Inference-only evaluation on the same 824 utterances showed fine-tuned `dns48` exceeded pretrained causal DeepFilterNet3 on STOI (`0.9480` vs. `0.9286`) and SI-SDR (`18.3581` vs. `17.6010 dB`) with comparable DNSMOS OVRL (`3.1910` vs. `3.1951`), and exceeded non-causal MetricGAN+ on STOI (`0.9318`), SI-SDR (`8.5684 dB`), and DNSMOS OVRL (`2.9621`). Hardware benchmarking exposed a sharp offline-vs.-streaming gap: offline RTF reached `0.0154` (RTX 4060 GPU) and `0.2597` (i7-13700H CPU), whereas 16.0 ms single-frame streaming via `DemucsStreamer` (total input buffer window `41.31 ms` = `37.31 ms` context + `4.00 ms` resample lookahead) yielded RTF `0.8678` (GPU, P95 `27.85 ms`) and `2.9354` (CPU), demonstrating why offline RTF < 1.0 does not establish streaming real-time operation.

---

## Core Quantitative Tables (Unified `ddof=1` Source: `Phase_6B/experiments/`)

### Table 4: Multi-Metric Official Test-Set Benchmark ($N = 824$, Two Fixed Speakers `p232` & `p257`)

*Note: External pretrained models (rows 5–6) were run inference-only on the exact same 824 utterances (length-aligned to clean reference, clipped `[-1, 1]`). Local PESQ was not computed for external models (MSVC Build Tools required for `pesq==0.0.4`); published literature PESQ scores appear strictly in the separate Literature Review (`Phase_6B/literature/literature_review.md`) and are excluded from this experimental table.*

| System / Condition | Causal | PESQ (Mean ± SD) | STOI (Mean ± SD) | SI-SDR dB (Mean ± SD) | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Noisy Input | — | `1.9719 ± 0.7536` | `0.9211 ± 0.0710` | `8.4438 ± 5.6183` | `3.3226` | `3.1181` | `2.6866` |
| Spectral Gating `[6]` | No | `1.4232 ± 0.2850` | `0.8234 ± 0.0655` | `5.3206 ± 2.6189` | `2.9304` | `3.9414` | `2.6456` |
| DNS48 Zero-Shot `[10]` | Yes | `2.5203 ± 0.6261` | `0.9300 ± 0.0639` | `18.2466 ± 2.9808` | `3.3718` | `4.0554` | `3.1139` |
| **DNS48 Fine-Tuned (Ep 14)** | **Yes** | **`2.9180 ± 0.6487`** | **`0.9480 ± 0.0507`** | **`18.3581 ± 3.4079`** | **`3.5044`** | **`3.9900`** | **`3.1910`** |
| DeepFilterNet3 `[25]` (`16→48→16k`) | Yes | `N/A (not local)` | `0.9286 ± 0.0615` | `17.6010 ± 3.3838` | `3.4432` | `4.0986` | `3.1951` |
| MetricGAN+ `[24]` (`16k, 28-spk`) | No | `N/A (not local)` | `0.9318 ± 0.0578` | `8.5684 ± 3.8237` | `3.2649` | `3.9286` | `2.9621` |

### Table 5: Hardware RTF, Latency, and `DemucsStreamer` Window Audit (`best_val_pesq.th`)

*Definitions: `RTF = processing_time_sec / audio_duration_sec`; `P95` = 95th percentile of timed per-utterance (offline) or per-chunk (streaming) wall-clock compute time after warm-up; `total_length = 661 samples (41.31 ms)` = `frame_length (597 samples / 37.31 ms)` + `resample_lookahead (64 samples / 4.00 ms)` is the total input buffering/context window required before emitting one `stride = 256 samples (16.00 ms)` output chunk (`25.31 ms` extra buffering beyond the emitted chunk).*

| Mode | Hardware | Stride / Total Window | Audio (s) | Mean / Med (ms) | P95 (ms) | RTF | Peak VRAM / RSS (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline Full-Utt ($N=100$) | RTX 4060 Laptop GPU | Full / 0 ms | 253.23 | 39.07 / 33.24 | 79.04 | **0.0154** | 199.28 VRAM / 1,212 RSS |
| Offline Full-Utt ($N=40$) | Intel i7-13700H CPU | Full / 0 ms | 97.91 | 635.73 / 555.13 | 1,107.97 | **0.2597** | — / 1,500 RSS |
| Streaming 1-Frame (625 ch) | RTX 4060 Laptop GPU | 16.0 / 41.31 ms | 10.00 | 13.89 / 11.59 | **27.85** | **0.8678** | 126.08 VRAM / 1,257 RSS |
| Streaming 1-Frame (625 ch) | Intel i7-13700H CPU | 16.0 / 41.31 ms | 10.00 | 46.97 / 45.50 | **81.46** | **2.9354** | — / 1,302 RSS |

---

*Full 11-page formatted IEEE Access–style text, Equations (1)–(4), Figures 1–6, Tables 1–8, and 36 verified primary references (`[1]`–`[36]`) are contained in [Speech_Enhancement_Revised_Academic_Article.docx](Speech_Enhancement_Revised_Academic_Article.docx) and [Speech_Enhancement_Revised_Academic_Article.pdf](Speech_Enhancement_Revised_Academic_Article.pdf).*
