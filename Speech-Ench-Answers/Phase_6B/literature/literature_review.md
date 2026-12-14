# Comprehensive 2021–2026 Speech Enhancement Literature Review & Comparability Assessment

**Verification Standard:** Every entry below is verified against primary bibliographic records (IEEE Xplore, ISCA Archive, or arXiv.org). **Peer-reviewed publications** and **non-peer-reviewed arXiv preprints** are strictly separated into Section 1 and Section 2. Any metric not explicitly verified from its primary source is marked as *"Not cited / not verified from primary table"*.  
**Fair Comparison Rule:** External published numbers serve strictly as **literature context**. Differing splits, sampling rates, causality constraints, data augmentations, and metric implementations preclude calling cross-paper numbers direct controlled benchmarks.  
**Manuscript Reference Count Check:** The revised manuscript cites **36 verified references (`[1]`–`[36]`)** with an exact 1:1 match (`35` peer-reviewed books/standards/journals/conferences + `1` explicitly labeled arXiv preprint `[36]`).

---

## 1. Peer-Reviewed Journal & Conference Publications (2020–2025)

| Ref | Year | Method / Study | Authors | Peer-Reviewed Venue | Verified DOI | Causality | Dataset | Verified Primary Metric Context | Relevance to Our Study |
| :-: | :-: | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `[10]` | 2020 | **Demucs (`dns48`/`dns64`)** | A. Défossez, G. Synnaeve, Y. Adi | *Proc. Interspeech 2020*, pp. 3291–3295 | `10.21437/Interspeech.2020-2409` | Causal & Non-causal | VoiceBank-DEMAND & DNS 2020 | VB-DEMAND: PESQ **2.93** (causal) – **3.07** (non-causal $H=64$), STOI **0.95** | Exact neural backbone used here. Not directly comparable due to 28-spk scratch training + Remix/Shift/BandMask augmentation vs. our 26-spk 15-epoch fine-tuning. |
| `[24]` | 2021 | **MetricGAN+** | S.-W. Fu, C. Yu, T.-A. Hsieh, P. Plantinga, M. Ravanelli, X. Lu, Y. Tsao | *Proc. Interspeech 2021*, pp. 201–205 | `10.21437/Interspeech.2021-599` | Non-causal | VoiceBank-DEMAND (16 kHz) | Reported PESQ **3.15** | Non-causal metric-targeted GAN; evaluated inference-only on our 824 WAVs for STOI, SI-SDR, and DNSMOS P.835. |
| `[25]` | 2022 | **DeepFilterNet** | H. Schröter, A. N. Escalante-B, T. Rosenkranz, A. Maier | *Proc. IEEE ICASSP 2022*, pp. 7407–7411 | `10.1109/ICASSP43922.2022.9747055` | Causal (48 kHz) | VoiceBank-DEMAND & DNS | VB-DEMAND: PESQ **2.81**, STOI **0.942** (subsequent DFNet2/3 evaluated in preprints/demos; see Section 2) | Primary modern low-complexity causal framework; DFNet3 checkpoint evaluated inference-only on our 824 WAVs (16→48→16 kHz). |
| `[26]` | 2022 | **DNSMOS P.835** | C. K. A. Reddy, V. Gopal, R. Cutler | *Proc. IEEE ICASSP 2022*, pp. 886–890 | `10.1109/ICASSP43922.2022.9746108` | N/A (Metric) | DNS subjective ratings | Non-intrusive ITU-T P.835 SIG / BAK / OVRL estimator | Implemented in Phase 6B via official Microsoft `sig_bak_ovr.onnx` across all 824 test utterances. |
| `[27]` | 2022 | **CMGAN** | R. Cao, S. Abdulatif, B. Yang | *Proc. Interspeech 2022*, pp. 936–940 | `10.21437/Interspeech.2022-517` | Non-causal | VoiceBank-DEMAND (16 kHz) | Reported PESQ **3.41**, SSNR **11.10 dB** | Major 2022 non-causal Conformer + metric discriminator benchmark. |
| `[28]` | 2023 | **MP-SENet** | Y.-X. Lu, Y. Ai, Z.-H. Ling | *Proc. Interspeech 2023*, pp. 3834–3838 | `10.21437/Interspeech.2023-1441` | Non-causal | VoiceBank-DEMAND (16 kHz) | Reported PESQ **3.50** | Explicit parallel magnitude and anti-wrapping phase denoising benchmark. |
| `[29]` | 2023 | **SGMSE+** | J. Richter, S. Welker, J.-M. Lemercier, B. Lay, T. Gerkmann | *IEEE/ACM Trans. Audio, Speech, Language Process.*, vol. 31, pp. 2351–2364, 2023 | `10.1109/TASLP.2023.3285241` | Non-causal (Iterative SDE) | VoiceBank-DEMAND, WSJ0-CHiME3 | Score-based complex-STFT diffusion; prioritizes generative naturalness & cross-corpus robustness (exact single PESQ varies by sampler/hyperparameter $r$; not summarized as a single unverified number) | Highlights generative naturalness vs. regression-metric trade-off and multi-step latency cost. |
| `[30]` | 2024 | **ICASSP 2023 DNS Challenge** | H. Dubey et al. | *IEEE Open J. Signal Process.*, vol. 5, pp. 725–737, 2024 | `10.1109/OJSP.2024.3378602` | Real-time track | DNS 2023 blind sets | ITU-T P.835 & DNSMOS P.835 evaluation protocol | Establishes real-time latency constraints and multi-dimensional P.835 standards. |
| `[31]` | 2024 | **SEMamba** | R. Chao, W.-H. Cheng, M. La Quatra, S. M. Siniscalchi, C.-H. H. Yang, S.-W. Fu, Y. Tsao | *Proc. IEEE SLT 2024*, pp. 302–308 | `10.1109/SLT61566.2024.10832332` | Non-causal & Causal | VoiceBank-DEMAND (16 kHz) | Reported PESQ **3.55** (**3.69** with PCS) | Selective state-space Mamba sequence modeling achieving strong 2024 VoiceBank-DEMAND PESQ. |
| `[32]` | 2024 | **URGENT Challenge** | W. Zhang et al. | *Proc. Interspeech 2024*, pp. 4868–4872 | `10.21437/Interspeech.2024-1239` | Universal track | Multi-corpus, multi-distortion | Multi-metric (PESQ, STOI, DNSMOS, ASR, subjective MOS) | Contextualizes limitations of single-corpus VoiceBank-DEMAND evaluation. |
| `[33]` | 2025 | **Neural Audio Codec Continuous Embeddings SE** | H. Li, J. Q. Yip, T. Fan, E. S. Chng | *Proc. IEEE ICASSP 2025* | `10.1109/ICASSP49660.2025.10890379` | Non-causal | VoiceBank-DEMAND | Evaluated on PESQ & STOI (exact headline number not verified from full PDF; omitted here) | Illustrates 2025 codec-embedding denoising paradigm. |
| `[34]` | 2025 | **aTENNuate (Deep SSMs on Raw Audio)** | Y. R. Pei, R. Shrivastava, F. Sidharth | *Proc. Interspeech 2025* | `10.21437/Interspeech.2025-19` | Causal / Online | VoiceBank-DEMAND | Evaluated on PESQ with explicit latency constraints (exact headline number not verified from full PDF; omitted here) | Direct 2025 causal raw-waveform SSM successor to Demucs-style time-domain architectures. |
| `[35]` | 2025 | **Demographic & Language SE Evaluation** | J. Giraldo, A. Peiró-Lilja, C. Armentano-Oller, R. Zevallos, C. España-Bonet | *Proc. Interspeech 2025* | `10.21437/Interspeech.2025-1760` | Evaluation Audit | VoiceBank-DEMAND + multi-language corpora | Documents generalization gaps across speaker demographics & languages | Directly reinforces our explicit two-speaker VoiceBank-DEMAND generalization boundary. |

---

## 2. Non-Peer-Reviewed arXiv Preprints & Workshop/Demo Extensions (2022–2026)

*The items below are explicitly classified as **preprints / technical demo reports** (not peer-reviewed archival journal articles) and are never presented as peer-reviewed results.*

| Ref | Year | Title / System | Authors | Status & Verified Identifier | Causality | Verified Primary Context | Relevance |
| :-: | :-: | :--- | :--- | :--- | :---: | :--- | :--- |
| — | 2022–2023 | **DeepFilterNet2 / DeepFilterNet3** | H. Schröter et al. | IWAENC 2022 / Interspeech 2023 Demo Preprints (`arXiv:2205.05474`, `arXiv:2305.08227`) | Causal (48 kHz) | Reported VB-DEMAND PESQ **3.08** (DFNet2) / **3.17** (DFNet3), STOI **0.943 / 0.944** | Source of the public `deepfilternet==0.5.6` DeepFilterNet3 checkpoint evaluated in Phase 6B. |
| — | 2025 | **Schrödinger Bridge Mamba for One-Step Speech Enhancement (SBM)** | J. Yang, S. Wang, C. Wu, L. Guo, F. Fan | **arXiv Preprint** (`arXiv:2510.16834`, Oct 2025) | Non-causal / Fast 1-step | Combines Schrödinger Bridge optimal transport with Mamba for one-step denoising/dereverberation (exact VB-DEMAND number omitted pending peer-reviewed publication) | Illustrates 2025 fast single-step generative Mamba research trajectory. |
| `[36]` | 2026 | **RT-SEMamba: Real-Time Speech Enhancement Mamba via Progressive Knowledge Distillation** | R. Chao, S.-F. Huang, M. La Quatra, S. M. Siniscalchi, W.-H. Cheng, S.-W. Fu, Y. Tsao | **arXiv Preprint** (`arXiv:2608.12099`, Aug 2026; listed on arXiv as Interspeech submission/acceptance — cited strictly as arXiv preprint pending archival DOI) | Fully Causal (25 ms constraint) | Reported VB-DEMAND PESQ **3.32** (8-layer teacher) / **3.18** (1-layer distilled student) | Illustrates 2026 fixed-state causal streaming Mamba with progressive distillation. |

---

## 3. Comparability Assessment with Original Défossez et al. (2020)

| Dimension | Défossez et al. (Interspeech 2020) `[10]` | Our Study (Fine-Tuned `dns48`) | Direct Controlled Benchmark? |
| :--- | :--- | :--- | :---: |
| **Initialization** | Trained from scratch on VoiceBank-DEMAND | Fine-tuned from DNS 2020 pretrained `dns48` | No |
| **Training Speakers** | 28 speakers | 26 speakers (2 speakers `p226`, `p287` held out for validation) | No |
| **Data Augmentation** | Remix, BandMask, Shift, RevEcho | None (deterministic 4.0 s windowing, 2.0 s stride) | No |
| **Test Set & SD Convention** | 824 utterances (16 kHz) | 824 utterances (16 kHz mono `PCM_16`; `ddof=1` sample SD) | Matched test IDs |
| **Reported PESQ / STOI** | PESQ 2.93 (causal)–3.07 (non-causal $H=64$), STOI 0.95 | PESQ **2.9180 ± 0.6487**, STOI **0.9480 ± 0.0507** | **Context only** |
