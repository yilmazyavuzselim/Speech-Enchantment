# Phase 7 Final Report — Controlled Loss Function Ablation Study for Demucs `dns48`

**Repository:** `yilmazyavuzselim/Speech-Enchantment` (branch: `main`)  
**Canonical Local Project Root:** `C:\Projects\Speech-Enhancement\` (migrated outside OneDrive prior to Experiments B and C; legacy backup copies preserved untouched)  
**Statistical Dispersion Convention:** Unbiased sample standard deviation (`ddof = 1`, $N - 1$) across all metrics and tables  

---

## 1. Executive Summary

To isolate the individual and combined contributions of the time-domain waveform $L_1$ loss and the Multi-Resolution STFT (MR-STFT) loss used during Phase 3B fine-tuning of causal Demucs `dns48`, we conducted a strictly controlled three-arm ablation study on the Edinburgh VoiceBank-DEMAND 16 kHz dataset. Every arm initialized from the **exact same official pretrained `dns48` checkpoint** (`dns48-11decc9d8e3f0998.th`, SHA-256 `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`), ran on the same local GPU (**NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM**, PyTorch `2.6.0+cu124`), used identical hyperparameters (`seed = 42`, Adam `lr = 5e-5`, `batch_size = 16`, `epochs = 15`, `grad_clip = 5.0`, constant LR, `15/15` runtime-logged batch-0 hashes verified plus full `767 × 15` batch ordering confirmed via deterministic `DataLoader` reconstruction in `data/dataloader_batch_order_manifest.json`), and applied the same validation-only checkpoint selection rule (`best_val_pesq.th` on the 770 held-out validation utterances from speakers `p226` and `p287`).

On the locked 824-utterance official test set (two fixed speakers: `p232`, $n = 393$; `p257`, $n = 431$; zero failed evaluations across all `4,944` utterance-condition evaluations), the ablation establishes a clear, statistically significant **perceptual-quality vs. waveform-fidelity trade-off**:

1. **Time-Domain $L_1$ Only (Exp A, Ep 14)** maximizes **waveform fidelity** (**SI-SDR = `18.8113 dB`**, `+0.5646 dB` over Zero-Shot, `+0.8291 dB` over MR-STFT Only, Holm-adjusted Wilcoxon $p = 1.88 \times 10^{-81}$), while significantly improving PESQ (`2.8062`, `+0.2859` vs Zero-Shot) and STOI (`0.9457`, `+0.0157`), yet lags behind spectral-loss arms on PESQ (`-0.1064` vs MR-STFT Only; `-0.0714` vs Combined Control) and DNSMOS SIG/OVRL (`-0.0678` / `-0.0546` vs MR-STFT Only).
2. **MR-STFT Only (Exp B, Ep 14)** drives the **largest controlled perceptual quality gain** (**PESQ = `2.9126`**, `+0.3923` over Zero-Shot; **DNSMOS SIG = `3.5114`**, **DNSMOS OVRL = `3.1949`**), **but actively degrades SI-SDR below the pretrained Zero-Shot baseline** (`17.9821 dB` vs `18.2466 dB`, **`-0.2645 dB`**, $p_{\text{Holm}} = 8.47 \times 10^{-6}$, winning on only `40.3%` of utterances). Because MR-STFT supervises spectral magnitudes without direct time-domain phase/sample anchoring, waveform alignment drifts away from the clean reference.
3. **Combined Loss Control (Exp C, Ep 9: $L_1 + 0.1 \times \text{MR-STFT}$)** resolves this trade-off: it achieves the **highest STOI (`0.9483`)** of all tested conditions, **recovers `+0.6245 dB` of SI-SDR over MR-STFT Only** (`18.6067` vs `17.9821 dB`, winning on **`93.7%`** of utterances, $d_z = +1.1377$, $r_{rb} = +0.9635$, $p_{\text{Holm}} = 3.92 \times 10^{-125}$), stays `+0.3600 dB` above Zero-Shot, and retains DNSMOS OVRL statistically indistinguishable from MR-STFT Only (`3.1931` vs `3.1949`, $p_{\text{Holm}} = 1.000$).
4. **Validation-Plateau Sensitivity (Controlled Exp C Ep 9 vs. Historical Phase 3B Colab L4 Ep 14):** Both runs used the identical combined loss and achieved nearly identical validation trajectories (`Ep 9–14` Val PESQ plateau `2.55–2.57`). Because local RTX 4060 validation PESQ peaked marginally at Epoch 9 (`2.5589` vs `2.5584` at Epoch 14, a `0.0005` difference), strict adherence to validation-only selection selected Epoch 9 for Exp C, whereas Colab L4 selected Epoch 14 (`2.5691`). On the test set, Exp C (Ep 9) and Historical Phase 3B (Ep 14) have statistically indistinguishable STOI and DNSMOS SIG/BAK/OVRL, while Ep 9 trades `-0.0404` PESQ (`2.8776` vs `2.9180`) for `+0.2486 dB` higher SI-SDR (`18.6067` vs `18.3581 dB`).

---

## 2. Recovery Audit, Storage Migration, and Experimental Controls

### 2.1 Pre-Training Audit & Recovery
- All Phase 3B configuration parameters were recovered directly from `configs/config.yaml`, `src/training/trainer.py`, `src/training/stft_loss.py`, `src/data/dataset.py`, and `results/training_history.csv`.
- Prebuilt `conda-forge` `pesq==0.0.4` (`cp311-win_amd64`) was verified against historical Phase 4 per-utterance outputs (`max_pesq_diff = 0.000000`, `max_stoi_diff = 0.000000`).
- **Experiment A (`l1_only`)** was independently audited after an earlier quota pause and confirmed **Case A (Completed)**: all 15/15 epochs finished (`96.89 min`), all 4 `.th` checkpoints loaded cleanly (`48` tensors, `0` non-finite weights), and no retraining was performed.
- Prior to launching Experiments B and C, the entire repository (`363/363` files, `903.22 MB`, excluding temporary `.tmp.driveupload` files) was safely copied to **`C:\Projects\Speech-Enhancement\`** (outside OneDrive; `238.97 GB` free on `C:`), while preserving both `C:\Users\yilma\OneDrive\Desktop\Speech-Enhancement` and `C:\Users\yilma\Desktop\Speech-Enhancement` untouched. All 14 audited checkpoint/script/manifest SHA-256 hashes matched `100%`.

### 2.2 Frozen Experimental Arms & Control Verification

| Experimental Arm | Objective Function | Init SHA-256 (Prefix) | Batch Order Parity | Duration (min) | Peak GPU Alloc (MB) | Best Val PESQ (Epoch) | Best Val Loss (Epoch) |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| **Exp A: `l1_only`** | $L_{\text{total}} = L_1$ | `11decc9d8e3f0998` | `15/15` Ep-0 + `767×15` recon. | `96.89` | `4,060.24` | `2.4227` (Ep 14) | `0.006768` (Ep 11) |
| **Exp B: `mrstft_only`** | $L_{\text{total}} = 0.1 L_{\text{sc}} + 0.1 L_{\text{mag}}$ | `11decc9d8e3f0998` | `15/15` Ep-0 + `767×15` recon. | `76.65` | `4,193.30` | `2.5741` (Ep 14) | `0.084838` (Ep 11) |
| **Exp C: `combined_control`** | $L_{\text{total}} = L_1 + 0.1 L_{\text{sc}} + 0.1 L_{\text{mag}}$ | `11decc9d8e3f0998` | `15/15` Ep-0 + `767×15` recon. | `75.06` | `4,193.30` | `2.5589` (Ep 9) | `0.091911` (Ep 9) |
| **Historical Phase 3B** *(Colab L4)* | $L_{\text{total}} = L_1 + 0.1 L_{\text{sc}} + 0.1 L_{\text{mag}}$ | `11decc9d8e3f0998` | Colab L4 ref | `67.50` | `4,189.64` | `2.5691` (Ep 14) | `0.0919` (Ep 9) |

*MR-STFT resolutions (identical across all arms): `fft_sizes = [1024, 2048, 512]`, `hop_sizes = [120, 240, 50]`, `win_lengths = [600, 1200, 240]`. Validation split: `770` full-length utterances (`p226`, `p287`). Zero train/val/test speaker overlap.*

![Validation Trajectories](./figures/fig1_training_curves.png)

---

## 3. Official 824-Utterance Test-Set Results

All six conditions were evaluated with identical inference, length alignment, `[-1.0, 1.0]` clipping, and metric implementations (`pesq==0.0.4` wideband, `pystoi` standard, zero-mean SI-SDR, and official Microsoft DNSMOS P.835 `sig_bak_ovr.onnx`). Zero failed or missing samples occurred (`824 / 824` valid per condition).

### 3.1 Aggregate Test-Set Comparison ($N = 824$, Unbiased Sample SD `ddof = 1`)

| Condition | Ep | PESQ (WB) Mean ± SD [Med] | STOI Mean ± SD [Med] | SI-SDR (dB) Mean ± SD [Med] | DNSMOS SIG Mean ± SD | DNSMOS BAK Mean ± SD | DNSMOS OVRL Mean ± SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Noisy Input** | — | `1.9719 ± 0.7536` [`1.7519`] | `0.9211 ± 0.0710` [`0.9467`] | `8.4438 ± 5.6183` [`8.2484`] | `3.3226 ± 0.3016` | `3.1181 ± 0.7131` | `2.6866 ± 0.4534` |
| **DNS48 Zero-Shot** | 0 | `2.5203 ± 0.6261` [`2.4413`] | `0.9300 ± 0.0639` [`0.9502`] | `18.2466 ± 2.9808` [`18.3879`] | `3.3718 ± 0.2194` | `4.0554 ± 0.2121` | `3.1139 ± 0.2286` |
| **Exp A: L1 Only** | 14 | `2.8062 ± 0.6424` [`2.8012`] | `0.9457 ± 0.0523` [`0.9609`] | **`18.8113 ± 3.3954`** [`19.1200`] | `3.4437 ± 0.2054` | `3.9881 ± 0.2256` | `3.1403 ± 0.2250` |
| **Exp B: MR-STFT Only** | 14 | **`2.9126 ± 0.6366`** [`2.9315`] | `0.9475 ± 0.0513` [`0.9633`] | `17.9821 ± 3.3285` [`18.2102`] | **`3.5114 ± 0.1869`** | `3.9871 ± 0.2116` | **`3.1949 ± 0.2072`** |
| **Exp C: Combined Ctrl** | 9 | `2.8776 ± 0.6039` [`2.8891`] | **`0.9483 ± 0.0505`** [`0.9635`] | `18.6067 ± 3.3269` [`18.8878`] | `3.5048 ± 0.1844` | `3.9928 ± 0.2031` | `3.1931 ± 0.2029` |
| **Historical Ph3B** | 14 | `2.9180 ± 0.6487` [`2.9489`] | `0.9480 ± 0.0507` [`0.9634`] | `18.3581 ± 3.4079` [`18.6596`] | `3.5044 ± 0.1872` | `3.9900 ± 0.2063` | `3.1910 ± 0.2072` |

*Note: All DNSMOS values are non-intrusive neural perceptual estimates (not reference-based metrics). Fine-tuning under every loss reduces DNSMOS BAK by ~`0.06–0.07` relative to Zero-Shot (`4.0554` → `3.9871–3.9928`) while substantially increasing DNSMOS SIG (`+0.0719` to `+0.1396`), reflecting a shift from aggressive over-suppression toward better speech-signal preservation.*

### 3.2 Speaker-Stratified Breakdown (`p232`: $n = 393$ vs. `p257`: $n = 431$)

| Condition | Speaker | $n$ | PESQ Mean ± SD | STOI Mean ± SD | SI-SDR (dB) Mean ± SD | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DNS48 Zero-Shot** | `p232` | 393 | `2.6535 ± 0.5916` | `0.9400 ± 0.0600` | `19.1308 ± 3.2031` | `3.4338` | `4.0763` | `3.1824` |
| **Exp A: L1 Only** | `p232` | 393 | `2.9272 ± 0.6032` | `0.9504 ± 0.0494` | **`19.6706 ± 3.6993`** | `3.4952` | `4.0014` | `3.1950` |
| **Exp B: MR-STFT Only** | `p232` | 393 | **`3.0348 ± 0.5840`** | `0.9499 ± 0.0518` | `18.8395 ± 3.4976` | **`3.5453`** | `3.9990` | `3.2346` |
| **Exp C: Combined Ctrl** | `p232` | 393 | `2.9909 ± 0.5597` | **`0.9506 ± 0.0505`** | `19.5009 ± 3.5683` | `3.5430` | `4.0021` | **`3.2355`** |
| **Historical Ph3B** | `p232` | 393 | `3.0351 ± 0.5979` | `0.9504 ± 0.0505` | `19.2271 ± 3.6367` | `3.5426` | `4.0042` | `3.2352` |
| **DNS48 Zero-Shot** | `p257` | 431 | `2.3989 ± 0.6327` | `0.9209 ± 0.0660` | `17.4405 ± 2.5074` | `3.3153` | `4.0363` | `3.0515` |
| **Exp A: L1 Only** | `p257` | 431 | `2.6959 ± 0.6578` | `0.9414 ± 0.0545` | **`18.0277 ± 2.8810`** | `3.3967` | `3.9759` | `3.0905` |
| **Exp B: MR-STFT Only** | `p257` | 431 | **`2.8012 ± 0.6623`** | `0.9453 ± 0.0509` | `17.2003 ± 2.9610` | **`3.4805`** | `3.9762` | **`3.1588`** |
| **Exp C: Combined Ctrl** | `p257` | 431 | `2.7743 ± 0.6246` | **`0.9462 ± 0.0505`** | `17.7913 ± 2.8599` | `3.4700` | `3.9843` | `3.1544` |
| **Historical Ph3B** | `p257` | 431 | `2.8112 ± 0.6750` | `0.9457 ± 0.0509` | `17.5657 ± 2.9753` | `3.4696` | `3.9772` | `3.1507` |

Both speakers exhibit the **exact same directional ordering**: L1 Only leads SI-SDR (`p232: 19.67 dB`, `p257: 18.03 dB`), MR-STFT Only leads controlled PESQ (`p232: 3.0348`, `p257: 2.8012`) while dropping SI-SDR below Zero-Shot on **both** speakers (`-0.2913 dB` on `p232`, `-0.2402 dB` on `p257`), and Combined Control leads STOI on **both** speakers while maintaining high SI-SDR and DNSMOS OVRL.

![Test-Set Metrics Comparison](./figures/fig2_ablation_metrics_comparison.png)

---

## 4. Paired Statistical Comparisons ($N = 824$, Holm–Bonferroni Corrected)

All confidence intervals use 10,000-resample speaker-stratified bootstrapping (`seed = 42`). Multiplicity correction applies Holm–Bonferroni across all 54 overall tests (`9 pairwise comparisons × 6 metrics`). **Scope reminder:** significance applies strictly to paired utterance differences within the two fixed test speakers (`p232`, `p257`) and does not establish unseen-speaker population generalization.

### 4.1 Primary Controlled Ablation Comparisons

| Comparison (A − B) | Metric | Mean Diff (A − B) | 95% Bootstrap CI | Win Rate (A) | Cohen's $d_z$ | Rank-Biserial $r_{rb}$ | Holm-Adj Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L1 Only − Combined Ctrl** | PESQ | `-0.0714` | `[-0.0869, -0.0557]` | `36.2%` | `-0.3158` | `-0.3670` | `1.70e-18` |
| **L1 Only − Combined Ctrl** | STOI | `-0.0027` | `[-0.0035, -0.0018]` | `39.8%` | `-0.2129` | `-0.2874` | `3.03e-11` |
| **L1 Only − Combined Ctrl** | SI-SDR (dB) | **`+0.2046`** | `[+0.1325, +0.2785]` | `67.2%` | `+0.1923` | `+0.3346` | `2.03e-15` |
| **L1 Only − Combined Ctrl** | DNSMOS SIG | `-0.0611` | `[-0.0666, -0.0559]` | `19.2%` | `-0.7702` | `-0.7947` | `2.84e-85` |
| **L1 Only − Combined Ctrl** | DNSMOS OVRL | `-0.0527` | `[-0.0589, -0.0467]` | `25.6%` | `-0.5816` | `-0.6307` | `6.97e-54` |
| **MR-STFT Only − Combined Ctrl** | PESQ | **`+0.0350`** | `[+0.0239, +0.0455]` | `68.9%` | `+0.2232` | `+0.4945` | `2.82e-33` |
| **MR-STFT Only − Combined Ctrl** | STOI | `-0.0008` | `[-0.0013, -0.0004]` | `39.7%` | `-0.1325` | `-0.1656` | `7.52e-04` |
| **MR-STFT Only − Combined Ctrl** | SI-SDR (dB) | **`-0.6245`** | `[-0.6629, -0.5875]` | `6.3%` | **`-1.1377`** | **`-0.9635`** | **`3.92e-125`** |
| **MR-STFT Only − Combined Ctrl** | DNSMOS SIG | `+0.0066` | `[+0.0041, +0.0092]` | `56.2%` | `+0.1767` | `+0.1810` | `1.04e-04` |
| **MR-STFT Only − Combined Ctrl** | DNSMOS OVRL | `+0.0019` | `[-0.0013, +0.0051]` | `51.9%` | `+0.0400` | `+0.0385` | `1.000` *(n.s.)* |
| **L1 Only − MR-STFT Only** | PESQ | `-0.1064` | `[-0.1241, -0.0889]` | `29.4%` | `-0.4142` | `-0.5254` | `1.56e-37` |
| **L1 Only − MR-STFT Only** | STOI | `-0.0018` | `[-0.0027, -0.0009]` | `43.1%` | `-0.1353` | `-0.2126` | `3.01e-06` |
| **L1 Only − MR-STFT Only** | SI-SDR (dB) | **`+0.8291`** | `[+0.7520, +0.9070]` | **`84.0%`** | **`+0.7296`** | **`+0.7766`** | **`1.88e-81`** |
| **L1 Only − MR-STFT Only** | DNSMOS SIG | `-0.0678` | `[-0.0736, -0.0620]` | `16.3%` | `-0.7904` | `-0.8301` | `5.53e-93` |
| **L1 Only − MR-STFT Only** | DNSMOS OVRL | `-0.0546` | `[-0.0610, -0.0482]` | `25.2%` | `-0.5828` | `-0.6371` | `6.26e-55` |

### 4.2 Controlled Arms vs. Zero-Shot and Historical Phase 3B (Colab L4 Ep 14)

| Comparison (A − B) | PESQ Diff ($p_{\text{Holm}}$) | STOI Diff ($p_{\text{Holm}}$) | SI-SDR Diff ($p_{\text{Holm}}$) | DNSMOS OVRL Diff ($p_{\text{Holm}}$) |
| :--- | :---: | :---: | :---: | :---: |
| **L1 Only − Zero-Shot** | `+0.2859` (`9.22e-93`) | `+0.0157` (`6.71e-73`) | **`+0.5646 dB`** (`2.61e-22`) | `+0.0264` (`3.78e-07`) |
| **MR-STFT Only − Zero-Shot** | **`+0.3923`** (`1.71e-105`) | `+0.0175` (`2.73e-76`) | **`-0.2645 dB`** (`8.47e-06`) | **`+0.0810`** (`9.62e-55`) |
| **Combined Ctrl − Zero-Shot** | `+0.3573` (`1.14e-104`) | **`+0.0183`** (`1.32e-80`) | `+0.3600 dB` (`5.01e-08`) | `+0.0792` (`9.18e-55`) |
| **L1 Only − Historical Ph3B** | `-0.1118` (`1.36e-43`) | `-0.0023` (`3.04e-09`) | `+0.4532 dB` (`7.25e-48`) | `-0.0507` (`1.89e-52`) |
| **MR-STFT Only − Historical Ph3B** | `-0.0053` (`0.226`, *n.s.*) | `-0.0005` (`0.648`, *n.s.*) | **`-0.3759 dB`** (`2.54e-107`) | `+0.0039` (`0.136`, *n.s.*) |
| **Combined Ctrl − Historical Ph3B** | `-0.0404` (`1.03e-34`) | `+0.0004` (`0.061`, *n.s.*) | **`+0.2486 dB`** (`4.88e-48`) | `+0.0020` (`1.000`, *n.s.*) |

![Perceptual vs Waveform Trade-Off and Paired Distributions](./figures/fig3_tradeoff_and_distributions.png)

---

## 5. Error Analysis Across Four Disagreement Regimes

Across the 824 test utterances, we quantified four disagreement regimes and analyzed 16 representative utterances (4 per regime; full metrics in [`experiments/error_analysis.csv`](./experiments/error_analysis.csv)) with direct waveform and spectrogram measurements, strictly separating **observed acoustic measurements** from **candidate mechanistic hypotheses**.

### 5.1 Regime Prevalence Across 824 Utterances
1. **L1 improves while MR-STFT degrades (relative to Zero-Shot):** **`270 / 824` (`32.8%`)** on SI-SDR (`33 / 824` on PESQ).
2. **MR-STFT improves while L1 degrades (relative to Zero-Shot):** **`69 / 824` (`8.4%`)** on PESQ (`62 / 824` on STOI).
3. **Combined strictly outperforms both L1 and MR-STFT:** **`79 / 824` (`9.6%`)** on PESQ & STOI simultaneously (`21 / 824` on PESQ, STOI, and SI-SDR simultaneously).
4. **Both individual losses strictly outperform Combined:** **`48 / 824` (`5.8%`)** on PESQ & STOI simultaneously (`2 / 824` on all three metrics; `226 / 824` on PESQ alone, driven largely by Combined Control being selected at Epoch 9 vs Epoch 14).

### 5.2 Representative Case Diagnostics (Observations vs. Hypotheses)

| Regime | Utterance (Spk / Noise / SNR) | Direct Metric & Acoustic Observations | Candidate Mechanistic Hypothesis (Not Proven Causal) |
| :--- | :--- | :--- | :--- |
| **1. L1 ↑, MR-STFT ↓** | `p257_065` (`p257`, `bus`, `7.5 dB`) | L1 reaches PESQ `3.03` & SI-SDR `21.38 dB` (`corr = 0.996`) vs Zero-Shot `2.42 / 18.63 dB`, whereas MR-STFT drops to PESQ `2.04` & SI-SDR `12.72 dB` (`corr = 0.974`), with visible low/mid-band energy residue in silent segments. | Without direct time-domain amplitude/phase supervision, MR-STFT may preserve spectral magnitude envelopes while allowing phase or low-frequency bus-noise drift that reduces time-aligned SI-SDR. |
| **2. MR-STFT ↑, L1 ↓** | `p257_160` (`p257`, `psquare`, `17.5 dB`) | MR-STFT improves PESQ to `3.34` (vs Zero-Shot `3.05`) while L1 degrades PESQ sharply to `1.86` despite achieving high SI-SDR (`19.88 dB`) and `corr = 0.995`; L1 shows slightly stronger high-frequency (>4 kHz) attenuation (`-0.062 dB` vs `-0.030 dB`). | Pure waveform $L_1$ prioritizes high-energy low-frequency sample matching and can under-penalize subtle spectral smearing or residual broadband noise that PESQ penalizes strongly at high SNR. |
| **3. Combined > Both** | `p232_339` (`p232`, `bus`, `7.5 dB`) | Combined beats both individual arms on PESQ (`3.84` vs L1 `3.40`, MR `3.81`), STOI, and SI-SDR (`17.87 dB` vs L1 `14.31`, MR `15.86 dB`), with the closest high-frequency energy balance to clean (`-0.105 dB` vs `-0.148 dB`). | Joint time-domain and multi-resolution spectral regularization appears to constrain both waveform alignment and harmonic sharpness simultaneously on mid-SNR non-stationary noise. |
| **4. Both > Combined** | `p257_060` (`p257`, `psquare`, `12.5 dB`) | Both L1 (`2.64`) and MR-STFT (`2.68`) exceed Combined (`2.42`) on PESQ while L1 leads SI-SDR (`19.83` vs Combined `19.02`, MR `18.43 dB`); all three models show `-0.45` to `-0.66 dB` high-frequency (>4 kHz) attenuation relative to clean. | Competing gradients between $L_1$ and MR-STFT — combined with Epoch 9 stopping on Combined Control — can yield a slightly suboptimal local compromise on specific utterance acoustics. |

![Four-Regime Error Analysis Spectrograms](./figures/fig4_error_case_spectrograms.png)

---

## 6. Direct Answers to the 10 Required Phase 7 Questions

1. **Which loss function performed best?**  
   **No single loss dominated every metric** — the best choice depends on the quality dimension prioritized:
   - **Combined Loss ($L_1 + 0.1 \times \text{MR-STFT}$)** provides the **best overall multi-metric balance**: highest STOI (`0.9483` controlled; `0.9480` historical Ep 14), top-tier DNSMOS OVRL (`3.1931` / `3.1910`), strong PESQ (`2.8776` controlled Ep 9; `2.9180` historical Ep 14), and positive SI-SDR gain over Zero-Shot (`+0.3600 dB` / `+0.1115 dB`).
   - **MR-STFT Only** achieved the highest controlled PESQ (`2.9126`) and DNSMOS SIG/OVRL (`3.5114` / `3.1949`), but at the cost of degrading SI-SDR below Zero-Shot (`-0.2645 dB`).
   - **L1 Only** achieved the highest SI-SDR (`18.8113 dB`), but trailed substantially on PESQ (`2.8062`) and DNSMOS OVRL (`3.1403`).

2. **Did L1-only improve PESQ, STOI, and SI-SDR?**  
   **Yes — on all three metrics relative to DNS48 Zero-Shot:** PESQ `+0.2859` (`p_Holm = 9.22e-93`), STOI `+0.0157` (`p_Holm = 6.71e-73`), and SI-SDR `+0.5646 dB` (`p_Holm = 2.61e-22`).

3. **Did MR-STFT-only improve PESQ, STOI, and SI-SDR?**  
   **No — it improved PESQ (`+0.3923`, `p_Holm = 1.71e-105`) and STOI (`+0.0175`, `p_Holm = 2.73e-76`), but significantly DEGRADED SI-SDR (`-0.2645 dB`, `p_Holm = 8.47e-06`) below Zero-Shot.**

4. **Did combined loss outperform both individual losses?**  
   **Partially (complementary Pareto improvement, not strict dominance on every metric):**
   - Strictly outperformed **both** on **STOI** (`0.9483` vs `0.9457` and `0.9475`, both $p_{\text{Holm}} \le 7.52 \times 10^{-4}$).
   - Outperformed **L1 Only** on PESQ (`+0.0714`), STOI (`+0.0027`), DNSMOS SIG (`+0.0611`), and DNSMOS OVRL (`+0.0527`), and outperformed **MR-STFT Only** on SI-SDR (`+0.6245 dB`, `93.7%` win rate), STOI (`+0.0008`), and DNSMOS BAK (`+0.0057`).
   - Did **not** outperform L1 Only on SI-SDR (`-0.2046 dB`), and Controlled Exp C (Ep 9) trailed MR-STFT Only (Ep 14) on PESQ by `-0.0350` (whereas Historical Combined Ep 14 matched/slightly edged MR-STFT Only on PESQ `2.9180` vs `2.9126`, $p_{\text{Holm}} = 0.226$ n.s., while still beating it by `+0.3759 dB` on SI-SDR).

5. **Which loss contributed most to perceptual quality?**  
   **MR-STFT loss** contributed the overwhelming share of perceptual quality gains: adding MR-STFT to L1 raised PESQ by `+0.0714` to `+0.1118` and DNSMOS SIG/OVRL by `+0.0611 / +0.0527` (`d_z = 0.77` / `0.58`), and MR-STFT alone achieved `99.8%` of Historical Combined's PESQ (`2.9126` vs `2.9180`) and `100.1%` of its DNSMOS OVRL (`3.1949` vs `3.1910`).

6. **Which loss contributed most to waveform fidelity?**  
   **Time-domain $L_1$ loss** was solely responsible for waveform fidelity (SI-SDR) gains: without $L_1$, MR-STFT Only dropped SI-SDR by `-0.2645 dB` below Zero-Shot (`17.9821 dB`); adding $L_1$ restored `+0.6245 dB` (Combined Control `18.6067 dB`, $r_{rb} = +0.9635$) and L1 Only pushed SI-SDR highest to `18.8113 dB` (`+0.8291 dB` above MR-STFT Only).

7. **Were the differences statistically significant?**  
   **Yes.** Within the 824 paired utterances (two fixed test speakers), almost all primary ablation differences survived strict Holm–Bonferroni correction across 54 tests at $p_{\text{Holm}} < 10^{-3}$ (and $p_{\text{Holm}} < 10^{-15}$ for PESQ, SI-SDR, DNSMOS SIG, and DNSMOS OVRL between L1 and Combined/MR-STFT). Exceptions that were **not** statistically significant include DNSMOS BAK between L1 and MR-STFT ($p_{\text{Holm}} = 0.841$) and DNSMOS OVRL between MR-STFT and Combined ($p_{\text{Holm}} = 1.000$).

8. **What are the limitations of the ablation study?**
   - **Single random seed (`seed = 42`):** Quantifies loss differences under one controlled training trajectory, not cross-seed training variance.
   - **Two fixed test speakers (`p232`, `p257`):** All 824 test utterances originate from two speakers; statistical significance cannot be extrapolated to unseen speaker populations.
   - **Single MR-STFT weighting (`0.1`):** Fixed to match Phase 3B (`stft_sc_factor = stft_mag_factor = 0.1`); a loss-weight sweep ($\lambda \in \{0.05, 0.1, 0.25, 0.5\}$) was not run.
   - **Validation-plateau checkpoint variance:** Flat validation PESQ curves between Epochs 9 and 14 (`~0.0005` difference on 770 validation utterances) caused Exp C to select Epoch 9 while Historical Phase 3B selected Epoch 14.
   - **Objective metrics only:** No formal multi-listener subjective listening study (e.g., MUSHRA or ITU-T P.835 human MOS) was conducted.
   - **Scope restricted to causal Demucs `dns48` on VoiceBank-DEMAND 16 kHz:** Findings must not be generalized as universal across other architectures, sampling rates, or noisy speech corpora.

9. **How should the results change the academic manuscript?**
   - Add a dedicated **Controlled Loss Function Ablation Study** subsection in Methodology and Experimental Results/Discussion replacing the earlier "deferred to future work" disclaimer for the L1 vs. MR-STFT ablation.
   - Explicitly attribute **perceptual quality (PESQ, DNSMOS SIG/OVRL)** primarily to MR-STFT and **waveform/phase fidelity (SI-SDR)** to $L_1$, showing that their combination prevents the `-0.2645 dB` SI-SDR degradation caused by MR-STFT alone.
   - Document the **Epoch 9 vs. Epoch 14 validation-plateau sensitivity** honestly as a methodological finding on cross-hardware reproducibility.

10. **What further experiments are justified?**  
    *(Not started in Phase 7 per project scope.)*
    - **Multi-seed fine-tuning** (e.g., 3–5 random seeds for Combined Loss and MR-STFT Only) to quantify run-to-run variance and validation-plateau checkpoint stability.
    - **Loss-weight sensitivity sweep** ($\lambda_{\text{STFT}} \in \{0.02, 0.05, 0.1, 0.25\}$) or phase-aware / complex STFT loss to test whether higher PESQ and higher SI-SDR can be achieved simultaneously.
    - **Multi-speaker external evaluation** (e.g., DNS Challenge blind test set or CHiME) to test unseen-speaker generalization beyond `p232` and `p257`.
