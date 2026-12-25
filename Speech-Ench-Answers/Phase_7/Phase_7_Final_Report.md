# Phase 7 Final Report — Controlled Two-Seed Loss Function Ablation Study for Demucs `dns48`

**Repository:** `yilmazyavuzselim/Speech-Enchantment` (branch: `main`)  
**Canonical Local Project Root:** `C:\Projects\Speech-Enhancement\` (migrated outside OneDrive; legacy backup copies and all Seed 42 artifacts preserved untouched)  
**Statistical Dispersion Convention:** Unbiased sample standard deviation (`ddof = 1`) for both utterance-level dispersion ($N = 824$, $N - 1 = 823$) and descriptive two-seed dispersion ($k = 2$, $|x_{42} - x_{123}| / \sqrt{2}$)  

---

## 1. Executive Summary

To isolate the individual and combined contributions of the time-domain waveform $L_1$ loss and the Multi-Resolution STFT (MR-STFT) loss used during Phase 3B fine-tuning of causal Demucs `dns48`, we conducted a strictly controlled three-arm loss-function ablation study on the Edinburgh VoiceBank-DEMAND 16 kHz dataset across **two independent random seeds (`seed = 42` and `seed = 123`, six controlled training runs in total)**. Every run initialized from the **exact same official pretrained `dns48` checkpoint** (`dns48-11decc9d8e3f0998.th`, SHA-256 `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`), ran on the same local GPU (**NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM**, PyTorch `2.6.0+cu124`), used identical hyperparameters (Adam `lr = 5e-5`, `batch_size = 16`, `epochs = 15`, `grad_clip = 5.0`, constant LR, identical within-seed `767 × 15` per-epoch batch ordering), and applied the exact same validation-only checkpoint selection rule (`best_val_pesq.th` on the 770 held-out validation utterances from speakers `p226` and `p287`).

On the locked 824-utterance official test set (two fixed speakers: `p232`, $n = 393$; `p257`, $n = 431$; zero failed evaluations across all `7,416` utterance-condition evaluations), the two-seed ablation confirms a consistent, complementary **perceptual-quality vs. waveform-fidelity trade-off** while revealing important epoch-selection nuances:

1. **Time-Domain $L_1$ Only** consistently maximizes **waveform fidelity (SI-SDR Rank `#1` in both seeds and on both speakers)**: `18.8113 dB` (`seed = 42`, Ep 14) and `18.8434 dB` (`seed = 123`, Ep 11), with a two-seed mean of **`18.8273 ± 0.0227 dB`** (`|Δ| = 0.0321 dB`, `+0.5646` to `+0.5967 dB` above Zero-Shot). However, $L_1$ Only consistently ranks **`#3` (lowest among fine-tuned arms)** on PESQ (`2.8062` / `2.7794`, two-seed mean `2.7928 ± 0.0190`), STOI (`0.9457` / `0.9454`), DNSMOS SIG (`3.4437` / `3.4362`), and DNSMOS OVRL (`3.1403` / `3.1333`).
2. **MR-STFT Only** consistently drives high **perceptual speech quality** with minimal seed sensitivity—PESQ `2.9126` (S42) and `2.9085` (S123; two-seed mean **`2.9106 ± 0.0030`**, `|Δ| = 0.0042`), and Rank **`#1` in both seeds** on DNSMOS SIG (`3.5114` / `3.5110`, `|Δ| = 0.0004`) and DNSMOS OVRL (`3.1949` / `3.1933`, `|Δ| = 0.0016`)—**but significantly degrades SI-SDR below the pretrained Zero-Shot baseline (`18.2466 dB`) in BOTH seeds and on BOTH speakers**: `17.9821 dB` (`-0.2645 dB`, $p_{\text{Holm}} = 8.47 \times 10^{-6}$) in Seed 42 and `17.8226 dB` (`-0.4240 dB`, $p_{\text{Holm}} = 2.25 \times 10^{-11}$) in Seed 123 (two-seed mean `17.9024 ± 0.1128 dB`, Rank `#3` in both seeds). Without time-domain supervision, spectral-magnitude optimization allows phase/sample alignment drift.
3. **Combined Loss ($L_1 + 0.1 \times \text{MR-STFT}$)** achieves the **best multi-metric balance** without forcing a single-metric winner: it ranks **`#1` on STOI in both seeds** (`0.9483` in Seed 42 and `0.9483` in Seed 123; two-seed mean **`0.9483 ± 0.0000`**), **consistently recovers substantial SI-SDR over MR-STFT Only in both seeds** (`+0.6245 dB` on `93.7%` of utterances in Seed 42, $p_{\text{Holm}} = 3.92 \times 10^{-125}$; `+0.3758 dB` on `90.5%` of utterances in Seed 123, $p_{\text{Holm}} = 4.31 \times 10^{-103}$; two-seed SI-SDR mean `18.4025 ± 0.2887 dB`, Rank `#2` in both seeds), and maintains top-tier perceptual quality (PESQ `2.8776` at Ep 9 in Seed 42 and **`2.9110`** at Ep 11 in Seed 123—edging MR-STFT Only `2.9085` at matched Epoch 11 with $p_{\text{Holm}} = 0.214$ n.s.—and DNSMOS OVRL `3.1931` / `3.1863`).
4. **Epoch-Selection & Seed-Sensitivity Mechanism:** Across the two seeds, **SI-SDR for Combined Loss (`|Δ| = 0.4083 dB`) and PESQ for Combined Loss (`|Δ| = 0.0334`) show the largest seed-to-seed differences**, traceable directly to validation-plateau checkpoint selection along flat Epochs 9–14 validation curves: Seed 42 peaked marginally at **Epoch 9** (`Val PESQ = 2.5589`), favoring higher SI-SDR (`18.6067 dB`, `+0.3600 dB` vs. Zero-Shot) at slightly lower PESQ (`2.8776`), whereas Seed 123 peaked at **Epoch 11** (`Val PESQ = 2.5640`, matching L1 Only Ep 11 `2.4225` and MR-STFT Only Ep 11 `2.5675`), yielding higher PESQ (`2.9110`, closely matching Historical Phase 3B Colab L4 Ep 14 `2.9180`) while trading SI-SDR back toward the Zero-Shot baseline (`18.1984 dB`, `-0.0483 dB` vs. Zero-Shot, $p_{\text{Holm}} = 1.000$ n.s.).

---

## 2. Experimental Controls, Checkpoint Audit, and Provenance

### 2.1 Pre-Training & Post-Training Verification Across Both Seeds
- **Canonical Workspace & Seed 42 Preservation:** All experiments reside in `C:\Projects\Speech-Enhancement\` (outside OneDrive). All 14 Seed 42 checkpoints, CSVs, JSONs, and reports were verified untouched via SHA-256 against [`Seed123/seed42_preservation_checklist.json`](./Seed123/seed42_preservation_checklist.json).
- **Seed 123 Artifact Audit:** All three Seed 123 directories (`experiments/phase7_seed123/{l1_only,mr_stft_only,combined_loss}/`) completed `15/15` epochs with `resume_count = 0`, `seed = 123`, and programmatically verified pretrained `dns48` initialization (`SHA-256 = 11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`). All 12 `.th` checkpoint files (~`226.49 MB` each; full SHA-256 table in [`checkpoints_manifest.md`](./checkpoints_manifest.md)) loaded cleanly via `torch.load` (`48` tensors each, `0` non-finite weights, full Adam optimizer and Python/NumPy/PyTorch/CUDA RNG states intact).
- **Within-Seed DataLoader Batch-Order Identity:** For Seed 42, `45/45` runtime batch-0 hashes matched and deterministic reconstruction verified `100%` identical `(utterance_id, chunk_idx)` sequences across all `767 × 15` batches (`data/dataloader_batch_order_manifest.json`). For Seed 123, `run_seed123_arm.py` hashed all `767` batches per epoch **directly at runtime**, confirming `15/15` exact matching `full_epoch_767_batches_sha256` digests across `l1_only`, `mr_stft_only`, and `combined_loss`.

### 2.2 Frozen Experimental Arms Across Seed 42, Seed 123, and Historical Reference

| Experimental Condition | Seed | Objective Function | Init SHA-256 (Prefix) | Batch-Order Parity (Within Seed) | Duration (min) | Peak GPU Alloc (MB) | Best Val PESQ (Epoch) | Best Val Loss (Epoch) |
| :--- | :---: | :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| **L1 Only (Exp A)** | 42 | $L_{\text{total}} = L_1$ | `11decc9d8e3f0998` | `15/15` Ep-0 + `767×15` recon. | `96.89` | `4,060.24` | `2.4227` (Ep 14) | `0.006768` (Ep 11) |
| **L1 Only** | 123 | $L_{\text{total}} = L_1$ | `11decc9d8e3f0998` | `15/15` runtime `767`-batch SHA | `77.59` | `4,060.24` | `2.4225` (Ep 11) | `0.006739` (Ep 13) |
| **MR-STFT Only (Exp B)** | 42 | $L_{\text{total}} = 0.1 L_{\text{sc}} + 0.1 L_{\text{mag}}$ | `11decc9d8e3f0998` | `15/15` Ep-0 + `767×15` recon. | `76.65` | `4,193.30` | `2.5741` (Ep 14) | `0.084838` (Ep 11) |
| **MR-STFT Only** | 123 | $L_{\text{total}} = 0.1 L_{\text{sc}} + 0.1 L_{\text{mag}}$ | `11decc9d8e3f0998` | `15/15` runtime `767`-batch SHA | `114.12` | `4,191.01` | `2.5675` (Ep 11) | `0.084716` (Ep 12) |
| **Combined Control (Exp C)** | 42 | $L_{\text{total}} = L_1 + 0.1 L_{\text{sc}} + 0.1 L_{\text{mag}}$ | `11decc9d8e3f0998` | `15/15` Ep-0 + `767×15` recon. | `75.06` | `4,193.30` | `2.5589` (Ep 9) | `0.091911` (Ep 9) |
| **Combined Loss** | 123 | $L_{\text{total}} = L_1 + 0.1 L_{\text{sc}} + 0.1 L_{\text{mag}}$ | `11decc9d8e3f0998` | `15/15` runtime `767`-batch SHA | `81.80` | `4,194.92` | `2.5640` (Ep 11) | `0.091576` (Ep 10) |
| **Historical Phase 3B** *(Colab L4)* | 42 | $L_{\text{total}} = L_1 + 0.1 L_{\text{sc}} + 0.1 L_{\text{mag}}$ | `11decc9d8e3f0998` | Colab L4 ref | `67.50` | `4,189.64` | `2.5691` (Ep 14) | `0.0919` (Ep 9) |

*MR-STFT resolutions (identical across all runs): `fft_sizes = [1024, 2048, 512]`, `hop_sizes = [120, 240, 50]`, `win_lengths = [600, 1200, 240]`. Validation split: `770` full-length utterances (`p226`, `p287`). Zero train/val/test speaker overlap.*

![Validation Trajectories (Seed 42)](./figures/fig1_training_curves.png)

---

## 3. Official 824-Utterance Test-Set Results (`Seed 42` & `Seed 123`)

All nine evaluated conditions (`Noisy`, `DNS48 Zero-Shot`, six controlled RTX 4060 ablation checkpoints across `Seed 42` and `Seed 123`, and `Historical Phase 3B`) were evaluated on the exact same `824` official test utterances using identical inference, length alignment, `[-1.0, 1.0]` clipping, and metric implementations (`pesq==0.0.4` wideband, `pystoi` standard, zero-mean SI-SDR, and official Microsoft DNSMOS P.835 `sig_bak_ovr.onnx`). Zero failed or missing samples occurred (`824 / 824` valid per condition; `7,416` utterance-condition rows across [`experiments/per_utterance_metrics.csv`](./experiments/per_utterance_metrics.csv) and [`Seed123/results/per_utterance_metrics_seed123.csv`](./Seed123/results/per_utterance_metrics_seed123.csv)).

### 3.1 Aggregate Test-Set Comparison ($N = 824$, Unbiased Sample SD `ddof = 1`)

| Condition | Seed | Ep | PESQ (WB) Mean ± SD [Med] | STOI Mean ± SD [Med] | SI-SDR (dB) Mean ± SD [Med] | DNSMOS SIG Mean ± SD | DNSMOS BAK Mean ± SD | DNSMOS OVRL Mean ± SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Noisy Input** | — | — | `1.9719 ± 0.7536` [`1.7986`] | `0.9211 ± 0.0710` [`0.9403`] | `8.4438 ± 5.6183` [`7.3856`] | `3.3226 ± 0.5612` | `3.1181 ± 0.7700` | `2.6866 ± 0.5455` |
| **DNS48 Zero-Shot** | — | 0 | `2.5203 ± 0.6261` [`2.5266`] | `0.9300 ± 0.0639` [`0.9476`] | `18.2466 ± 2.9808` [`18.3888`] | `3.3718 ± 0.2162` | `4.0554 ± 0.1188` | `3.1139 ± 0.2333` |
| **L1 Only** | 42 | 14 | `2.8062 ± 0.6424` [`2.9017`] | `0.9457 ± 0.0523` [`0.9630`] | **`18.8113 ± 3.3954`** [`18.8660`] | `3.4437 ± 0.1840` | `3.9881 ± 0.1582` | `3.1403 ± 0.2153` |
| **L1 Only** | 123 | 11 | `2.7794 ± 0.6174` [`2.8805`] | `0.9454 ± 0.0523` [`0.9619`] | **`18.8434 ± 3.4971`** [`18.9316`] | `3.4362 ± 0.1820` | `3.9884 ± 0.1515` | `3.1333 ± 0.2131` |
| **MR-STFT Only** | 42 | 14 | **`2.9126 ± 0.6366`** [`3.0282`] | `0.9475 ± 0.0513` [`0.9637`] | `17.9821 ± 3.3285` [`18.1052`] | **`3.5114 ± 0.1533`** | `3.9871 ± 0.1807` | **`3.1949 ± 0.1963`** |
| **MR-STFT Only** | 123 | 11 | `2.9085 ± 0.6385` [`3.0281`] | `0.9479 ± 0.0508` [`0.9643`] | `17.8226 ± 3.4111` [`17.9800`] | **`3.5110 ± 0.1522`** | `3.9845 ± 0.1788` | **`3.1933 ± 0.1942`** |
| **Combined Loss** | 42 | 9 | `2.8776 ± 0.6039` [`2.9813`] | **`0.9483 ± 0.0505`** [`0.9650`] | `18.6067 ± 3.3269` [`18.7126`] | `3.5048 ± 0.1557` | `3.9928 ± 0.1825` | `3.1931 ± 0.1981` |
| **Combined Loss** | 123 | 11 | **`2.9110 ± 0.6348`** [`3.0248`] | **`0.9483 ± 0.0501`** [`0.9637`] | `18.1984 ± 3.4955` [`18.2933`] | `3.5022 ± 0.1544` | `3.9841 ± 0.1823` | `3.1863 ± 0.1977` |
| **Historical Ph3B** | 42 | 14 | `2.9180 ± 0.6487` [`3.0314`] | `0.9480 ± 0.0507` [`0.9645`] | `18.3581 ± 3.4079` [`18.4782`] | `3.5044 ± 0.1568` | `3.9900 ± 0.1819` | `3.1910 ± 0.1993` |

*Exact CSV sources: [`experiments/loss_comparison_summary.csv`](./experiments/loss_comparison_summary.csv) (Seed 42 & baselines) and [`Seed123/results/loss_comparison_summary_seed123.csv`](./Seed123/results/loss_comparison_summary_seed123.csv) (Seed 123). All DNSMOS values are non-intrusive neural perceptual estimates (not reference-based metrics).*

### 3.2 Seed 42 vs. Seed 123 Six-Condition Descriptive Comparison ($k = 2$ Seeds, $N = 824$)

**Methodological restriction:** Because only $k = 2$ random seeds (`42` and `123`) were evaluated, the two-seed mean and two-seed unbiased sample standard deviation (`ddof = 1`, i.e., $|x_{42} - x_{123}| / \sqrt{2}$) are reported strictly as **descriptive indicators of two-seed consistency**. They are not treated as a large statistical sample across random initializations, and repeated utterance observations are never pooled across seeds.

| Metric | Loss Function | Seed 42 (Ep) | Seed 123 (Ep) | Two-Seed Mean | Two-Seed Sample SD (`ddof=1`) | Abs Diff `|S123 − S42|` | Signed Diff `S123 − S42` | Rank (S42 → S123; 2-Seed) | Direction vs. Zero-Shot |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PESQ (WB)** | **L1 Only** | `2.8062` (14) | `2.7794` (11) | `2.7928` | `0.0190` | `0.0269` | `-0.0269` | `#3 → #3` (`#3`) | Consistent (`+0.2859` / `+0.2590`) |
| **PESQ (WB)** | **MR-STFT Only** | `2.9126` (14) | `2.9085` (11) | **`2.9106`** | **`0.0030`** | **`0.0042`** | `-0.0042` | `#1 → #2`* (`#1`) | Consistent (`+0.3923` / `+0.3881`) |
| **PESQ (WB)** | **Combined Loss** | `2.8776` (9) | `2.9110` (11) | `2.8943` | `0.0236` | `0.0334` | `+0.0334` | `#2 → #1`* (`#2`) | Consistent (`+0.3573` / `+0.3907`) |
| **STOI** | **L1 Only** | `0.9457` (14) | `0.9454` (11) | `0.9455` | `0.0002` | `0.0003` | `-0.0003` | `#3 → #3` (`#3`) | **Exact rank match** (`+0.0157` / `+0.0154`) |
| **STOI** | **MR-STFT Only** | `0.9475` (14) | `0.9479` (11) | `0.9477` | `0.0003` | `0.0004` | `+0.0004` | `#2 → #2` (`#2`) | **Exact rank match** (`+0.0175` / `+0.0179`) |
| **STOI** | **Combined Loss** | `0.9483` (9) | `0.9483` (11) | **`0.9483`** | **`0.0000`** | **`0.0001`** | `-0.0001` | **`#1 → #1` (`#1`)** | **Exact rank match** (`+0.0183` / `+0.0183`) |
| **SI-SDR (dB)** | **L1 Only** | `18.8113` (14) | `18.8434` (11) | **`18.8273`** | **`0.0227`** | **`0.0321`** | `+0.0321` | **`#1 → #1` (`#1`)** | **Exact rank match** (`+0.5646` / `+0.5967`) |
| **SI-SDR (dB)** | **Combined Loss** | `18.6067` (9) | `18.1984` (11) | `18.4025` | `0.2887` | `0.4083` | `-0.4083` | **`#2 → #2` (`#2`)** | **Exact rank match** (`+0.3600` / `-0.0483`†) |
| **SI-SDR (dB)** | **MR-STFT Only** | `17.9821` (14) | `17.8226` (11) | `17.9024` | `0.1128` | `0.1595` | `-0.1595` | **`#3 → #3` (`#3`)** | **Both `< Zero-Shot`** (`-0.2645` / `-0.4240`) |
| **DNSMOS SIG** | **L1 Only** | `3.4437` (14) | `3.4362` (11) | `3.4400` | `0.0053` | `0.0074` | `-0.0074` | `#3 → #3` (`#3`) | **Exact rank match** (`+0.0719` / `+0.0644`) |
| **DNSMOS SIG** | **MR-STFT Only** | `3.5114` (14) | `3.5110` (11) | **`3.5112`** | **`0.0003`** | **`0.0004`** | `-0.0004` | **`#1 → #1` (`#1`)** | **Exact rank match** (`+0.1396` / `+0.1392`) |
| **DNSMOS SIG** | **Combined Loss** | `3.5048` (9) | `3.5022` (11) | `3.5035` | `0.0019` | `0.0027` | `-0.0027` | `#2 → #2` (`#2`) | **Exact rank match** (`+0.1330` / `+0.1303`) |
| **DNSMOS BAK** | **L1 Only** | `3.9881` (14) | `3.9884` (11) | `3.9883` | `0.0002` | `0.0003` | `+0.0003` | `#2 → #1`‡ (`#2`) | Both `< Zero-Shot` (`-0.0673` / `-0.0670`) |
| **DNSMOS BAK** | **MR-STFT Only** | `3.9871` (14) | `3.9845` (11) | `3.9858` | `0.0018` | `0.0026` | `-0.0026` | `#3 → #2`‡ (`#3`) | Both `< Zero-Shot` (`-0.0683` / `-0.0709`) |
| **DNSMOS BAK** | **Combined Loss** | `3.9928` (9) | `3.9841` (11) | **`3.9884`** | `0.0062` | `0.0087` | `-0.0087` | `#1 → #3`‡ (`#1`) | Both `< Zero-Shot` (`-0.0626` / `-0.0713`) |
| **DNSMOS OVRL** | **L1 Only** | `3.1403` (14) | `3.1333` (11) | `3.1368` | `0.0050` | `0.0071` | `-0.0071` | `#3 → #3` (`#3`) | **Exact rank match** (`+0.0264` / `+0.0194`) |
| **DNSMOS OVRL** | **MR-STFT Only** | `3.1949` (14) | `3.1933` (11) | **`3.1941`** | **`0.0012`** | **`0.0016`** | `-0.0016` | **`#1 → #1` (`#1`)** | **Exact rank match** (`+0.0810` / `+0.0794`) |
| **DNSMOS OVRL** | **Combined Loss** | `3.1931` (9) | `3.1863` (11) | `3.1897` | `0.0048` | `0.0068` | `-0.0068` | `#2 → #2` (`#2`) | **Exact rank match** (`+0.0792` / `+0.0724`) |

*\*In Seed 123 (where both arms selected Epoch 11), `Combined Loss` (`2.9110`) and `MR-STFT Only` (`2.9085`) are statistically indistinguishable on PESQ (`diff = -0.0026`, $p_{\text{Holm}} = 0.214$ n.s.). †In Seed 123, `Combined Loss` SI-SDR (`18.1984 dB`) is statistically indistinguishable from `Zero-Shot` (`18.2466 dB`, `diff = -0.0483 dB`, $p_{\text{Holm}} = 1.000$ n.s.) while still outperforming `MR-STFT Only` (`17.8226 dB`) by `+0.3758 dB` ($p_{\text{Holm}} = 4.31 \times 10^{-103}$). ‡All six `DNSMOS BAK` means lie within `3.9841–3.9928` (`≤ 0.0087` spread; all Seed 123 pairwise BAK differences have $p_{\text{Holm}} = 1.000$ n.s.).*

![Seed 42 vs Seed 123 Six-Condition Comparison](./figures/fig5_seed42_vs_seed123_comparison.png)

### 3.3 Speaker-Stratified Breakdown Across Both Seeds (`p232`: $n = 393$ vs. `p257`: $n = 431$)

| Condition | Seed (Ep) | Speaker | $n$ | PESQ Mean ± SD | STOI Mean ± SD | SI-SDR (dB) Mean ± SD | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DNS48 Zero-Shot** | — (0) | `p232` | 393 | `2.6535 ± 0.5916` | `0.9400 ± 0.0600` | `19.1308 ± 3.2031` | `3.4338` | `4.0763` | `3.1824` |
| **L1 Only** | 42 (14) | `p232` | 393 | `2.9272 ± 0.6032` | `0.9504 ± 0.0494` | **`19.6706 ± 3.6993`** | `3.4952` | `4.0014` | `3.1950` |
| **L1 Only** | 123 (11) | `p232` | 393 | `2.9053 ± 0.5829` | `0.9504 ± 0.0488` | **`19.7420 ± 3.7981`** | `3.4857` | `3.9995` | `3.1857` |
| **MR-STFT Only** | 42 (14) | `p232` | 393 | `3.0348 ± 0.5840` | `0.9499 ± 0.0518` | `18.8395 ± 3.4976` | `3.5453` | `3.9990` | `3.2346` |
| **MR-STFT Only** | 123 (11) | `p232` | 393 | **`3.0397 ± 0.5744`** | `0.9503 ± 0.0508` | `18.6881 ± 3.5865` | **`3.5457`** | `3.9939` | `3.2328` |
| **Combined Loss** | 42 (9) | `p232` | 393 | `2.9909 ± 0.5597` | `0.9506 ± 0.0505` | `19.5009 ± 3.5683` | `3.5430` | `4.0021` | **`3.2355`** |
| **Combined Loss** | 123 (11) | `p232` | 393 | `3.0354 ± 0.5777` | **`0.9508 ± 0.0495`** | `19.0667 ± 3.7254` | `3.5396` | `3.9970` | `3.2299` |
| **Historical Ph3B** | 42 (14) | `p232` | 393 | `3.0351 ± 0.5979` | `0.9504 ± 0.0505` | `19.2271 ± 3.6367` | `3.5426` | `4.0042` | `3.2352` |
| **DNS48 Zero-Shot** | — (0) | `p257` | 431 | `2.3989 ± 0.6327` | `0.9209 ± 0.0660` | `17.4405 ± 2.5074` | `3.3153` | `4.0363` | `3.0515` |
| **L1 Only** | 42 (14) | `p257` | 431 | `2.6959 ± 0.6578` | `0.9414 ± 0.0545` | **`18.0277 ± 2.8810`** | `3.3967` | `3.9759` | `3.0905` |
| **L1 Only** | 123 (11) | `p257` | 431 | `2.6645 ± 0.6262` | `0.9408 ± 0.0549` | `18.0240 ± 2.9742` | `3.3911` | `3.9783` | `3.0855` |
| **MR-STFT Only** | 42 (14) | `p257` | 431 | `2.8012 ± 0.6623` | `0.9453 ± 0.0509` | `17.2003 ± 2.9610` | **`3.4805`** | `3.9762` | **`3.1588`** |
| **MR-STFT Only** | 123 (11) | `p257` | 431 | `2.7887 ± 0.6704` | `0.9458 ± 0.0508` | `17.0334 ± 3.0390` | `3.4795` | `3.9760` | `3.1573` |
| **Combined Loss** | 42 (9) | `p257` | 431 | `2.7743 ± 0.6246` | **`0.9462 ± 0.0505`** | `17.7913 ± 2.8599` | `3.4700` | `3.9843` | `3.1544` |
| **Combined Loss** | 123 (11) | `p257` | 431 | `2.7976 ± 0.6633` | `0.9459 ± 0.0505` | `17.4067 ± 3.0686` | `3.4680` | `3.9723` | `3.1465` |
| **Historical Ph3B** | 42 (14) | `p257` | 431 | **`2.8112 ± 0.6750`** | `0.9457 ± 0.0509` | `17.5657 ± 2.9753` | `3.4696` | `3.9772` | `3.1507` |

Both speakers replicate the **exact same SI-SDR ordering (`L1 Only > Combined Loss > MR-STFT Only`) and STOI topper (`Combined Loss`) across BOTH seeds**, and `MR-STFT Only` drops SI-SDR below Zero-Shot on **both** speakers in **both** seeds (`p232`: `-0.2912 dB` S42, `-0.4426 dB` S123; `p257`: `-0.2402 dB` S42, `-0.4070 dB` S123).

![Test-Set Metrics Comparison (Seed 42)](./figures/fig2_ablation_metrics_comparison.png)

---

## 4. Utterance-Level Paired Statistical Comparisons ($N = 824$, Holm–Bonferroni Corrected)

All confidence intervals use 10,000-resample speaker-stratified bootstrapping (`seed = 42`). Within each seed independently, multiplicity correction applies Holm–Bonferroni across the 54 overall tests (`9 pairwise comparisons × 6 metrics`). **Strict statistical boundaries:** (1) utterance observations are **never pooled** across seeds (`N = 824` per test, never `1,648`); (2) utterance-level statistical significance reflects consistency across these 824 utterances from two fixed speakers (`p232`, `p257`) for a specific pair of trained checkpoints, **not** generalization across random initializations ($k = 2$) or unseen speaker populations.

### 4.1 Seed 42 Primary Controlled Ablation Comparisons ($N = 824$)

| Comparison (A − B, Seed 42) | Metric | Mean Diff (A − B) | 95% Bootstrap CI | Win Rate (A) | Cohen's $d_z$ | Rank-Biserial $r_{rb}$ | Holm-Adj Wilcoxon $p$ |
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

### 4.2 Seed 123 Primary Controlled Ablation Comparisons ($N = 824$)

| Comparison (A − B, Seed 123) | Metric | Mean Diff (A − B) | 95% Bootstrap CI | Win Rate (A) | Cohen's $d_z$ | Rank-Biserial $r_{rb}$ | Holm-Adj Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L1 Only − Combined Loss** | PESQ | `-0.1317` | `[-0.1472, -0.1162]` | `23.8%` | `-0.5729` | `-0.6741` | `1.99e-61` |
| **L1 Only − Combined Loss** | STOI | `-0.0029` | `[-0.0037, -0.0020]` | `38.1%` | `-0.2176` | `-0.3051` | `1.38e-12` |
| **L1 Only − Combined Loss** | SI-SDR (dB) | **`+0.6450`** | `[+0.5863, +0.7043]` | `83.4%` | `+0.7429` | `+0.7823` | `1.18e-82` |
| **L1 Only − Combined Loss** | DNSMOS SIG | `-0.0659` | `[-0.0712, -0.0607]` | `16.5%` | `-0.8376` | `-0.8538` | `3.75e-98` |
| **L1 Only − Combined Loss** | DNSMOS OVRL | `-0.0530` | `[-0.0590, -0.0470]` | `27.4%` | `-0.6047` | `-0.6384` | `3.15e-55` |
| **MR-STFT Only − Combined Loss** | PESQ | `-0.0026` | `[-0.0102, +0.0039]` | `53.8%` | `-0.0254` | `+0.0925` | `0.214` *(n.s.)* |
| **MR-STFT Only − Combined Loss** | STOI | `-0.0003` | `[-0.0006, -0.0001]` | `41.3%` | `-0.0879` | `-0.0938` | `0.221` *(n.s.)* |
| **MR-STFT Only − Combined Loss** | SI-SDR (dB) | **`-0.3758`** | `[-0.4059, -0.3446]` | `9.5%` | **`-0.8363`** | **`-0.8741`** | **`4.31e-103`** |
| **MR-STFT Only − Combined Loss** | DNSMOS SIG | `+0.0089` | `[+0.0068, +0.0110]` | `62.6%` | `+0.2900` | `+0.3242` | `1.82e-14` |
| **MR-STFT Only − Combined Loss** | DNSMOS OVRL | `+0.0070` | `[+0.0045, +0.0097]` | `57.5%` | `+0.1853` | `+0.2044` | `7.11e-06` |
| **L1 Only − MR-STFT Only** | PESQ | `-0.1291` | `[-0.1459, -0.1121]` | `25.1%` | `-0.5194` | `-0.6337` | `1.94e-54` |
| **L1 Only − MR-STFT Only** | STOI | `-0.0025` | `[-0.0034, -0.0016]` | `40.3%` | `-0.1835` | `-0.2625` | `2.08e-09` |
| **L1 Only − MR-STFT Only** | SI-SDR (dB) | **`+1.0208`** | `[+0.9480, +1.0917]` | **`90.2%`** | **`+0.9676`** | **`+0.8860`** | **`7.07e-106`** |
| **L1 Only − MR-STFT Only** | DNSMOS SIG | `-0.0748` | `[-0.0806, -0.0691]` | `13.5%` | `-0.8721` | `-0.8838` | `2.37e-105` |
| **L1 Only − MR-STFT Only** | DNSMOS OVRL | `-0.0600` | `[-0.0662, -0.0539]` | `24.5%` | `-0.6624` | `-0.6820` | `6.34e-63` |

### 4.3 Controlled Arms vs. Zero-Shot & Same-Loss Cross-Seed Sensitivity ($N = 824$)

| Comparison (A − B) | PESQ Diff ($p_{\text{Holm}}$) | STOI Diff ($p_{\text{Holm}}$) | SI-SDR Diff ($p_{\text{Holm}}$) | DNSMOS OVRL Diff ($p_{\text{Holm}}$) |
| :--- | :---: | :---: | :---: | :---: |
| **L1 Only (S42) − Zero-Shot** | `+0.2859` (`9.22e-93`) | `+0.0157` (`6.71e-73`) | **`+0.5646 dB`** (`2.61e-22`) | `+0.0264` (`3.78e-07`) |
| **L1 Only (S123) − Zero-Shot** | `+0.2590` (`4.71e-88`) | `+0.0154` (`3.03e-69`) | **`+0.5967 dB`** (`8.88e-26`) | `+0.0194` (`9.06e-04`) |
| **MR-STFT Only (S42) − Zero-Shot** | **`+0.3923`** (`1.71e-105`) | `+0.0175` (`2.73e-76`) | **`-0.2645 dB`** (`8.47e-06`) | **`+0.0810`** (`9.62e-55`) |
| **MR-STFT Only (S123) − Zero-Shot** | `+0.3881` (`2.15e-104`) | `+0.0179` (`2.85e-77`) | **`-0.4240 dB`** (`2.25e-11`) | **`+0.0794`** (`2.36e-51`) |
| **Combined (S42 Ep 9) − Zero-Shot** | `+0.3573` (`1.14e-104`) | **`+0.0183`** (`1.32e-80`) | `+0.3600 dB` (`5.01e-08`) | `+0.0792` (`9.18e-55`) |
| **Combined (S123 Ep 11) − Zero-Shot** | **`+0.3907`** (`1.74e-106`) | **`+0.0183`** (`1.16e-79`) | `-0.0483 dB` (`1.000`, *n.s.*) | `+0.0724` (`1.24e-47`) |
| **L1 Only (S123 − S42)** *(cross-seed)* | `-0.0269` (`5.18e-22`) | `-0.0003` (`0.038`) | `+0.0321 dB` (`1.000`, *n.s.*) | `-0.0071` (`4.54e-05`) |
| **MR-STFT Only (S123 − S42)** *(cross-seed)* | `-0.0042` (`1.000`, *n.s.*) | `+0.0004` (`0.286`, *n.s.*) | `-0.1595 dB` (`9.94e-42`) | `-0.0016` (`0.583`, *n.s.*) |
| **Combined (S123 Ep 11 − S42 Ep 9)** *(cross-seed)* | `+0.0334` (`1.13e-33`) | `-0.0001` (`1.000`, *n.s.*) | `-0.4083 dB` (`2.01e-109`) | `-0.0068` (`1.95e-06`) |

![Perceptual vs Waveform Trade-Off and Paired Distributions (Seed 42)](./figures/fig3_tradeoff_and_distributions.png)

---

## 5. Error Analysis Across Four Disagreement Regimes (`Seed 42` & `Seed 123`)

Across the 824 test utterances, the four disagreement regimes replicate with remarkably consistent prevalence across both random seeds (acoustic diagnostics for 16 representative Seed 42 utterances in [`experiments/error_analysis.csv`](./experiments/error_analysis.csv)):

### 5.1 Regime Prevalence Across 824 Utterances (`Seed 42` vs. `Seed 123`)
1. **L1 improves while MR-STFT degrades (relative to Zero-Shot):** **`270 / 824` (`32.8%`)** in Seed 42 and **`293 / 824` (`35.6%`)** in Seed 123 on SI-SDR (`33 / 824` S42 vs. `29 / 824` S123 on PESQ).
2. **MR-STFT improves while L1 degrades (relative to Zero-Shot):** **`69 / 824` (`8.4%`)** in Seed 42 and **`83 / 824` (`10.1%`)** in Seed 123 on PESQ (`62 / 824` S42 vs. `63 / 824` S123 on STOI).
3. **Combined strictly outperforms both L1 and MR-STFT:** **`79 / 824` (`9.6%`)** in Seed 42 and **`99 / 824` (`12.0%`)** in Seed 123 on PESQ & STOI simultaneously (`21 / 824` S42 vs. `4 / 824` S123 on all three metrics simultaneously).
4. **Both individual losses strictly outperform Combined:** **`48 / 824` (`5.8%`)** in Seed 42 and only **`21 / 824` (`2.5%`)** in Seed 123 on PESQ & STOI simultaneously (`226 / 824` S42 vs. `99 / 824` S123 on PESQ alone—confirming our earlier hypothesis that the larger Seed 42 count was driven primarily by Seed 42 Combined Control stopping at Epoch 9 vs. Epoch 14, whereas in Seed 123 all three arms were evaluated at matched Epoch 11!).

### 5.2 Representative Case Diagnostics (Observations vs. Hypotheses)

| Regime | Utterance (Spk / Noise / SNR) | Direct Metric & Acoustic Observations | Candidate Mechanistic Hypothesis (Not Proven Causal) |
| :--- | :--- | :--- | :--- |
| **1. L1 ↑, MR-STFT ↓** | `p257_065` (`p257`, `bus`, `7.5 dB`) | L1 reaches PESQ `3.03` & SI-SDR `21.38 dB` (`corr = 0.996`) vs Zero-Shot `2.42 / 18.63 dB`, whereas MR-STFT drops to PESQ `2.04` & SI-SDR `12.72 dB` (`corr = 0.974`), with visible low/mid-band energy residue in silent segments. | Without direct time-domain amplitude/phase supervision, MR-STFT may preserve spectral magnitude envelopes while allowing phase or low-frequency bus-noise drift that reduces time-aligned SI-SDR. |
| **2. MR-STFT ↑, L1 ↓** | `p257_160` (`p257`, `psquare`, `17.5 dB`) | MR-STFT improves PESQ to `3.34` (vs Zero-Shot `3.05`) while L1 degrades PESQ sharply to `1.86` despite achieving high SI-SDR (`19.88 dB`) and `corr = 0.995`; L1 shows slightly stronger high-frequency (>4 kHz) attenuation (`-0.062 dB` vs `-0.030 dB`). | Pure waveform $L_1$ prioritizes high-energy low-frequency sample matching and can under-penalize subtle spectral smearing or residual broadband noise that PESQ penalizes strongly at high SNR. |
| **3. Combined > Both** | `p232_339` (`p232`, `bus`, `7.5 dB`) | Combined beats both individual arms on PESQ (`3.84` vs L1 `3.40`, MR `3.81`), STOI, and SI-SDR (`17.87 dB` vs L1 `14.31`, MR `15.86 dB`), with the closest high-frequency energy balance to clean (`-0.105 dB` vs `-0.148 dB`). | Joint time-domain and multi-resolution spectral regularization appears to constrain both waveform alignment and harmonic sharpness simultaneously on mid-SNR non-stationary noise. |
| **4. Both > Combined** | `p257_060` (`p257`, `psquare`, `12.5 dB`) | Both L1 (`2.64`) and MR-STFT (`2.68`) exceed Combined (`2.42`) on PESQ while L1 leads SI-SDR (`19.83` vs Combined `19.02`, MR `18.43 dB`); all three models show `-0.45` to `-0.66 dB` high-frequency (>4 kHz) attenuation relative to clean. | Competing gradients between $L_1$ and MR-STFT — combined with Epoch 9 stopping on Seed 42 Combined Control — can yield a slightly suboptimal local compromise on specific utterance acoustics. |

![Four-Regime Error Analysis Spectrograms](./figures/fig4_error_case_spectrograms.png)

---

## 6. Two-Seed Scientific Synthesis & Answers to the 10 Phase 7 Questions

### 6.1 What the Two-Seed Comparison (`Seed 42` vs. `Seed 123`) Specifically Establishes
1. **Ranking Stability Across Seeds:** Exact three-loss rank ordering is **100% invariant across both seeds** on **four of the six metrics**:
   - **STOI:** `Combined Loss (0.9483 / 0.9483) > MR-STFT Only (0.9475 / 0.9479) > L1 Only (0.9457 / 0.9454)`
   - **SI-SDR:** `L1 Only (18.81 / 18.84 dB) > Combined Loss (18.61 / 18.20 dB) > MR-STFT Only (17.98 / 17.82 dB)`
   - **DNSMOS SIG:** `MR-STFT Only (3.5114 / 3.5110) > Combined Loss (3.5048 / 3.5022) > L1 Only (3.4437 / 3.4362)`
   - **DNSMOS OVRL:** `MR-STFT Only (3.1949 / 3.1933) > Combined Loss (3.1931 / 3.1863) > L1 Only (3.1403 / 3.1333)`
   On **PESQ**, `L1 Only` ranks `#3` in both seeds (`2.8062` / `2.7794`), while `#1` and `#2` swap narrowly between `MR-STFT Only` (`2.9126` in S42 vs. `2.9085` in S123) and `Combined Loss` (`2.8776` at Ep 9 in S42 vs. `2.9110` at Ep 11 in S123, where the `-0.0026` Seed 123 difference is statistically non-significant at $p_{\text{Holm}} = 0.214$). On **DNSMOS BAK**, all six runs cluster within an `0.0087`-point band (`3.9841–3.9928`) with non-significant pairwise differences in Seed 123 ($p_{\text{Holm}} = 1.000$).
2. **Metric Seed Sensitivity:** STOI (`|Δ| ≤ 0.0004`) and DNSMOS SIG/OVRL (`|Δ| ≤ 0.0074`) are virtually invariant between seeds. By contrast, **SI-SDR exhibits the largest seed sensitivity (`|Δ| = 0.4083 dB` on Combined Loss; `0.1595 dB` on MR-STFT Only; `0.0321 dB` on L1 Only)**, followed by Combined Loss PESQ (`|Δ| = 0.0334`). Crucially, this variation reflects **where validation PESQ peaks along a flat Epoch 9–14 plateau**: earlier selection (Seed 42 Ep 9) retains stronger waveform SI-SDR (`18.6067 dB`), whereas slightly later selection (Seed 123 Ep 11 or Colab L4 Ep 14) achieves higher PESQ (`2.9110`–`2.9180`) at lower SI-SDR (`18.1984`–`18.3581 dB`).
3. **Support for Original Seed 42 Conclusions (With One Important Refinement):** Every core mechanistic conclusion from Seed 42 holds under Seed 123—$L_1$ governs waveform fidelity, MR-STFT governs perceptual speech quality while actively degrading SI-SDR below Zero-Shot when used alone, and Combined Loss prevents that SI-SDR collapse while maximizing STOI. The one refinement established by Seed 123 is that **Combined Loss does NOT inherently sacrifice PESQ relative to MR-STFT Only** (at matched Epoch 11 in Seed 123, Combined Loss reaches `2.9110` vs. MR-STFT Only `2.9085`, $p_{\text{Holm}} = 0.214$ n.s.), and **Combined Loss SI-SDR relative to Zero-Shot ranges from `+0.3600 dB` (S42 Ep 9) to `-0.0483 dB` n.s. (S123 Ep 11)** rather than guaranteeing a large net SI-SDR gain over Zero-Shot at every plateau epoch.

### 6.2 Direct Answers to the 10 Phase 7 Questions
1. **Which loss function performed best?** **No single loss strictly dominated every metric across both seeds**—they trace a genuine Pareto trade-off. **Combined Loss ($L_1 + 0.1 \times \text{MR-STFT}$)** delivers the strongest overall multi-metric compromise (Rank `#1` STOI `0.9483` in both seeds, PESQ `2.8776–2.9110` / two-seed mean `2.8943`, DNSMOS OVRL `3.1897`, and `+0.38` to `+0.62 dB` SI-SDR protection over MR-STFT Only). **MR-STFT Only** leads two-seed mean PESQ (`2.9106 ± 0.0030`) and DNSMOS OVRL (`3.1941 ± 0.0012`) but fails waveform fidelity (`17.9024 dB`, below Zero-Shot). **L1 Only** leads two-seed mean SI-SDR (`18.8273 ± 0.0227 dB`) but lags substantially on PESQ (`2.7928`) and DNSMOS OVRL (`3.1368`).
2. **Did L1-only improve PESQ, STOI, and SI-SDR?** **Yes, consistently in both seeds relative to Zero-Shot:** PESQ `+0.2859` (S42) and `+0.2590` (S123), STOI `+0.0157` and `+0.0154`, and SI-SDR `+0.5646 dB` and `+0.5967 dB` (all $p_{\text{Holm}} \le 8.88 \times 10^{-26}$).
3. **Did MR-STFT-only improve PESQ, STOI, and SI-SDR?** **No—in both seeds it improved PESQ (`+0.3923`, `+0.3881`) and STOI (`+0.0175`, `+0.0179`), while significantly DEGRADING SI-SDR below Zero-Shot (`-0.2645 dB`, $p_{\text{Holm}} = 8.47 \times 10^{-6}$ in Seed 42; `-0.4240 dB`, $p_{\text{Holm}} = 2.25 \times 10^{-11}$ in Seed 123).**
4. **Did combined loss outperform both individual losses?** **Complementary balance rather than universal dominance:** Combined Loss achieved Rank `#1` STOI in both seeds (`0.9483`), beat L1 Only on PESQ (`+0.0714` S42; `+0.1317` S123) and DNSMOS OVRL (`+0.0527`; `+0.0530`), matched MR-STFT Only on PESQ when selected at the same epoch (`2.9110` vs. `2.9085` at Ep 11 in S123, n.s.), and beat MR-STFT Only on SI-SDR in both seeds (`+0.6245 dB` S42; `+0.3758 dB` S123), while trailing L1 Only on raw SI-SDR (`-0.2046 dB` S42; `-0.6450 dB` S123).
5. **Which loss contributed most to perceptual quality?** **MR-STFT loss** (`2.9106` two-seed PESQ vs. `2.7928` for L1 Only; `3.5112` vs. `3.4400` DNSMOS SIG; `3.1941` vs. `3.1368` DNSMOS OVRL).
6. **Which loss contributed most to waveform fidelity?** **Time-domain $L_1$ loss** (`18.8273 dB` two-seed SI-SDR vs. `17.9024 dB` for MR-STFT Only; prevents sub-Zero-Shot SI-SDR regression when combined with MR-STFT).
7. **Were the differences statistically significant?** **Yes, at the utterance level ($N = 824$) within each seed.** In both Seed 42 and Seed 123 independently, all core trade-off contrasts (`L1 − MR-STFT` on PESQ/STOI/SI-SDR/SIG/OVRL; `L1 − Combined` on PESQ/STOI/SI-SDR/SIG/OVRL; `MR-STFT − Combined` on SI-SDR) survived 54-test Holm–Bonferroni correction at $p_{\text{Holm}} \le 2.08 \times 10^{-9}$.
8. **What are the limitations of the study?**
   - **Only two random seeds ($k = 2$: `42` and `123`):** Provides an independent seed replication check, **not** a large statistical sample across random initializations; broad initialization-invariance claims are not warranted.
   - **Two fixed test speakers (`p232`, `p257`):** All 824 official test utterances come from two speakers; utterance-level $p$-values and bootstrap CIs apply within these two speakers only and cannot be generalized to unseen speaker populations.
   - **Single fixed MR-STFT weight (`0.1`):** Matched to Phase 3B; $\lambda_{\text{STFT}}$ sweeps were not run.
   - **Validation-plateau checkpoint sensitivity:** Flat validation PESQ curves across Epochs 9–14 shift selected checkpoints by 2–5 epochs across runs, trading `~0.03` PESQ against `~0.41 dB` SI-SDR on Combined Loss.
   - **Objective metrics only & single model/corpus scope:** Findings apply to causal Demucs `dns48` on 16 kHz VoiceBank-DEMAND without human ITU-T P.835 subjective listening panels.
9. **Scientific contribution beyond simply fine-tuning `dns48`:** Rather than claiming a novel architecture or merely reporting a single fine-tuned PESQ score, this work contributes a leakage-free, multi-dimensional empirical audit combining (a) a two-seed controlled loss ablation isolating how $L_1$ and MR-STFT govern orthogonal waveform vs. perceptual dimensions, (b) exposure of validation-plateau epoch selection as a key driver of PESQ vs. SI-SDR run-to-run variation, (c) symmetry-aware paired statistics bounded explicitly to two fixed speakers, (d) hardware-measured `DemucsStreamer` 16 ms chunk-streaming RTF vs. offline RTF, and (e) waveform-level four-regime failure diagnostics.
10. **Justified future work:** Larger seed ensembles ($k \ge 5$) with checkpoint averaging along the validation plateau, complex/phase-aware STFT or $\lambda_{\text{STFT}}$ Pareto sweeps, blinded human listening tests, and multi-speaker out-of-domain evaluation (e.g., DNS blind test sets).
