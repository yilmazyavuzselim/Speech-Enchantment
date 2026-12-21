# Phase 7 Seed 123 Loss Ablation — Preparation & Readiness Report

**Prepared Date:** 2026-12-21  
**Status:** **READY TO RUN (PREPARATION ONLY — NO TRAINING EXECUTED)**  
**Active Project Directory (Outside OneDrive):** `C:\Projects\Speech-Enhancement\`  
**GitHub Repository / Branch:** `https://github.com/yilmazyavuzselim/Speech-Enchantment` (`main`)  
**Local Runtime Output Directory (Git-ignored):** `C:\Projects\Speech-Enhancement\experiments\phase7_seed123\`

---

## 1. Objective & Protocol Parity with Seed 42

This preparation establishes three strictly controlled loss-ablation experiments using **random seed `123`** to test whether the Phase 7 Seed `42` findings remain consistent under an independent random seed. Every non-seed parameter is frozen identically to the verified Phase 7 Seed `42` protocol:

| Protocol Parameter | Seed 42 (Verified Reference) | Seed 123 (Prepared) | Match |
| :--- | :--- | :--- | :---: |
| **Model Architecture** | Causal Demucs `dns48` (`hidden=48, depth=5, kernel=8, stride=4, resample=4, causal=True`) | Identical | **YES** |
| **Initialization Checkpoint** | Official pretrained `dns48-11decc9d8e3f0998.th` (`SHA-256: 11decc9d8e3f0998...`) | Identical (verified programmatically before training) | **YES** |
| **Random Seed / Epoch Rule** | `seed = 42`, `generator.manual_seed(42 + epoch)` | **`seed = 123`**, `generator.manual_seed(123 + epoch)` | **Intended Var** |
| **Epochs / Batch Size** | `15` epochs / `batch_size = 16` (`767` batches/ep) | `15` epochs / `batch_size = 16` (`767` batches/ep) | **YES** |
| **Optimizer / LR / Clip** | Adam (`lr = 5e-5`, `betas = (0.9, 0.999)`, `wd = 0.0`, constant LR, `grad_clip = 5.0`) | Identical | **YES** |
| **MR-STFT Resolutions** | `fft=[1024, 2048, 512]`, `hop=[120, 240, 50]`, `win=[600, 1200, 240]` | Identical | **YES** |
| **Splits & Preprocessing** | 16 kHz PCM_16; 10,802 train (12,272 chunks, 26 spk) / 770 val (`p226`, `p287`) / 824 test (`p232`, `p257`) | Identical (`0` speaker overlap) | **YES** |
| **Checkpoint Selection** | Validation-only `best_val_pesq.th` (wideband PESQ via `pesq==0.0.4`) | Identical | **YES** |
| **Test Metrics** | PESQ (WB), STOI, SI-SDR (dB), DNSMOS P.835 (`SIG`, `BAK`, `OVRL`), unbiased SD (`ddof = 1`) | Identical | **YES** |

### Prepared Three Experimental Arms

| Arm | Config File | Loss Formula | Local Output Directory | Dry-Run Status |
| :--- | :--- | :--- | :--- | :---: |
| **1. L1 Only** | [`configs/l1_only_seed123.json`](./configs/l1_only_seed123.json) | `L_total = L1` (`w_L1=1.0, w_sc=0.0, w_mag=0.0`) | `experiments/phase7_seed123/l1_only/` | **PASS** (0 training) |
| **2. MR-STFT Only** | [`configs/mr_stft_only_seed123.json`](./configs/mr_stft_only_seed123.json) | `L_total = 0.1 * L_sc + 0.1 * L_mag` (`w_L1=0.0, w_sc=0.1, w_mag=0.1`) | `experiments/phase7_seed123/mr_stft_only/` | **PASS** (0 training) |
| **3. Combined Loss** | [`configs/combined_loss_seed123.json`](./configs/combined_loss_seed123.json) | `L_total = L1 + 0.1 * L_sc + 0.1 * L_mag` (`w_L1=1.0, w_sc=0.1, w_mag=0.1`) | `experiments/phase7_seed123/combined_loss/` | **PASS** (0 training) |

---

## 2. Verified Pretrained Checkpoint Identity Record

Full machine-readable record: [`checkpoint_identity_record.json`](./checkpoint_identity_record.json)

- **Authorized Pretrained Checkpoint:** `C:\Users\yilma\.cache\torch\hub\checkpoints\dns48-11decc9d8e3f0998.th`
- **File Size:** `75,478,395` bytes
- **Verified Actual SHA-256:** `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`
- **Recorded Seed 42 SHA-256 (`Phase_7/data/experiment_config.json`):** `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`
- **Match Result:** **EXACT MATCH (VERIFIED)**
- **Runtime Enforcement:** [`scripts/run_seed123_arm.py`](./scripts/run_seed123_arm.py) recomputes and asserts this exact SHA-256 on startup before constructing the optimizer or running any epoch. Neither the Phase 3B fine-tuned Epoch 14 checkpoint nor any Seed 42 trained checkpoint can be loaded as an initialization weight.

---

## 3. Environment, Dataset, GPU & Storage Verification

- **Project Root Verification:** `C:\Projects\Speech-Enhancement\` (local NTFS, outside OneDrive; `git HEAD` prior to prep commit: `d49e03dc08d29bf075f520325f60bf2d8279cc76`, working tree clean).
- **Available Disk Space:** **`251.64 GB` free** on `C:` (estimated requirement for all 3 Seed 123 arms: `~2.75 GB` for 12 checkpoints × `~226.5 MB` + logs/CSVs; no large dataset duplicated).
- **GPU & VRAM:** **NVIDIA GeForce RTX 4060 Laptop GPU** (driver `621.40`, total VRAM `8,188 MiB`, currently free `6,345 MiB`; expected training peak `~4.1–4.2 GB` allocated / `~5.2 GB` reserved, matching Seed 42).
- **Python & Verified Libraries (Persistent Local Venv):**
  - Interpreter: `C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase6b_venv\Scripts\python.exe`
  - Versions: `Python 3.11.18`, `PyTorch 2.6.0+cu124`, `CUDA 12.4`, `cuDNN 90100`, `numpy 1.26.4`, `pandas 2.2.3`, `scipy 1.17.1`, `onnxruntime 1.32.0`, `soundfile 0.14.0`, `pesq 0.0.4` (`cp311-win_amd64`), `pystoi 0.4.1`, `denoiser 0.1.5`.
- **Dataset & Manifests (Zero Missing Files, Zero Speaker Overlap):**
  - Data directory: `C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase7_data\data_16k`
  - `manifests/train_manifest.json`: `10,802` pairs (`12,272` chunks), `26` speakers, `0` missing (`SHA-256: 880b3e0c146569f8...`)
  - `manifests/val_manifest.json`: `770` pairs, `2` speakers (`p226`, `p287`), `0` missing (`SHA-256: 1c4e0a99f90dd472...`)
  - `manifests/test_manifest.json`: `824` pairs, `2` speakers (`p232`, `p257`), `0` missing (`SHA-256: 969099e4955d0312...`)

---

## 4. Reproducibility, Determinism & Execution Independence

- **Consistent Seeding (`seed = 123`):** `set_global_seed(123, deterministic_cudnn=True)` seeds `PYTHONHASHSEED`, Python `random`, NumPy, PyTorch CPU & CUDA, sets `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`, uses `seed_worker` for `DataLoader` workers, and deterministically re-seeds `train_loader.generator.manual_seed(123 + epoch)` (`124..138`) at every epoch.
- **Runtime Full-Epoch Batch-Order Hashing:** Unlike Seed 42 (which logged only batch 0 at runtime and verified batches `1..766` via reconstruction), [`run_seed123_arm.py`](./scripts/run_seed123_arm.py) logs **both** `first_batch_ids_hash` AND `full_epoch_767_batches_sha256` directly during training for every epoch.
- **Documented Unavoidable Nondeterminism (Not Silently Altered):** To preserve exact protocol parity with Seed 42, `torch.use_deterministic_algorithms(True)` is **not** forced (which could error on CUDA 1D transposed convolutions / STFT backward kernels or alter kernel selection relative to Seed 42). Minor floating-point atomic-reduction nondeterminism on CUDA backward passes and cuDNN RNN/Conv1d kernels remains possible and is explicitly documented rather than silently changing the protocol.
- **Antigravity-Independent Execution & Safety Guards:**
  - [`scripts/launch_seed123.ps1`](./scripts/launch_seed123.ps1) spawns a **detached local Windows PowerShell process** (`Start-Process -WindowStyle Hidden`), so training continues safely if Antigravity closes (note: training stops if Windows sleeps, shuts down, or the local process is killed).
  - **Duplicate-Run Prevention:** Both an arm-specific PID lock (`experiments/phase7_seed123/<arm>/training.lock`) and a global GPU PID lock (`experiments/phase7_seed123/gpu.lock`) prevent duplicate or simultaneous GPU runs.
  - **Safe Resumption:** Atomic `checkpoint.th` saves model weights, Adam optimizer state, epoch index, history, and Python/NumPy/PyTorch CPU+CUDA RNG states after every epoch; pass `-Resume` (or `--resume`) to continue cleanly after an interruption.
  - **Live Status Tracking:** Each arm maintains an atomic `experiments/phase7_seed123/<arm>/status.json` (currently initialized to `NOT_STARTED`).

---

## 5. Concise Execution Guide (Run Only When Authorized)

Open any standard **Windows PowerShell** terminal (independent of Antigravity) in `C:\Projects\Speech-Enhancement\`:

### Option A — Launch Individual Arms Detached (Recommended for Staged Control)

```powershell
Set-Location "C:\Projects\Speech-Enhancement"

# 1. Start Experiment 1: L1 Only (Seed 123) — ~75–95 min
.\Speech-Ench-Answers\Phase_7\Seed123\scripts\launch_seed123.ps1 -Arm l1_only

# 2. After Experiment 1 reports state=COMPLETED, start Experiment 2: MR-STFT Only (Seed 123)
.\Speech-Ench-Answers\Phase_7\Seed123\scripts\launch_seed123.ps1 -Arm mr_stft_only

# 3. After Experiment 2 reports state=COMPLETED, start Experiment 3: Combined Loss (Seed 123)
.\Speech-Ench-Answers\Phase_7\Seed123\scripts\launch_seed123.ps1 -Arm combined_loss
```

### Option B — Launch All Three Arms Sequentially in One Detached Local Process (~4 hours total)

```powershell
Set-Location "C:\Projects\Speech-Enhancement"
.\Speech-Ench-Answers\Phase_7\Seed123\scripts\launch_seed123.ps1 -Arm all -Resume
```

### Resume After Any Interruption / Monitor Progress / Run Post-Training Evaluation

```powershell
# Resume an interrupted arm safely from its latest completed epoch:
.\Speech-Ench-Answers\Phase_7\Seed123\scripts\launch_seed123.ps1 -Arm l1_only -Resume

# Inspect live status files at any time:
Get-Content "C:\Projects\Speech-Enhancement\experiments\phase7_seed123\l1_only\status.json"
Get-Content "C:\Projects\Speech-Enhancement\experiments\phase7_seed123\logs\l1_only_seed123.log" -Tail 20

# After ALL 3 arms report COMPLETED, run unified 824-utterance test evaluation:
& "C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase6b_venv\Scripts\python.exe" `
  "C:\Projects\Speech-Enhancement\Speech-Ench-Answers\Phase_7\Seed123\scripts\evaluate_seed123.py"
```

---

## 6. Seed 42 Preservation Verification Checklist

Full SHA-256 record: [`seed42_preservation_checklist.json`](./seed42_preservation_checklist.json)

| Check | Status | Evidence |
| :--- | :---: | :--- |
| Seed 42 `l1_only/best_val_pesq.th` untouched | **PASS** | `SHA-256 = bc66fb215476fced...` (`226,479,333 B`) |
| Seed 42 `mrstft_only/best_val_pesq.th` untouched | **PASS** | `SHA-256 = a17e1f7b14258f3a...` (`226,479,333 B`) |
| Seed 42 `combined_control/best_val_pesq.th` untouched | **PASS** | `SHA-256 = fe4140ee63fafe52...` (`226,477,541 B`) |
| All 11 Seed 42 reports, CSVs, JSONs & audit docs untouched | **PASS** | `14/14` verified in `seed42_preservation_checklist.json`; `0` modified Seed 42 files in `git status` |
| Seed 123 output paths programmatically isolated | **PASS** | `assert_safe_output_dir()` blocks OneDrive and `checkpoints/phase7/` |
| Training NOT started during preparation | **PASS** | All three `status.json` files set to `NOT_STARTED`; only `--dry-run` executed |
