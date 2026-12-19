# Phase 7 Checkpoints Manifest (Local Only — Not Committed to GitHub)

All large PyTorch checkpoint binaries (`.th`, ~226.5 MB each) and raw audio datasets are stored strictly outside GitHub and outside OneDrive under `C:\Projects\Speech-Enhancement\checkpoints\phase7\` (excluded from Git via `.gitignore`).

## 1. Shared Pretrained Initialization Checkpoint (All Three Arms)

Every controlled ablation arm (`l1_only`, `mrstft_only`, `combined_control`) loaded and programmatically verified the **exact same official pretrained Facebook Research Demucs `dns48` checkpoint** before training (`seed = 42`, `deterministic_cudnn = True`):

| Artifact | Local Path | Size (Bytes) | SHA-256 |
| :--- | :--- | ---: | :--- |
| **Pretrained `dns48` Init** | `C:\Users\yilma\.cache\torch\hub\checkpoints\dns48-11decc9d8e3f0998.th` | `75,478,395` | `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6` |

## 2. Historical Phase 3B Reference Checkpoint (Read-Only, Unmodified)

Never used to initialize any ablation arm; evaluated read-only on the exact same 824 test utterances for cross-hardware reproducibility comparison:

| Artifact | Local Path | Epoch | Size (Bytes) | SHA-256 |
| :--- | :--- | :---: | ---: | :--- |
| **Historical Phase 3B (`best_val_pesq.th`, Colab NVIDIA L4)** | `C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase6b_cache\best_val_pesq.th` | 14 | `226,478,148` | `69398c24a8ec6941c82a9dd5fe1e92b97d0e4f1bf5ac090147d4642e9603977e` |

## 3. Phase 7 Controlled Ablation Checkpoints (`C:\Projects\Speech-Enhancement\checkpoints\phase7\`)

All checkpoints verified with `torch.load` (`48` parameter tensors, `0` non-finite weights, full optimizer/epoch/history state preserved). Primary test-set evaluation used `best_val_pesq.th` across all arms (identical to the Phase 3B validation-only selection rule).

### Experiment A — L1 Only (`L_total = L1`)
- Directory: `C:\Projects\Speech-Enhancement\checkpoints\phase7\l1_only\`
- Pretrained Init SHA-256 Verified: `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 14, Val PESQ = `2.4227`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 14 | `226,479,333` | `bc66fb215476fced72613a571433b406a9b3d9bd8e47906edaa2ebc48f69d5f7` |
| `best_val_loss.th` | 11 | `226,478,245` | `9ef07fa57d8dced83b6009edbcfa48bb5d053ccd69fb1c74107740ce576998c5` |
| `final_epoch15.th` | 15 | `226,479,717` | `af741046900d6178a885adc3a9ca08077f88651e7d34f5c7bb701812ffef2425` |
| `checkpoint.th` | 15 | `226,479,086` | `dc15eb6d03750e678bdbeeab654c9728e770ee0c5abbe9d37f09cf9e5b5c1f12` |

### Experiment B — MR-STFT Only (`L_total = 0.1 * L_sc + 0.1 * L_mag`)
- Directory: `C:\Projects\Speech-Enhancement\checkpoints\phase7\mrstft_only\`
- Pretrained Init SHA-256 Verified: `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 14, Val PESQ = `2.5741`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 14 | `226,479,333` | `a17e1f7b14258f3a578c096713da5064c71d6c32f8c7df3a2a75fc316ad641a2` |
| `best_val_loss.th` | 11 | `226,478,245` | `4a35a118dbcf2e177099790e0736c12e688d1c0e1c64f1fc42519ac27dc136ea` |
| `final_epoch15.th` | 15 | `226,479,717` | `27536be852e52d5dd1b1be9cd9f69fae946e5b1a05e1b7a10a145eda19469be8` |
| `checkpoint.th` | 15 | `226,479,150` | `ed8a7dbf19d898628644842c3b4ee549db66da29aee3271e224b17c8c3bbd856` |

### Experiment C — Combined Control (`L_total = L1 + 0.1 * L_sc + 0.1 * L_mag`)
- Directory: `C:\Projects\Speech-Enhancement\checkpoints\phase7\combined_control\`
- Pretrained Init SHA-256 Verified: `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 9, Val PESQ = `2.5589`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 9 | `226,477,541` | `fe4140ee63fafe52d63d3aceb091b6577e463413d48fa1ad8f1d29abb8de92fe` |
| `best_val_loss.th` | 9 | `226,477,541` | `4eea39aa2d373c8c9be78fb682f461de976b32e41e41832b757934f9cb662351` |
| `final_epoch15.th` | 15 | `226,479,717` | `8487150f8011ff7fad0ab90a86002e07d79003ff4b752b0896026d654062ab6b` |
| `checkpoint.th` | 15 | `226,479,150` | `8328969f3039bb621720c764cea831bd9483d93d8c13203680e98cfded3951be` |

## 4. Auxiliary Evaluation Binary (Local Only)

| Artifact | Local Path | Size (Bytes) | SHA-256 |
| :--- | :--- | ---: | :--- |
| **Microsoft DNSMOS P.835 ONNX (`sig_bak_ovr.onnx`)** | `C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase6b_cache\sig_bak_ovr.onnx` | `1,157,965` | `269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd` |
