# Phase 7 Checkpoints Manifest (Local Only — Not Committed to GitHub)

All large PyTorch checkpoint binaries (`.th`, ~226.5 MB each) and raw audio datasets are stored strictly outside GitHub and outside OneDrive under `C:\Projects\Speech-Enhancement\checkpoints\phase7\` (Seed 42) and `C:\Projects\Speech-Enhancement\experiments\phase7_seed123\` (Seed 123), excluded from Git via `.gitignore`.

## 1. Shared Pretrained Initialization Checkpoint (All Six Controlled Arms: Seed 42 & Seed 123)

Every controlled ablation arm across both random seeds (`seed = 42` and `seed = 123`) loaded and programmatically verified the **exact same official pretrained Facebook Research Demucs `dns48` checkpoint** before training (`deterministic_cudnn = True`):

| Artifact | Local Path | Size (Bytes) | SHA-256 |
| :--- | :--- | ---: | :--- |
| **Pretrained `dns48` Init** | `C:\Users\yilma\.cache\torch\hub\checkpoints\dns48-11decc9d8e3f0998.th` | `75,478,395` | `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6` |

## 2. Historical Phase 3B Reference Checkpoint (Read-Only, Unmodified)

Never used to initialize any ablation arm; evaluated read-only on the exact same 824 test utterances for cross-hardware reproducibility comparison:

| Artifact | Local Path | Epoch | Size (Bytes) | SHA-256 |
| :--- | :--- | :---: | ---: | :--- |
| **Historical Phase 3B (`best_val_pesq.th`, Colab NVIDIA L4)** | `C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase6b_cache\best_val_pesq.th` | 14 | `226,478,148` | `69398c24a8ec6941c82a9dd5fe1e92b97d0e4f1bf5ac090147d4642e9603977e` |

## 3. Phase 7 Seed 42 Controlled Ablation Checkpoints (`C:\Projects\Speech-Enhancement\checkpoints\phase7\`)

All checkpoints verified with `torch.load` (`48` parameter tensors, `0` non-finite weights, full optimizer/epoch/history state preserved). Primary test-set evaluation used `best_val_pesq.th` across all arms (identical to the Phase 3B validation-only selection rule).

### Experiment A (Seed 42) — L1 Only (`L_total = L1`)
- Directory: `C:\Projects\Speech-Enhancement\checkpoints\phase7\l1_only\`
- Pretrained Init SHA-256 Verified: `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 14, Val PESQ = `2.4227`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 14 | `226,479,333` | `bc66fb215476fced72613a571433b406a9b3d9bd8e47906edaa2ebc48f69d5f7` |
| `best_val_loss.th` | 11 | `226,478,245` | `9ef07fa57d8dced83b6009edbcfa48bb5d053ccd69fb1c74107740ce576998c5` |
| `final_epoch15.th` | 15 | `226,479,717` | `af741046900d6178a885adc3a9ca08077f88651e7d34f5c7bb701812ffef2425` |
| `checkpoint.th` | 15 | `226,479,086` | `dc15eb6d03750e678bdbeeab654c9728e770ee0c5abbe9d37f09cf9e5b5c1f12` |

### Experiment B (Seed 42) — MR-STFT Only (`L_total = 0.1 * L_sc + 0.1 * L_mag`)
- Directory: `C:\Projects\Speech-Enhancement\checkpoints\phase7\mrstft_only\`
- Pretrained Init SHA-256 Verified: `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 14, Val PESQ = `2.5741`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 14 | `226,479,333` | `a17e1f7b14258f3a578c096713da5064c71d6c32f8c7df3a2a75fc316ad641a2` |
| `best_val_loss.th` | 11 | `226,478,245` | `4a35a118dbcf2e177099790e0736c12e688d1c0e1c64f1fc42519ac27dc136ea` |
| `final_epoch15.th` | 15 | `226,479,717` | `27536be852e52d5dd1b1be9cd9f69fae946e5b1a05e1b7a10a145eda19469be8` |
| `checkpoint.th` | 15 | `226,479,150` | `ed8a7dbf19d898628644842c3b4ee549db66da29aee3271e224b17c8c3bbd856` |

### Experiment C (Seed 42) — Combined Control (`L_total = L1 + 0.1 * L_sc + 0.1 * L_mag`)
- Directory: `C:\Projects\Speech-Enhancement\checkpoints\phase7\combined_control\`
- Pretrained Init SHA-256 Verified: `11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 9, Val PESQ = `2.5589`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 9 | `226,477,541` | `fe4140ee63fafe52d63d3aceb091b6577e463413d48fa1ad8f1d29abb8de92fe` |
| `best_val_loss.th` | 9 | `226,477,541` | `4eea39aa2d373c8c9be78fb682f461de976b32e41e41832b757934f9cb662351` |
| `final_epoch15.th` | 15 | `226,479,717` | `8487150f8011ff7fad0ab90a86002e07d79003ff4b752b0896026d654062ab6b` |
| `checkpoint.th` | 15 | `226,479,150` | `8328969f3039bb621720c764cea831bd9483d93d8c13203680e98cfded3951be` |

## 4. Phase 7 Seed 123 Controlled Ablation Checkpoints (`C:\Projects\Speech-Enhancement\experiments\phase7_seed123\`)

All 12 Seed 123 checkpoints (`resume_count = 0`, `seed = 123`, `15/15` runtime-logged `full_epoch_767_batches_sha256` identical across all 3 arms) were verified with `torch.load` (`48` parameter tensors, `0` non-finite weights, full optimizer and Python/NumPy/PyTorch/CUDA RNG states preserved). Primary test-set evaluation used `best_val_pesq.th` (all three Seed 123 arms peaked at **Epoch 11** on validation PESQ).

### Experiment 1 (Seed 123) — L1 Only (`L_total = L1`)
- Directory: `C:\Projects\Speech-Enhancement\experiments\phase7_seed123\l1_only\`
- Duration / Peak GPU Alloc: `77.59 min` / `4,060.24 MB`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 11, Val PESQ = `2.4225`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 11 | `226,492,915` | `6322cc6c5b9c6bbdbb4db0c8578ff54671b4c48c9c9c2ae3d843a9715854df97` |
| `best_val_loss.th` | 13 | `226,493,811` | `ea814dd566ad8bc526cd600feaa513761d4a31ad715fa779e6b27d427257b09f` |
| `final_epoch15.th` | 15 | `226,494,707` | `5fc9463d623d1081226153b4116eff69f708726d33dc5533ffb36e903ad4d796` |
| `checkpoint.th` | 15 | `226,494,134` | `05e85920f2418c3ac617fd00e966da6e1490a9203c8eee923a7b45ba3f145913` |

### Experiment 2 (Seed 123) — MR-STFT Only (`L_total = 0.1 * L_sc + 0.1 * L_mag`)
- Directory: `C:\Projects\Speech-Enhancement\experiments\phase7_seed123\mr_stft_only\`
- Duration / Peak GPU Alloc: `114.12 min` / `4,191.01 MB`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 11, Val PESQ = `2.5675`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 11 | `226,492,915` | `a07806080ae2e677244bec7c74d296fead52e277b12bdc83c0a4bafb8fe640b7` |
| `best_val_loss.th` | 12 | `226,493,363` | `03268f1f3479d99139e304eb38ac6c1edd89c5845837843fadc1e3c518c2951a` |
| `final_epoch15.th` | 15 | `226,494,707` | `64f034c3eab3df71a5a50bc049b379d744c255ce714ec0d84856d053ab8b798b` |
| `checkpoint.th` | 15 | `226,494,134` | `73744e0f11ed5fdc2755fa440fe2e36a20b5c93c14033bf837eeb978daf584cb` |

### Experiment 3 (Seed 123) — Combined Loss (`L_total = L1 + 0.1 * L_sc + 0.1 * L_mag`)
- Directory: `C:\Projects\Speech-Enhancement\experiments\phase7_seed123\combined_loss\`
- Duration / Peak GPU Alloc: `81.80 min` / `4,194.92 MB`
- Primary Selected Model: **`best_val_pesq.th` (Epoch 11, Val PESQ = `2.5640`)**

| File | Epoch | Size (Bytes) | SHA-256 |
| :--- | :---: | ---: | :--- |
| `best_val_pesq.th` *(evaluated)* | 11 | `226,492,915` | `4b1c8441c0351f789b6fefc685d2b097053bb4d40a49b3761c9d2f321cfc4d2e` |
| `best_val_loss.th` | 10 | `226,492,467` | `0724b6ba452e51f0fa0d708c2f99b814608cee3d444ae03cfad0aed4048680e2` |
| `final_epoch15.th` | 15 | `226,494,707` | `49321bdc1b649d2d428b2f32466366734e9d2f898d7fef49f1c0bc507a226099` |
| `checkpoint.th` | 15 | `226,494,134` | `5f8a28a46ee58480dd507f315df74568932ea1a37e7c547d6510d14691e451e4` |

## 5. Auxiliary Evaluation Binary (Local Only)

| Artifact | Local Path | Size (Bytes) | SHA-256 |
| :--- | :--- | ---: | :--- |
| **Microsoft DNSMOS P.835 ONNX (`sig_bak_ovr.onnx`)** | `C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase6b_cache\sig_bak_ovr.onnx` | `1,157,965` | `269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd` |
