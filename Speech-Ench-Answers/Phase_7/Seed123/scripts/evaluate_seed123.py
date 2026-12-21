"""Phase 7 Seed 123: Unified 824-Utterance Post-Training Evaluation Script.

Applies the exact same evaluation protocol as Phase 7 Seed 42 (wideband PESQ via
pesq==0.0.4, standard STOI via pystoi, zero-mean SI-SDR in dB, and official Microsoft
DNSMOS P.835 SIG/BAK/OVRL via sig_bak_ovr.onnx; unbiased sample SD ddof=1) to the
three trained Seed 123 checkpoints (best_val_pesq.th) under experiments/phase7_seed123/.

Do NOT execute until all three Seed 123 training arms report status == COMPLETED.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Reuse exact verified metric and inference functions from Phase 7 evaluate_ablation.py
sys.path.insert(0, str(REPO_ROOT / "Speech-Ench-Answers" / "Phase_7" / "scripts"))
from evaluate_ablation import (
    DNSMOSP835Scorer,
    SR,
    _metric_worker,
    enhance_waveform,
    load_demucs_checkpoint,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate completed Phase 7 Seed 123 checkpoints on locked 824 test utterances")
    parser.add_argument("--exp-root", type=Path, default=REPO_ROOT / "experiments" / "phase7_seed123")
    parser.add_argument("--data-dir", type=Path, default=Path(r"C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase7_data\data_16k"))
    parser.add_argument("--dnsmos-onnx", type=Path, default=Path(r"C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase6b_cache\sig_bak_ovr.onnx"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = pd.read_csv(REPO_ROOT / "manifests" / "test_manifest.csv")
    assert len(manifest) == 824

    clean_list, noisy_list = [], []
    for _, row in manifest.iterrows():
        c, sr_c = sf.read(args.data_dir / row["clean_rel_path"], dtype="float32")
        n, sr_n = sf.read(args.data_dir / row["noisy_rel_path"], dtype="float32")
        assert sr_c == SR and sr_n == SR and len(c) == len(n)
        clean_list.append(c)
        noisy_list.append(n)

    dnsmos = DNSMOSP835Scorer(args.dnsmos_onnx)
    arms = [
        ("l1_only_seed123", args.exp_root / "l1_only" / "best_val_pesq.th"),
        ("mr_stft_only_seed123", args.exp_root / "mr_stft_only" / "best_val_pesq.th"),
        ("combined_loss_seed123", args.exp_root / "combined_loss" / "best_val_pesq.th"),
    ]

    all_rows: List[Dict[str, Any]] = []
    ckpt_audit: Dict[str, Any] = {}

    for cond_name, ckpt_path in arms:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing Seed 123 checkpoint: {ckpt_path} (complete training first)")
        t0 = time.time()
        sha = sha256_file(ckpt_path)
        model, meta = load_demucs_checkpoint(ckpt_path, device)
        ckpt_audit[cond_name] = {
            "checkpoint_path": str(ckpt_path.resolve()),
            "size_bytes": ckpt_path.stat().st_size,
            "sha256": sha,
            "selected_epoch": meta.get("epoch"),
        }
        est_list = [enhance_waveform(model, n, device) for n in noisy_list]
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tasks = [(i, clean_list[i], est_list[i]) for i in range(len(manifest))]
        ref_results: Dict[int, Dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_metric_worker, tasks, chunksize=16):
                ref_results[res["idx"]] = res

        for i, row in manifest.iterrows():
            r = ref_results[i]
            dm = dnsmos.score(est_list[i])
            all_rows.append({
                "utterance_id": row["utterance_id"],
                "speaker_id": row["speaker_id"],
                "noise_type": row["noise_type"],
                "snr_db": float(row["snr_db"]),
                "duration_sec": round(float(row["duration_sec"]), 4),
                "condition": cond_name,
                "pesq_wb": r["pesq_wb"],
                "stoi": r["stoi"],
                "si_sdr_db": r["si_sdr_db"],
                "dnsmos_sig": round(dm["dnsmos_sig"], 4),
                "dnsmos_bak": round(dm["dnsmos_bak"], 4),
                "dnsmos_ovrl": round(dm["dnsmos_ovrl"], 4),
                "pesq_error": r["pesq_err"],
                "stoi_error": r["stoi_err"],
            })
        print(f"Evaluated {cond_name} (ep={meta.get('epoch')}) in {time.time() - t0:.1f}s", flush=True)

    rep_dir = args.exp_root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(rep_dir / "per_utterance_metrics_seed123.csv", index=False)

    metrics = ["pesq_wb", "stoi", "si_sdr_db", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
    sum_rows = []
    for cond_name, _ in arms:
        for scope_name, sub in [
            ("all_824", df_all[df_all["condition"] == cond_name]),
            ("speaker_p232", df_all[(df_all["condition"] == cond_name) & (df_all["speaker_id"] == "p232")]),
            ("speaker_p257", df_all[(df_all["condition"] == cond_name) & (df_all["speaker_id"] == "p257")]),
        ]:
            rec: Dict[str, Any] = {"condition": cond_name, "scope": scope_name, "n_utterances": int(len(sub))}
            for m in metrics:
                vals = sub[m].dropna().to_numpy(dtype=np.float64)
                rec[f"{m}_mean"] = round(float(np.mean(vals)), 4)
                rec[f"{m}_std"] = round(float(np.std(vals, ddof=1)), 4)
                rec[f"{m}_median"] = round(float(np.median(vals)), 4)
                rec[f"{m}_failed"] = int(len(sub) - len(vals))
            sum_rows.append(rec)

    pd.DataFrame(sum_rows).to_csv(rep_dir / "loss_comparison_summary_seed123.csv", index=False)
    (rep_dir / "evaluation_checkpoints_audit_seed123.json").write_text(json.dumps(ckpt_audit, indent=2), encoding="utf-8")
    print(f"Saved Seed 123 evaluation outputs to {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
