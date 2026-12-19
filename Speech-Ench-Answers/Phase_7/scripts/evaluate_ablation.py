"""Phase 7: Unified 824-Utterance Test Evaluation for Controlled Loss Function Ablation.

Evaluates all four trained checkpoints plus Zero-Shot and Noisy references on the exact
locked 824 official VoiceBank-DEMAND test utterances (speakers p232, p257) using
identical inference, length alignment, [-1, 1] clipping, and metric implementations:
  - Wideband PESQ (ITU-T P.862.2 via pesq==0.0.4)
  - STOI (standard, pystoi)
  - SI-SDR (dB, zero-mean scale-invariant SDR)
  - DNSMOS P.835 (SIG, BAK, OVRL via official Microsoft sig_bak_ovr.onnx)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
from pesq import PesqError, pesq
from pystoi import stoi
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.demucs_loader import build_demucs_dns48_architecture, verify_demucs_dns48_attributes

SR = 16000
INPUT_LENGTH_SEC = 9.01


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_si_sdr(reference: np.ndarray, estimation: np.ndarray, eps: float = 1e-8) -> float:
    ref = reference.astype(np.float64) - np.mean(reference, dtype=np.float64)
    est = estimation.astype(np.float64) - np.mean(estimation, dtype=np.float64)
    ref_energy = np.sum(ref ** 2) + eps
    alpha = np.dot(est, ref) / ref_energy
    s_target = alpha * ref
    e_noise = est - s_target
    ratio = (np.sum(s_target ** 2) + eps) / (np.sum(e_noise ** 2) + eps)
    return float(10.0 * np.log10(ratio))


class DNSMOSP835Scorer:
    """Official Microsoft DNSMOS P.835 (SIG, BAK, OVRL) non-intrusive ONNX scorer."""

    def __init__(self, onnx_path: Path):
        if not onnx_path.exists():
            raise FileNotFoundError(f"DNSMOS ONNX model not found: {onnx_path}")
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        self.p_sig = np.poly1d([-0.08397278, 1.22083953, 0.00524390])
        self.p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

    def score(self, audio: np.ndarray) -> Dict[str, float]:
        audio = np.asarray(audio, dtype=np.float32)
        len_samples = int(INPUT_LENGTH_SEC * SR)
        if len(audio) < len_samples:
            audio = np.tile(audio, int(np.ceil(len_samples / max(1, len(audio)))))[:len_samples]
        num_hops = int(np.floor(len(audio) / SR) - INPUT_LENGTH_SEC) + 1
        hop_len = SR
        sigs, baks, ovrs = [], [], []
        for idx in range(max(1, num_hops)):
            seg = audio[idx * hop_len : idx * hop_len + len_samples]
            if len(seg) < len_samples:
                continue
            inp = np.expand_dims(seg.astype(np.float32), axis=0)
            out = self.session.run(None, {self.input_name: inp})[0][0]
            sigs.append(float(self.p_sig(float(out[0]))))
            baks.append(float(self.p_bak(float(out[1]))))
            ovrs.append(float(self.p_ovr(float(out[2]))))
        return {
            "dnsmos_sig": float(np.mean(sigs)),
            "dnsmos_bak": float(np.mean(baks)),
            "dnsmos_ovrl": float(np.mean(ovrs)),
        }


def load_demucs_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    model = build_demucs_dns48_architecture()
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        meta = {
            "epoch": payload.get("epoch"),
            "extra": payload.get("extra", {}),
        }
    else:
        state_dict = payload
        meta = {"epoch": 0, "extra": {}}
    model.load_state_dict(state_dict, strict=True)
    verify_demucs_dns48_attributes(model)
    model.to(device).eval()
    return model, meta


@torch.no_grad()
def enhance_waveform(model: torch.nn.Module, noisy: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(noisy.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    y = model(x).squeeze(0).squeeze(0).cpu().numpy()
    if len(y) > len(noisy):
        y = y[: len(noisy)]
    elif len(y) < len(noisy):
        y = np.pad(y, (0, len(noisy) - len(y)))
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _metric_worker(args: Tuple[int, np.ndarray, np.ndarray]) -> Dict[str, Any]:
    idx, clean, est = args
    min_len = min(len(clean), len(est))
    c = clean[:min_len].astype(np.float32)
    e = np.clip(est[:min_len].astype(np.float32), -1.0, 1.0)

    pesq_val = None
    pesq_err = ""
    try:
        pesq_val = round(float(pesq(SR, c, e, "wb")), 4)
    except (PesqError, Exception) as err:
        pesq_err = str(err)

    stoi_val = None
    stoi_err = ""
    try:
        stoi_val = round(float(stoi(c, e, SR, extended=False)), 4)
    except Exception as err:
        stoi_err = str(err)

    si_sdr_val = round(compute_si_sdr(c, e), 4)
    return {
        "idx": idx,
        "pesq_wb": pesq_val,
        "stoi": stoi_val,
        "si_sdr_db": si_sdr_val,
        "pesq_err": pesq_err,
        "stoi_err": stoi_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 824-utterance unified evaluation")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--checkpoints-root", default=REPO_ROOT / "checkpoints" / "phase7", type=Path)
    parser.add_argument("--pretrained-path", default=Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dns48-11decc9d8e3f0998.th", type=Path)
    parser.add_argument("--historical-ckpt", required=True, type=Path)
    parser.add_argument("--dnsmos-onnx", required=True, type=Path)
    parser.add_argument("--out-dir", default=REPO_ROOT / "Speech-Ench-Answers" / "Phase_7", type=Path)
    parser.add_argument("--workers", default=6, type=int)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase 7 Evaluation on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    manifest = pd.read_csv(REPO_ROOT / "manifests" / "test_manifest.csv")
    assert len(manifest) == 824, f"Expected 824 test utterances, got {len(manifest)}"

    # Load all 824 clean/noisy pairs once into RAM (~65 MB total)
    clean_list: List[np.ndarray] = []
    noisy_list: List[np.ndarray] = []
    for _, row in manifest.iterrows():
        c, sr_c = sf.read(args.data_dir / row["clean_rel_path"], dtype="float32")
        n, sr_n = sf.read(args.data_dir / row["noisy_rel_path"], dtype="float32")
        assert sr_c == SR and sr_n == SR and len(c) == len(n), f"Audio mismatch for {row['utterance_id']}"
        clean_list.append(c)
        noisy_list.append(n)
    print("Loaded all 824 clean/noisy test pairs into memory.", flush=True)

    dnsmos = DNSMOSP835Scorer(args.dnsmos_onnx)

    conditions = [
        ("noisy", None),
        ("dns48_zeroshot", args.pretrained_path),
        ("l1_only", args.checkpoints_root / "l1_only" / "best_val_pesq.th"),
        ("mrstft_only", args.checkpoints_root / "mrstft_only" / "best_val_pesq.th"),
        ("combined_control", args.checkpoints_root / "combined_control" / "best_val_pesq.th"),
        ("historical_ep14", args.historical_ckpt),
    ]

    all_rows: List[Dict[str, Any]] = []
    ckpt_audit: Dict[str, Any] = {}

    for cond_name, ckpt_path in conditions:
        t0 = time.time()
        print(f"\n=== Evaluating condition: {cond_name} ===", flush=True)
        if ckpt_path is None:
            est_list = [np.clip(n, -1.0, 1.0).astype(np.float32) for n in noisy_list]
            ckpt_audit[cond_name] = {"checkpoint_path": None, "sha256": None, "selected_epoch": None}
        else:
            assert ckpt_path.exists(), f"Missing checkpoint for {cond_name}: {ckpt_path}"
            sha = sha256_file(ckpt_path)
            model, meta = load_demucs_checkpoint(ckpt_path, device)
            ckpt_audit[cond_name] = {
                "checkpoint_path": str(ckpt_path.resolve()),
                "size_bytes": ckpt_path.stat().st_size,
                "sha256": sha,
                "selected_epoch": meta.get("epoch"),
            }
            print(f"  Loaded {ckpt_path.name} (ep={meta.get('epoch')}, sha256={sha[:16]}...)", flush=True)
            est_list = [enhance_waveform(model, n, device) for n in noisy_list]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Parallel PESQ, STOI, SI-SDR
        tasks = [(i, clean_list[i], est_list[i]) for i in range(len(manifest))]
        ref_results: Dict[int, Dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_metric_worker, tasks, chunksize=16):
                ref_results[res["idx"]] = res

        # DNSMOS P.835 (ONNX CPU)
        pesq_fails = 0
        stoi_fails = 0
        for i, row in manifest.iterrows():
            r = ref_results[i]
            if r["pesq_wb"] is None:
                pesq_fails += 1
            if r["stoi"] is None:
                stoi_fails += 1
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

        dt = time.time() - t0
        sub_df = pd.DataFrame([x for x in all_rows if x["condition"] == cond_name])
        print(
            f"  Done {cond_name} in {dt:.1f}s | PESQ={sub_df['pesq_wb'].mean():.4f} | "
            f"STOI={sub_df['stoi'].mean():.4f} | SI-SDR={sub_df['si_sdr_db'].mean():.4f} | "
            f"DNSMOS OVRL={sub_df['dnsmos_ovrl'].mean():.4f} | fails=({pesq_fails},{stoi_fails})",
            flush=True,
        )

    exp_dir = args.out_dir / "experiments"
    data_dir = args.out_dir / "data"
    exp_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(exp_dir / "per_utterance_metrics.csv", index=False)

    # Summary table (overall + speaker-stratified) with unbiased sample SD (ddof=1)
    metric_cols = ["pesq_wb", "stoi", "si_sdr_db", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
    summary_rows = []
    for cond_name, _ in conditions:
        for scope_name, sub in [
            ("all_824", df_all[df_all["condition"] == cond_name]),
            ("speaker_p232", df_all[(df_all["condition"] == cond_name) & (df_all["speaker_id"] == "p232")]),
            ("speaker_p257", df_all[(df_all["condition"] == cond_name) & (df_all["speaker_id"] == "p257")]),
        ]:
            rec: Dict[str, Any] = {
                "condition": cond_name,
                "scope": scope_name,
                "n_utterances": int(len(sub)),
            }
            for m in metric_cols:
                vals = sub[m].dropna().to_numpy(dtype=np.float64)
                rec[f"{m}_n"] = int(len(vals))
                rec[f"{m}_failed"] = int(len(sub) - len(vals))
                rec[f"{m}_mean"] = round(float(np.mean(vals)), 4)
                rec[f"{m}_std"] = round(float(np.std(vals, ddof=1)), 4)
                rec[f"{m}_median"] = round(float(np.median(vals)), 4)
                rec[f"{m}_min"] = round(float(np.min(vals)), 4)
                rec[f"{m}_max"] = round(float(np.max(vals)), 4)
            summary_rows.append(rec)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(exp_dir / "loss_comparison_summary.csv", index=False)

    with open(data_dir / "evaluation_checkpoints_audit.json", "w", encoding="utf-8") as f:
        json.dump(ckpt_audit, f, indent=2)

    print("\nSaved per_utterance_metrics.csv and loss_comparison_summary.csv successfully!", flush=True)


if __name__ == "__main__":
    main()
