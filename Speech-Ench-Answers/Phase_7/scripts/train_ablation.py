"""Phase 7: Controlled Loss Function Ablation Training Script for Demucs dns48.

Trains three strictly controlled experimental arms starting from the exact same
official pretrained Demucs dns48 initialization checkpoint (dns48-11decc9d8e3f0998.th):
  - l1_only          : L_total = L1
  - mrstft_only      : L_total = 0.1 * L_sc + 0.1 * L_mag
  - combined_control : L_total = L1 + 0.1 * L_sc + 0.1 * L_mag

Preserves every recoverable Phase 3B hyperparameter, dataset split, windowing,
optimizer, gradient clipping, and checkpoint selection protocol (best_val_pesq.th).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import SpeechEnhancementDataset, get_dataloader
from src.evaluation.evaluator import compute_utterance_metrics
from src.models.demucs_loader import (
    build_demucs_dns48_architecture,
    load_checkpoint,
    save_checkpoint_atomic,
    verify_demucs_dns48_attributes,
)
from src.training.stft_loss import MultiResolutionSTFTLoss
from src.utils.seed import set_global_seed

EXPECTED_PRETRAINED_SHA256 = "11decc9d8e3f0998a64caed6b57b68a40cb200a627996a636625f20bdb91f1d6"
DEFAULT_PRETRAINED_PATH = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dns48-11decc9d8e3f0998.th"

ARM_CONFIGS = {
    "l1_only": {
        "display_name": "Experiment A - L1 Only",
        "formula": "L_total = L1",
        "l1_weight": 1.0,
        "stft_sc_factor": 0.0,
        "stft_mag_factor": 0.0,
    },
    "mrstft_only": {
        "display_name": "Experiment B - MR-STFT Only",
        "formula": "L_total = 0.1 * L_sc + 0.1 * L_mag",
        "l1_weight": 0.0,
        "stft_sc_factor": 0.1,
        "stft_mag_factor": 0.1,
    },
    "combined_control": {
        "display_name": "Experiment C - Combined Control",
        "formula": "L_total = L1 + 0.1 * L_sc + 0.1 * L_mag",
        "l1_weight": 1.0,
        "stft_sc_factor": 0.1,
        "stft_mag_factor": 0.1,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _val_metrics_worker(args: Tuple[str, np.ndarray, np.ndarray, int]) -> Dict[str, Any]:
    utt_id, clean_np, est_np, sr = args
    pesq_val, stoi_val, pesq_err, stoi_err = compute_utterance_metrics(clean_np, est_np, sr=sr)
    return {
        "utterance_id": utt_id,
        "pesq": pesq_val,
        "stoi": stoi_val,
        "pesq_err": pesq_err,
        "stoi_err": stoi_err,
    }


def load_verified_pretrained_dns48(pretrained_path: Path, device: torch.device) -> Tuple[torch.nn.Module, str]:
    if not pretrained_path.exists():
        raise FileNotFoundError(f"Verified pretrained checkpoint not found: {pretrained_path}")
    actual_sha = sha256_file(pretrained_path)
    if actual_sha != EXPECTED_PRETRAINED_SHA256:
        raise ValueError(
            f"Pretrained checkpoint SHA-256 mismatch! Expected {EXPECTED_PRETRAINED_SHA256}, got {actual_sha}"
        )
    model = build_demucs_dns48_architecture()
    state_dict = torch.load(str(pretrained_path), map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=True)
    verify_demucs_dns48_attributes(model)
    model = model.to(device)
    return model, actual_sha


def validate_epoch(
    model: torch.nn.Module,
    val_dataset: SpeechEnhancementDataset,
    mr_stft_loss: MultiResolutionSTFTLoss,
    l1_weight: float,
    stft_sc_factor: float,
    stft_mag_factor: float,
    device: torch.device,
    max_workers: int,
    epoch: int,
) -> Dict[str, Any]:
    model.eval()
    val_start = time.time()
    num_items = len(val_dataset)

    raw_l1_acc = 0.0
    raw_sc_acc = 0.0
    raw_mag_acc = 0.0
    total_loss_acc = 0.0
    metric_tasks = []

    with torch.no_grad():
        for i in range(num_items):
            item = val_dataset[i]
            clean = item["clean"].unsqueeze(0).to(device)
            noisy = item["noisy"].unsqueeze(0).to(device)

            est = model(noisy)
            raw_l1 = F.l1_loss(est, clean)
            raw_sc, raw_mag = mr_stft_loss(est, clean)
            tot = l1_weight * raw_l1 + stft_sc_factor * raw_sc + stft_mag_factor * raw_mag

            raw_l1_acc += raw_l1.item()
            raw_sc_acc += raw_sc.item()
            raw_mag_acc += raw_mag.item()
            total_loss_acc += tot.item()

            clean_np = clean.squeeze(0).squeeze(0).cpu().numpy()
            est_np = est.squeeze(0).squeeze(0).cpu().numpy()
            metric_tasks.append((item["utterance_id"], clean_np, est_np, val_dataset.sample_rate))

    pesq_scores: List[float] = []
    stoi_scores: List[float] = []
    pesq_errors = 0
    stoi_errors = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_val_metrics_worker, t) for t in metric_tasks]
        for fut in as_completed(futures):
            res = fut.result()
            if res["pesq"] is not None:
                pesq_scores.append(res["pesq"])
            else:
                pesq_errors += 1
            if res["stoi"] is not None:
                stoi_scores.append(res["stoi"])
            else:
                stoi_errors += 1

    val_duration = time.time() - val_start
    pesq_arr = np.array(pesq_scores, dtype=np.float64)
    stoi_arr = np.array(stoi_scores, dtype=np.float64)

    metrics = {
        "val_loss": round(total_loss_acc / num_items, 6),
        "val_raw_l1_loss": round(raw_l1_acc / num_items, 6),
        "val_raw_sc_loss": round(raw_sc_acc / num_items, 6),
        "val_raw_mag_loss": round(raw_mag_acc / num_items, 6),
        "val_pesq_mean": round(float(np.mean(pesq_arr)), 4) if len(pesq_arr) else None,
        "val_pesq_median": round(float(np.median(pesq_arr)), 4) if len(pesq_arr) else None,
        "val_pesq_std": round(float(np.std(pesq_arr, ddof=1)), 4) if len(pesq_arr) > 1 else None,
        "val_stoi_mean": round(float(np.mean(stoi_arr)), 4) if len(stoi_arr) else None,
        "val_stoi_median": round(float(np.median(stoi_arr)), 4) if len(stoi_arr) else None,
        "val_stoi_std": round(float(np.std(stoi_arr, ddof=1)), 4) if len(stoi_arr) > 1 else None,
        "val_pesq_errors": pesq_errors,
        "val_stoi_errors": stoi_errors,
        "val_duration_sec": round(val_duration, 2),
    }

    print(
        f"  [Val Ep {epoch:02d}] active_loss={metrics['val_loss']:.5f} "
        f"(raw_L1={metrics['val_raw_l1_loss']:.5f}, SC={metrics['val_raw_sc_loss']:.4f}, Mag={metrics['val_raw_mag_loss']:.4f}) | "
        f"PESQ={metrics['val_pesq_mean']:.4f} (med {metrics['val_pesq_median']:.4f}) | "
        f"STOI={metrics['val_stoi_mean']:.4f} | errs=({pesq_errors},{stoi_errors}) [{val_duration:.1f}s]",
        flush=True,
    )
    return metrics


def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: torch.utils.data.DataLoader,
    mr_stft_loss: MultiResolutionSTFTLoss,
    l1_weight: float,
    stft_sc_factor: float,
    stft_mag_factor: float,
    grad_clip_max_norm: float,
    seed: int,
    epoch: int,
    device: torch.device,
) -> Dict[str, Any]:
    model.train()
    if hasattr(train_loader, "generator") and train_loader.generator is not None:
        train_loader.generator.manual_seed(seed + epoch)

    total_batches = len(train_loader)
    acc_total = 0.0
    acc_raw_l1 = 0.0
    acc_raw_sc = 0.0
    acc_raw_mag = 0.0
    grad_norms: List[float] = []
    first_batch_ids_hash = ""

    use_l1_grad = l1_weight > 0.0
    use_stft_grad = (stft_sc_factor > 0.0) or (stft_mag_factor > 0.0)

    t0 = time.time()
    last_log = t0

    for batch_idx, batch in enumerate(train_loader):
        if batch_idx == 0:
            ids_str = "|".join(f"{u}:{c}" for u, c in zip(batch["utterance_id"], batch["chunk_idx"]))
            first_batch_ids_hash = hashlib.sha256(ids_str.encode("utf-8")).hexdigest()[:16]

        clean = batch["clean"].to(device, non_blocking=True)
        noisy = batch["noisy"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        est = model(noisy)

        if use_l1_grad:
            raw_l1 = F.l1_loss(est, clean)
        else:
            with torch.no_grad():
                raw_l1 = F.l1_loss(est, clean)

        if use_stft_grad:
            raw_sc, raw_mag = mr_stft_loss(est, clean)
        else:
            with torch.no_grad():
                raw_sc, raw_mag = mr_stft_loss(est, clean)

        active_terms = []
        if use_l1_grad:
            active_terms.append(l1_weight * raw_l1)
        if stft_sc_factor > 0.0:
            active_terms.append(stft_sc_factor * raw_sc)
        if stft_mag_factor > 0.0:
            active_terms.append(stft_mag_factor * raw_mag)
        total_loss = sum(active_terms)

        if not torch.isfinite(total_loss):
            raise ValueError(
                f"Epoch {epoch} Batch {batch_idx}: non-finite loss "
                f"(tot={total_loss.item()}, raw_l1={raw_l1.item()}, sc={raw_sc.item()}, mag={raw_mag.item()})"
            )

        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
        if not torch.isfinite(grad_norm):
            raise ValueError(f"Epoch {epoch} Batch {batch_idx}: non-finite grad_norm={grad_norm.item()}")

        optimizer.step()

        acc_total += total_loss.item()
        acc_raw_l1 += raw_l1.item()
        acc_raw_sc += raw_sc.item()
        acc_raw_mag += raw_mag.item()
        grad_norms.append(float(grad_norm.item()))

        now = time.time()
        if (now - last_log >= 30.0) or (batch_idx + 1 == total_batches):
            elapsed = now - t0
            rate = (batch_idx + 1) / elapsed if elapsed > 0 else 0.0
            print(
                f"  Ep {epoch:02d} [{batch_idx+1:03d}/{total_batches:03d}] "
                f"active={total_loss.item():.5f} (L1={raw_l1.item():.5f}, SC={raw_sc.item():.4f}, Mag={raw_mag.item():.4f}) "
                f"gnorm={grad_norm.item():.2f} | {rate:.2f} b/s",
                flush=True,
            )
            last_log = now

    train_duration = time.time() - t0
    return {
        "train_loss": round(acc_total / total_batches, 6),
        "train_raw_l1_loss": round(acc_raw_l1 / total_batches, 6),
        "train_raw_sc_loss": round(acc_raw_sc / total_batches, 6),
        "train_raw_mag_loss": round(acc_raw_mag / total_batches, 6),
        "grad_norm_mean": round(float(np.mean(grad_norms)), 4),
        "grad_norm_max": round(float(np.max(grad_norms)), 4),
        "first_batch_ids_hash": first_batch_ids_hash,
        "train_duration_sec": round(train_duration, 2),
    }


def write_arm_csv(csv_path: Path, history: List[Dict[str, Any]]) -> None:
    if not history:
        return
    fieldnames = list(history[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Controlled Loss Function Ablation Training")
    parser.add_argument("--arm", required=True, choices=list(ARM_CONFIGS.keys()))
    parser.add_argument("--data-dir", required=True, type=str, help="Path to local extracted 16k dataset root")
    parser.add_argument("--checkpoints-root", default=str(REPO_ROOT / "checkpoints" / "phase7"), type=str)
    parser.add_argument("--pretrained-path", default=str(DEFAULT_PRETRAINED_PATH), type=str)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "config.yaml"), type=str)
    parser.add_argument("--num-workers", default=2, type=int)
    parser.add_argument("--val-workers", default=6, type=int)
    parser.add_argument("--preflight", action="store_true", help="Run 10-batch timing/VRAM preflight only")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/phase7/<arm>/checkpoint.th")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    arm_cfg = ARM_CONFIGS[args.arm]
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed, deterministic_cudnn=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    train_cfg = cfg["training"]
    loss_cfg = cfg["loss"]
    ds_cfg = cfg["dataset"]

    lr = float(train_cfg["lr"])
    betas = tuple(float(b) for b in train_cfg["betas"])
    weight_decay = float(train_cfg["weight_decay"])
    batch_size = int(train_cfg["batch_size"])
    num_epochs = int(train_cfg["epochs"])
    grad_clip_max_norm = float(train_cfg["grad_clip_max_norm"])

    l1_weight = float(arm_cfg["l1_weight"])
    stft_sc_factor = float(arm_cfg["stft_sc_factor"])
    stft_mag_factor = float(arm_cfg["stft_mag_factor"])

    ckpt_dir = Path(args.checkpoints_root) / args.arm
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80, flush=True)
    print(f"PHASE 7 ABLATION: {arm_cfg['display_name']} ({args.arm})", flush=True)
    print(f"Formula       : {arm_cfg['formula']}", flush=True)
    print(f"Device / GPU  : {device} ({gpu_name})", flush=True)
    print(f"Seed / Epochs : seed={seed}, epochs={num_epochs}, bs={batch_size}, lr={lr}, clip={grad_clip_max_norm}", flush=True)
    print(f"Checkpoints   : {ckpt_dir}", flush=True)
    print("=" * 80, flush=True)

    # Load verified pretrained dns48 weights (NEVER historical fine-tuned checkpoint)
    model, pretrained_sha = load_verified_pretrained_dns48(Path(args.pretrained_path), device=device)
    print(f"Verified pretrained dns48 SHA-256: {pretrained_sha}", flush=True)

    mr_stft_loss = MultiResolutionSTFTLoss(
        fft_sizes=loss_cfg["fft_sizes"],
        hop_sizes=loss_cfg["hop_sizes"],
        win_lengths=loss_cfg["win_lengths"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
    )

    train_manifest = REPO_ROOT / "manifests" / "train_manifest.json"
    val_manifest = REPO_ROOT / "manifests" / "val_manifest.json"
    local_data_dir = Path(args.data_dir)

    train_loader = get_dataloader(
        manifest_path=train_manifest,
        local_data_dir=local_data_dir,
        split="train",
        batch_size=batch_size,
        num_workers=args.num_workers,
        segment_seconds=float(ds_cfg["segment_seconds"]),
        stride_seconds=float(ds_cfg["stride_seconds"]),
        sample_rate=int(ds_cfg["sample_rate"]),
        pad=bool(ds_cfg["pad"]),
        auto_restore=False,
        seed=seed,
    )
    val_dataset = SpeechEnhancementDataset(
        manifest_path=val_manifest,
        local_data_dir=local_data_dir,
        split="val",
        sample_rate=int(ds_cfg["sample_rate"]),
        pad=False,
        auto_restore=False,
    )

    # Zero speaker leakage assertion
    train_spks = {item["speaker_id"] for item in train_loader.dataset.manifest}
    val_spks = {item["speaker_id"] for item in val_dataset.manifest}
    test_spks = set(ds_cfg["test_speakers"])
    assert not (train_spks & val_spks), f"Train/Val speaker overlap: {train_spks & val_spks}"
    assert not (train_spks & test_spks), f"Train/Test speaker overlap: {train_spks & test_spks}"
    assert not (val_spks & test_spks), f"Val/Test speaker overlap: {val_spks & test_spks}"
    print(
        f"Data verified: {len(train_loader.dataset.manifest)} train utts -> {len(train_loader.dataset)} chunks "
        f"({len(train_loader)} batches/ep) | {len(val_dataset)} val utts ({sorted(val_spks)})",
        flush=True,
    )

    if args.preflight:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model.train()
        it = iter(train_loader)
        times = []
        for i in range(10):
            tb = time.time()
            batch = next(it)
            clean = batch["clean"].to(device, non_blocking=True)
            noisy = batch["noisy"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            est = model(noisy)
            raw_l1 = F.l1_loss(est, clean)
            raw_sc, raw_mag = mr_stft_loss(est, clean)
            loss = l1_weight * raw_l1 + stft_sc_factor * raw_sc + stft_mag_factor * raw_mag
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
            optimizer.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.time() - tb
            times.append(dt)
            print(f"  Preflight batch {i+1:02d}/10: loss={loss.item():.5f}, gn={gn.item():.2f}, {dt*1000:.1f}ms", flush=True)

        avg_ms = float(np.mean(times[2:])) * 1000.0
        peak_alloc = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        peak_res = torch.cuda.max_memory_reserved() / (1024**2) if torch.cuda.is_available() else 0.0
        est_ep_min = (avg_ms / 1000.0 * len(train_loader) + 35.0) / 60.0
        print(
            f"PREFLIGHT OK: steady avg_batch={avg_ms:.1f}ms | peak_alloc={peak_alloc:.1f}MB | "
            f"peak_reserved={peak_res:.1f}MB | est_epoch={est_ep_min:.2f}m | est_15ep={est_ep_min*15:.1f}m",
            flush=True,
        )
        return

    # Save exact run configuration
    run_config = {
        "arm": args.arm,
        "display_name": arm_cfg["display_name"],
        "loss_formula": arm_cfg["formula"],
        "l1_weight": l1_weight,
        "stft_sc_factor": stft_sc_factor,
        "stft_mag_factor": stft_mag_factor,
        "fft_sizes": loss_cfg["fft_sizes"],
        "hop_sizes": loss_cfg["hop_sizes"],
        "win_lengths": loss_cfg["win_lengths"],
        "pretrained_checkpoint_path": str(Path(args.pretrained_path).resolve()),
        "pretrained_checkpoint_sha256": pretrained_sha,
        "seed": seed,
        "deterministic_cudnn": True,
        "epochs": num_epochs,
        "batch_size": batch_size,
        "batches_per_epoch": len(train_loader),
        "optimizer": "Adam",
        "lr": lr,
        "betas": list(betas),
        "weight_decay": weight_decay,
        "lr_scheduler": None,
        "grad_clip_max_norm": grad_clip_max_norm,
        "sample_rate": int(ds_cfg["sample_rate"]),
        "segment_seconds": float(ds_cfg["segment_seconds"]),
        "stride_seconds": float(ds_cfg["stride_seconds"]),
        "pad": bool(ds_cfg["pad"]),
        "train_utterances": len(train_loader.dataset.manifest),
        "train_chunks": len(train_loader.dataset),
        "val_utterances": len(val_dataset),
        "val_speakers": sorted(val_spks),
        "num_workers": args.num_workers,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "platform": platform.platform(),
    }
    with open(ckpt_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_val_loss_epoch = 0
    best_val_pesq = -1.0
    best_val_pesq_epoch = 0
    best_val_stoi = -1.0

    latest_ckpt = ckpt_dir / "checkpoint.th"
    if args.resume and latest_ckpt.exists():
        print(f"Resuming {args.arm} from {latest_ckpt}...", flush=True)
        payload = load_checkpoint(latest_ckpt, model=model, optimizer=optimizer, device=device)
        start_epoch = int(payload["epoch"]) + 1
        history = list(payload.get("history", []))
        extra = payload.get("extra", {})
        best_val_loss = float(extra.get("best_val_loss", float("inf")))
        best_val_loss_epoch = int(extra.get("best_val_loss_epoch", 0))
        best_val_pesq = float(extra.get("best_val_pesq", -1.0))
        best_val_pesq_epoch = int(extra.get("best_val_pesq_epoch", 0))
        best_val_stoi = float(extra.get("best_val_stoi", -1.0))
        print(f"Resumed at epoch {start_epoch} (best_val_pesq={best_val_pesq:.4f} @ ep {best_val_pesq_epoch})", flush=True)

    run_start_time = time.time()

    # Epoch 0: Zero-Shot Validation baseline
    if start_epoch == 1 and not history:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        val_0 = validate_epoch(
            model, val_dataset, mr_stft_loss,
            l1_weight, stft_sc_factor, stft_mag_factor,
            device, args.val_workers, epoch=0,
        )
        best_val_loss = val_0["val_loss"]
        best_val_loss_epoch = 0
        best_val_pesq = val_0["val_pesq_mean"]
        best_val_pesq_epoch = 0
        best_val_stoi = val_0["val_stoi_mean"]

        peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
        peak_res = round(torch.cuda.max_memory_reserved() / (1024**2), 2) if torch.cuda.is_available() else 0.0

        entry0 = {
            "arm": args.arm,
            "epoch": 0,
            "train_loss": None,
            "train_raw_l1_loss": None,
            "train_raw_sc_loss": None,
            "train_raw_mag_loss": None,
            "grad_norm_mean": None,
            "grad_norm_max": None,
            "first_batch_ids_hash": "",
            "val_loss": val_0["val_loss"],
            "val_raw_l1_loss": val_0["val_raw_l1_loss"],
            "val_raw_sc_loss": val_0["val_raw_sc_loss"],
            "val_raw_mag_loss": val_0["val_raw_mag_loss"],
            "val_pesq_mean": val_0["val_pesq_mean"],
            "val_pesq_median": val_0["val_pesq_median"],
            "val_pesq_std": val_0["val_pesq_std"],
            "val_stoi_mean": val_0["val_stoi_mean"],
            "val_stoi_median": val_0["val_stoi_median"],
            "val_stoi_std": val_0["val_stoi_std"],
            "lr": lr,
            "train_duration_sec": 0.0,
            "val_duration_sec": val_0["val_duration_sec"],
            "epoch_duration_sec": val_0["val_duration_sec"],
            "gpu_peak_allocated_mb": peak_alloc,
            "gpu_peak_reserved_mb": peak_res,
        }
        history.append(entry0)
        write_arm_csv(ckpt_dir / "training_history.csv", history)
        extra_info = {
            "arm": args.arm,
            "pretrained_sha256": pretrained_sha,
            "best_val_loss": best_val_loss,
            "best_val_loss_epoch": best_val_loss_epoch,
            "best_val_pesq": best_val_pesq,
            "best_val_pesq_epoch": best_val_pesq_epoch,
            "best_val_stoi": best_val_stoi,
        }
        save_checkpoint_atomic(ckpt_dir / "checkpoint.th", model, optimizer, 0, history, extra_info)
        save_checkpoint_atomic(ckpt_dir / "best_val_loss.th", model, optimizer, 0, history, extra_info)
        save_checkpoint_atomic(ckpt_dir / "best_val_pesq.th", model, optimizer, 0, history, extra_info)

    for epoch in range(start_epoch, num_epochs + 1):
        print(f"\n--- [{args.arm}] EPOCH {epoch:02d}/{num_epochs:02d} ---", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        tr = train_one_epoch(
            model, optimizer, train_loader, mr_stft_loss,
            l1_weight, stft_sc_factor, stft_mag_factor,
            grad_clip_max_norm, seed, epoch, device,
        )
        va = validate_epoch(
            model, val_dataset, mr_stft_loss,
            l1_weight, stft_sc_factor, stft_mag_factor,
            device, args.val_workers, epoch=epoch,
        )

        is_best_loss = va["val_loss"] < best_val_loss
        if is_best_loss:
            best_val_loss = va["val_loss"]
            best_val_loss_epoch = epoch

        is_best_pesq = (va["val_pesq_mean"] is not None) and (va["val_pesq_mean"] > best_val_pesq)
        if is_best_pesq:
            best_val_pesq = va["val_pesq_mean"]
            best_val_pesq_epoch = epoch
            best_val_stoi = va["val_stoi_mean"]

        peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
        peak_res = round(torch.cuda.max_memory_reserved() / (1024**2), 2) if torch.cuda.is_available() else 0.0

        entry = {
            "arm": args.arm,
            "epoch": epoch,
            "train_loss": tr["train_loss"],
            "train_raw_l1_loss": tr["train_raw_l1_loss"],
            "train_raw_sc_loss": tr["train_raw_sc_loss"],
            "train_raw_mag_loss": tr["train_raw_mag_loss"],
            "grad_norm_mean": tr["grad_norm_mean"],
            "grad_norm_max": tr["grad_norm_max"],
            "first_batch_ids_hash": tr["first_batch_ids_hash"],
            "val_loss": va["val_loss"],
            "val_raw_l1_loss": va["val_raw_l1_loss"],
            "val_raw_sc_loss": va["val_raw_sc_loss"],
            "val_raw_mag_loss": va["val_raw_mag_loss"],
            "val_pesq_mean": va["val_pesq_mean"],
            "val_pesq_median": va["val_pesq_median"],
            "val_pesq_std": va["val_pesq_std"],
            "val_stoi_mean": va["val_stoi_mean"],
            "val_stoi_median": va["val_stoi_median"],
            "val_stoi_std": va["val_stoi_std"],
            "lr": lr,
            "train_duration_sec": tr["train_duration_sec"],
            "val_duration_sec": va["val_duration_sec"],
            "epoch_duration_sec": round(tr["train_duration_sec"] + va["val_duration_sec"], 2),
            "gpu_peak_allocated_mb": peak_alloc,
            "gpu_peak_reserved_mb": peak_res,
        }
        history.append(entry)
        write_arm_csv(ckpt_dir / "training_history.csv", history)

        extra_info = {
            "arm": args.arm,
            "pretrained_sha256": pretrained_sha,
            "best_val_loss": best_val_loss,
            "best_val_loss_epoch": best_val_loss_epoch,
            "best_val_pesq": best_val_pesq,
            "best_val_pesq_epoch": best_val_pesq_epoch,
            "best_val_stoi": best_val_stoi,
        }
        save_checkpoint_atomic(ckpt_dir / "checkpoint.th", model, optimizer, epoch, history, extra_info)
        if is_best_loss:
            save_checkpoint_atomic(ckpt_dir / "best_val_loss.th", model, optimizer, epoch, history, extra_info)
            print(f"  -> New best_val_loss.th (ep {epoch}: {best_val_loss:.5f})", flush=True)
        if is_best_pesq:
            save_checkpoint_atomic(ckpt_dir / "best_val_pesq.th", model, optimizer, epoch, history, extra_info)
            print(f"  -> New best_val_pesq.th (ep {epoch}: PESQ={best_val_pesq:.4f}, STOI={best_val_stoi:.4f})", flush=True)

        if epoch == num_epochs:
            save_checkpoint_atomic(ckpt_dir / "final_epoch15.th", model, optimizer, epoch, history, extra_info)

    total_wall_sec = round(time.time() - run_start_time, 2)
    summary = {
        "status": "COMPLETED",
        "arm": args.arm,
        "display_name": arm_cfg["display_name"],
        "loss_formula": arm_cfg["formula"],
        "pretrained_sha256": pretrained_sha,
        "seed": seed,
        "epochs_completed": num_epochs,
        "best_val_loss": best_val_loss,
        "best_val_loss_epoch": best_val_loss_epoch,
        "best_val_pesq": best_val_pesq,
        "best_val_pesq_epoch": best_val_pesq_epoch,
        "best_val_stoi_at_best_pesq": best_val_stoi,
        "peak_gpu_allocated_mb": max(h["gpu_peak_allocated_mb"] for h in history),
        "peak_gpu_reserved_mb": max(h["gpu_peak_reserved_mb"] for h in history),
        "total_duration_sec": total_wall_sec,
        "total_duration_min": round(total_wall_sec / 60.0, 2),
        "gpu_name": gpu_name,
        "history": history,
    }
    with open(ckpt_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 80, flush=True)
    print(f"COMPLETED {args.arm} in {summary['total_duration_min']:.2f} min", flush=True)
    print(f"  Best Val PESQ : {best_val_pesq:.4f} (Epoch {best_val_pesq_epoch})", flush=True)
    print(f"  Best Val Loss : {best_val_loss:.5f} (Epoch {best_val_loss_epoch})", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
