"""Phase 7 Seed 123: Standalone, Resumable, Lock-Protected Loss Ablation Runner.

Designed to run independently as a normal local Windows process (no Antigravity
session dependency). Preserves the exact Phase 7 Seed 42 training protocol with
random_seed = 123 while adding:
  - Per-arm and global GPU PID lockfiles preventing duplicate/concurrent runs.
  - Live atomic status.json tracking (NOT_STARTED / RUNNING / COMPLETED / FAILED).
  - Full training-state checkpointing (model, optimizer, epoch, history, RNG states)
    for safe resumption via --resume.
  - Runtime full-epoch (767 batches) AND batch-0 SHA-256 ordering logging.
  - Strict programmatic guards protecting Seed 42 outputs and verifying pretrained
    dns48 initialization SHA-256 before any parameter updates.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[4]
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


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class ProcessLock:
    """Atomic PID-based lockfile preventing duplicate or overlapping GPU runs."""

    def __init__(self, lock_path: Path, label: str):
        self.lock_path = lock_path
        self.label = label
        self.acquired = False

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            try:
                existing = json.loads(self.lock_path.read_text(encoding="utf-8"))
                old_pid = int(existing.get("pid", -1))
            except Exception:
                old_pid = -1
            if is_pid_alive(old_pid):
                raise RuntimeError(
                    f"DUPLICATE RUN BLOCKED ({self.label}): Active PID {old_pid} holds lock {self.lock_path}"
                )
            print(f"Removing stale lock {self.lock_path} (previous PID {old_pid} no longer active).", flush=True)
            self.lock_path.unlink(missing_ok=True)

        payload = {
            "label": self.label,
            "pid": os.getpid(),
            "acquired_utc": utc_now(),
        }
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, json.dumps(payload, indent=2).encode("utf-8"))
        finally:
            os.close(fd)
        self.acquired = True

    def release(self) -> None:
        if self.acquired:
            self.lock_path.unlink(missing_ok=True)
            self.acquired = False


def write_status_atomic(status_path: Path, payload: Dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".json.tmp")
    payload["last_updated_utc"] = utc_now()
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(status_path))


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> bool:
    if not state:
        return False
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])
    return True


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


def load_verified_pretrained_dns48(pretrained_path: Path, expected_sha: str, device: torch.device) -> Tuple[torch.nn.Module, str]:
    if not pretrained_path.exists():
        raise FileNotFoundError(f"Pretrained dns48 checkpoint not found: {pretrained_path}")
    actual_sha = sha256_file(pretrained_path)
    if actual_sha != expected_sha or actual_sha != EXPECTED_PRETRAINED_SHA256:
        raise ValueError(
            f"Pretrained SHA-256 verification FAILED! Expected {EXPECTED_PRETRAINED_SHA256}, got {actual_sha}"
        )
    model = build_demucs_dns48_architecture()
    state_dict = torch.load(str(pretrained_path), map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=True)
    verify_demucs_dns48_attributes(model)
    return model.to(device), actual_sha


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

            metric_tasks.append((
                item["utterance_id"],
                clean.squeeze(0).squeeze(0).cpu().numpy(),
                est.squeeze(0).squeeze(0).cpu().numpy(),
                val_dataset.sample_rate,
            ))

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
    full_epoch_hasher = hashlib.sha256()

    use_l1_grad = l1_weight > 0.0
    use_stft_grad = (stft_sc_factor > 0.0) or (stft_mag_factor > 0.0)

    t0 = time.time()
    last_log = t0

    for batch_idx, batch in enumerate(train_loader):
        ids_str = "|".join(f"{u}:{c}" for u, c in zip(batch["utterance_id"], batch["chunk_idx"]))
        if batch_idx == 0:
            first_batch_ids_hash = hashlib.sha256(ids_str.encode("utf-8")).hexdigest()[:16]
        full_epoch_hasher.update(f"{batch_idx:03d}:{ids_str}\n".encode("utf-8"))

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
            raise ValueError(f"Epoch {epoch} Batch {batch_idx}: non-finite loss {total_loss.item()}")

        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
        if not torch.isfinite(grad_norm):
            raise ValueError(f"Epoch {epoch} Batch {batch_idx}: non-finite grad_norm {grad_norm.item()}")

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

    return {
        "train_loss": round(acc_total / total_batches, 6),
        "train_raw_l1_loss": round(acc_raw_l1 / total_batches, 6),
        "train_raw_sc_loss": round(acc_raw_sc / total_batches, 6),
        "train_raw_mag_loss": round(acc_raw_mag / total_batches, 6),
        "grad_norm_mean": round(float(np.mean(grad_norms)), 4),
        "grad_norm_max": round(float(np.max(grad_norms)), 4),
        "first_batch_ids_hash": first_batch_ids_hash,
        "full_epoch_767_batches_sha256": full_epoch_hasher.hexdigest(),
        "train_duration_sec": round(time.time() - t0, 2),
    }


def write_arm_csv(csv_path: Path, history: List[Dict[str, Any]]) -> None:
    if not history:
        return
    fieldnames = list(history[0].keys())
    tmp = csv_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    os.replace(str(tmp), str(csv_path))


def assert_safe_output_dir(output_dir: Path) -> None:
    resolved = str(output_dir.resolve()).lower()
    if "onedrive" in resolved:
        raise RuntimeError(f"SAFETY BLOCK: Refusing to write inside OneDrive: {output_dir}")
    if "checkpoints\\phase7" in resolved or "checkpoints/phase7" in resolved:
        raise RuntimeError(f"SAFETY BLOCK: Refusing to write into Seed 42 directory: {output_dir}")
    if "phase7_seed123" not in resolved:
        raise RuntimeError(f"SAFETY BLOCK: Seed 123 output must reside under phase7_seed123: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Seed 123 Standalone Resumable Ablation Runner")
    parser.add_argument("--config", required=True, type=Path, help="Path to Seed 123 arm JSON config")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint.th if present")
    parser.add_argument("--dry-run", action="store_true", help="Verify config, SHA-256, dataset, GPU & locks only (NO training)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional override for 16k WAV directory")
    parser.add_argument("--pretrained-path", type=Path, default=None, help="Optional override for pretrained dns48 .th")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    arm = cfg["arm"]
    seed = int(cfg["random_seed"])
    assert seed == 123, f"Expected random_seed=123, got {seed}"

    output_dir = Path(cfg["output_dir"])
    assert_safe_output_dir(output_dir)
    status_path = Path(cfg["status_file"])
    arm_lock = ProcessLock(Path(cfg["lock_file"]), label=f"arm:{arm}")
    gpu_lock = ProcessLock(Path(cfg["global_gpu_lock_file"]), label="global_gpu")

    data_dir = args.data_dir or Path(cfg["dataset"]["local_data_dir"])
    pretrained_path = args.pretrained_path or Path(cfg["model"]["pretrained_checkpoint_path"])
    expected_sha = cfg["model"]["pretrained_checkpoint_sha256"]

    # Acquire both arm lock and global GPU lock before touching model/GPU
    arm_lock.acquire()
    try:
        gpu_lock.acquire()
    except Exception:
        arm_lock.release()
        raise

    try:
        set_global_seed(seed, deterministic_cudnn=bool(cfg.get("deterministic_cudnn", True)))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

        print("=" * 80, flush=True)
        print(f"PHASE 7 SEED 123 RUNNER: {cfg['display_name']} ({'DRY-RUN' if args.dry_run else 'TRAIN'})", flush=True)
        print(f"Config        : {args.config.resolve()}", flush=True)
        print(f"Output Dir    : {output_dir.resolve()}", flush=True)
        print(f"Loss Formula  : {cfg['loss']['formula']}", flush=True)
        print(f"Seed / Epochs : seed={seed}, epochs={cfg['training']['epochs']}, bs={cfg['training']['batch_size']}, lr={cfg['training']['lr']}", flush=True)
        print(f"Device / GPU  : {device} ({gpu_name}) | PID={os.getpid()}", flush=True)
        print("=" * 80, flush=True)

        # Verify pretrained dns48 weights (NEVER fine-tuned checkpoints)
        model, actual_sha = load_verified_pretrained_dns48(pretrained_path, expected_sha, device=device)
        print(f"Verified pretrained dns48 SHA-256: {actual_sha}", flush=True)

        # Verify datasets & strict zero speaker overlap
        ds_cfg = cfg["dataset"]
        tr_cfg = cfg["training"]
        train_loader = get_dataloader(
            manifest_path=Path(ds_cfg["train_manifest"]),
            local_data_dir=data_dir,
            split="train",
            batch_size=int(tr_cfg["batch_size"]),
            num_workers=int(tr_cfg["num_workers"]),
            segment_seconds=float(ds_cfg["segment_seconds"]),
            stride_seconds=float(ds_cfg["stride_seconds"]),
            sample_rate=int(ds_cfg["sample_rate"]),
            pad=bool(ds_cfg["pad"]),
            auto_restore=False,
            seed=seed,
        )
        val_dataset = SpeechEnhancementDataset(
            manifest_path=Path(ds_cfg["val_manifest"]),
            local_data_dir=data_dir,
            split="val",
            sample_rate=int(ds_cfg["sample_rate"]),
            pad=False,
            auto_restore=False,
        )
        train_spks = {it["speaker_id"] for it in train_loader.dataset.manifest}
        val_spks = {it["speaker_id"] for it in val_dataset.manifest}
        test_spks = set(ds_cfg["test_speakers"])
        assert not (train_spks & val_spks) and not (train_spks & test_spks) and not (val_spks & test_spks)
        print(
            f"Data verified : {len(train_loader.dataset.manifest)} train utts -> {len(train_loader.dataset)} chunks "
            f"({len(train_loader)} batches/ep) | {len(val_dataset)} val utts ({sorted(val_spks)}) | 0 speaker overlap",
            flush=True,
        )

        if args.dry_run:
            # Verify first 2 manifest items exist on disk without training
            for split_name, ds_obj in [("train", train_loader.dataset), ("val", val_dataset)]:
                sample = ds_obj[0]
                assert torch.isfinite(sample["clean"]).all() and torch.isfinite(sample["noisy"]).all()
            print(f"DRY-RUN PASSED for {cfg['experiment_id']} (ZERO training executed).", flush=True)
            return

        # Save frozen run config & environment info inside arm output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "experiment_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        env_info = {
            "os": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu_name": gpu_name,
            "deterministic_cudnn": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "recorded_utc": utc_now(),
        }
        (output_dir / "environment_info.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

        loss_cfg = cfg["loss"]
        l1_weight = float(loss_cfg["l1_weight"])
        stft_sc_factor = float(loss_cfg["stft_sc_factor"])
        stft_mag_factor = float(loss_cfg["stft_mag_factor"])
        mr_stft_loss = MultiResolutionSTFTLoss(
            fft_sizes=loss_cfg["mrstft_fft_sizes"],
            hop_sizes=loss_cfg["mrstft_hop_sizes"],
            win_lengths=loss_cfg["mrstft_win_lengths"],
        ).to(device)

        lr = float(tr_cfg["lr"])
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=tuple(float(b) for b in tr_cfg["betas"]),
            weight_decay=float(tr_cfg["weight_decay"]),
        )

        num_epochs = int(tr_cfg["epochs"])
        grad_clip_max_norm = float(tr_cfg["grad_clip_max_norm"])
        val_workers = int(tr_cfg["val_workers"])

        start_epoch = 1
        history: List[Dict[str, Any]] = []
        best_val_loss = float("inf")
        best_val_loss_epoch = 0
        best_val_pesq = -1.0
        best_val_pesq_epoch = 0
        best_val_stoi = -1.0
        resume_count = 0
        prior_wall_sec = 0.0

        latest_ckpt = output_dir / "checkpoint.th"
        if args.resume and latest_ckpt.exists():
            print(f"Resuming {arm} from {latest_ckpt}...", flush=True)
            payload = load_checkpoint(latest_ckpt, model=model, optimizer=optimizer, device=device)
            start_epoch = int(payload["epoch"]) + 1
            history = list(payload.get("history", []))
            extra = payload.get("extra", {})
            best_val_loss = float(extra.get("best_val_loss", float("inf")))
            best_val_loss_epoch = int(extra.get("best_val_loss_epoch", 0))
            best_val_pesq = float(extra.get("best_val_pesq", -1.0))
            best_val_pesq_epoch = int(extra.get("best_val_pesq_epoch", 0))
            best_val_stoi = float(extra.get("best_val_stoi", -1.0))
            resume_count = int(extra.get("resume_count", 0)) + 1
            prior_wall_sec = float(extra.get("cumulative_wall_sec", 0.0))
            rng_restored = restore_rng_state(extra.get("rng_state"))
            print(
                f"Resumed at epoch {start_epoch}/{num_epochs} (resume #{resume_count}, rng_restored={rng_restored}, "
                f"best_val_pesq={best_val_pesq:.4f} @ ep {best_val_pesq_epoch})",
                flush=True,
            )
            if start_epoch > num_epochs:
                print(f"{arm} already completed all {num_epochs} epochs. Exiting cleanly.", flush=True)
                return

        run_start = time.time()
        status_obj = {
            "experiment_id": cfg["experiment_id"],
            "arm": arm,
            "seed": seed,
            "state": "RUNNING",
            "pid": os.getpid(),
            "started_utc": utc_now(),
            "current_epoch": start_epoch - 1,
            "total_epochs": num_epochs,
            "best_val_pesq": best_val_pesq,
            "best_val_pesq_epoch": best_val_pesq_epoch,
            "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
            "best_val_loss_epoch": best_val_loss_epoch,
            "resume_count": resume_count,
            "pretrained_sha256": actual_sha,
        }
        write_status_atomic(status_path, status_obj)

        # Epoch 0: Zero-Shot Validation baseline
        if start_epoch == 1 and not history:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            val_0 = validate_epoch(
                model, val_dataset, mr_stft_loss,
                l1_weight, stft_sc_factor, stft_mag_factor,
                device, val_workers, epoch=0,
            )
            best_val_loss = val_0["val_loss"]
            best_val_loss_epoch = 0
            best_val_pesq = val_0["val_pesq_mean"]
            best_val_pesq_epoch = 0
            best_val_stoi = val_0["val_stoi_mean"]

            peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
            peak_res = round(torch.cuda.max_memory_reserved() / (1024**2), 2) if torch.cuda.is_available() else 0.0

            history.append({
                "arm": arm,
                "seed": seed,
                "epoch": 0,
                "train_loss": None,
                "train_raw_l1_loss": None,
                "train_raw_sc_loss": None,
                "train_raw_mag_loss": None,
                "grad_norm_mean": None,
                "grad_norm_max": None,
                "first_batch_ids_hash": "",
                "full_epoch_767_batches_sha256": "",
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
            })
            write_arm_csv(output_dir / "training_history.csv", history)
            extra = {
                "arm": arm,
                "seed": seed,
                "pretrained_sha256": actual_sha,
                "best_val_loss": best_val_loss,
                "best_val_loss_epoch": best_val_loss_epoch,
                "best_val_pesq": best_val_pesq,
                "best_val_pesq_epoch": best_val_pesq_epoch,
                "best_val_stoi": best_val_stoi,
                "resume_count": resume_count,
                "cumulative_wall_sec": round(prior_wall_sec + (time.time() - run_start), 2),
                "rng_state": capture_rng_state(),
            }
            save_checkpoint_atomic(output_dir / "checkpoint.th", model, optimizer, 0, history, extra)
            save_checkpoint_atomic(output_dir / "best_val_loss.th", model, optimizer, 0, history, extra)
            save_checkpoint_atomic(output_dir / "best_val_pesq.th", model, optimizer, 0, history, extra)

        for epoch in range(start_epoch, num_epochs + 1):
            print(f"\n--- [{arm} | seed={seed}] EPOCH {epoch:02d}/{num_epochs:02d} ---", flush=True)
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
                device, val_workers, epoch=epoch,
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

            history.append({
                "arm": arm,
                "seed": seed,
                "epoch": epoch,
                "train_loss": tr["train_loss"],
                "train_raw_l1_loss": tr["train_raw_l1_loss"],
                "train_raw_sc_loss": tr["train_raw_sc_loss"],
                "train_raw_mag_loss": tr["train_raw_mag_loss"],
                "grad_norm_mean": tr["grad_norm_mean"],
                "grad_norm_max": tr["grad_norm_max"],
                "first_batch_ids_hash": tr["first_batch_ids_hash"],
                "full_epoch_767_batches_sha256": tr["full_epoch_767_batches_sha256"],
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
            })
            write_arm_csv(output_dir / "training_history.csv", history)

            cum_wall = round(prior_wall_sec + (time.time() - run_start), 2)
            extra = {
                "arm": arm,
                "seed": seed,
                "pretrained_sha256": actual_sha,
                "best_val_loss": best_val_loss,
                "best_val_loss_epoch": best_val_loss_epoch,
                "best_val_pesq": best_val_pesq,
                "best_val_pesq_epoch": best_val_pesq_epoch,
                "best_val_stoi": best_val_stoi,
                "resume_count": resume_count,
                "cumulative_wall_sec": cum_wall,
                "rng_state": capture_rng_state(),
            }
            save_checkpoint_atomic(output_dir / "checkpoint.th", model, optimizer, epoch, history, extra)
            if is_best_loss:
                save_checkpoint_atomic(output_dir / "best_val_loss.th", model, optimizer, epoch, history, extra)
                print(f"  -> Saved best_val_loss.th (ep {epoch}: {best_val_loss:.5f})", flush=True)
            if is_best_pesq:
                save_checkpoint_atomic(output_dir / "best_val_pesq.th", model, optimizer, epoch, history, extra)
                print(f"  -> Saved best_val_pesq.th (ep {epoch}: PESQ={best_val_pesq:.4f}, STOI={best_val_stoi:.4f})", flush=True)
            if epoch == num_epochs:
                save_checkpoint_atomic(output_dir / "final_epoch15.th", model, optimizer, epoch, history, extra)

            status_obj.update({
                "current_epoch": epoch,
                "best_val_pesq": best_val_pesq,
                "best_val_pesq_epoch": best_val_pesq_epoch,
                "best_val_loss": best_val_loss,
                "best_val_loss_epoch": best_val_loss_epoch,
                "cumulative_wall_sec": cum_wall,
            })
            write_status_atomic(status_path, status_obj)

        total_wall = round(prior_wall_sec + (time.time() - run_start), 2)
        summary = {
            "status": "COMPLETED",
            "experiment_id": cfg["experiment_id"],
            "arm": arm,
            "seed": seed,
            "loss_formula": loss_cfg["formula"],
            "pretrained_sha256": actual_sha,
            "epochs_completed": num_epochs,
            "best_val_loss": best_val_loss,
            "best_val_loss_epoch": best_val_loss_epoch,
            "best_val_pesq": best_val_pesq,
            "best_val_pesq_epoch": best_val_pesq_epoch,
            "best_val_stoi_at_best_pesq": best_val_stoi,
            "peak_gpu_allocated_mb": max(h["gpu_peak_allocated_mb"] for h in history),
            "peak_gpu_reserved_mb": max(h["gpu_peak_reserved_mb"] for h in history),
            "total_duration_sec": total_wall,
            "total_duration_min": round(total_wall / 60.0, 2),
            "resume_count": resume_count,
            "gpu_name": gpu_name,
            "completed_utc": utc_now(),
        }
        (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        status_obj.update({"state": "COMPLETED", "completed_utc": summary["completed_utc"], "total_duration_min": summary["total_duration_min"]})
        write_status_atomic(status_path, status_obj)
        print(f"\nCOMPLETED {cfg['experiment_id']} in {summary['total_duration_min']:.2f} min.", flush=True)

    except Exception as exc:
        if not args.dry_run:
            write_status_atomic(status_path, {
                "experiment_id": cfg["experiment_id"],
                "arm": arm,
                "seed": seed,
                "state": "FAILED",
                "pid": os.getpid(),
                "error": repr(exc),
            })
        raise
    finally:
        gpu_lock.release()
        arm_lock.release()


if __name__ == "__main__":
    main()
