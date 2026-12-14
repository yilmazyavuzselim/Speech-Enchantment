"""Phase 6B: Reproducible CPU & GPU Inference Latency, RTF, Memory, and Streaming Benchmark
for the existing Epoch 14 fine-tuned Causal Demucs (dns48) checkpoint.
Zero training or weight modification is performed.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from src.models.demucs_loader import build_demucs_dns48_architecture


def load_finetuned_dns48(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_demucs_dns48_architecture()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def benchmark_offline(model, waveforms, device: torch.device, warmup: int = 5):
    # Warm-up
    sample_x = torch.from_numpy(waveforms[0]).unsqueeze(0).unsqueeze(0).to(device)
    for _ in range(warmup):
        _ = model(sample_x)
        if device.type == "cuda":
            torch.cuda.synchronize()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 ** 2)

    latencies_ms = []
    durations_s = []
    rtfs = []
    for wav in waveforms:
        dur_s = len(wav) / 16000.0
        x = torch.from_numpy(wav).unsqueeze(0).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        latencies_ms.append(elapsed_s * 1000.0)
        durations_s.append(dur_s)
        rtfs.append(elapsed_s / dur_s)

    rss_after = proc.memory_info().rss / (1024 ** 2)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else None
    )
    return {
        "n_runs": len(waveforms),
        "total_audio_sec": round(float(np.sum(durations_s)), 3),
        "mean_audio_sec": round(float(np.mean(durations_s)), 3),
        "total_compute_sec": round(float(np.sum(latencies_ms) / 1000.0), 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "median_latency_ms": round(float(np.median(latencies_ms)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "overall_rtf": round(float((np.sum(latencies_ms) / 1000.0) / np.sum(durations_s)), 5),
        "mean_utterance_rtf": round(float(np.mean(rtfs)), 5),
        "p95_utterance_rtf": round(float(np.percentile(rtfs, 95)), 5),
        "peak_gpu_vram_mb": round(float(peak_vram_mb), 2) if peak_vram_mb is not None else None,
        "process_rss_mb": round(float(max(rss_before, rss_after)), 2),
    }


@torch.no_grad()
def benchmark_streamer(model, wav: np.ndarray, device: torch.device, num_frames: int = 1):
    """Chunk-by-chunk causal streaming via official denoiser.dsp.Streamer."""
    from denoiser.demucs import DemucsStreamer

    streamer = DemucsStreamer(model, dry=0.0, num_frames=num_frames)
    stride = streamer.stride
    frame_length = streamer.frame_length
    resample_lookahead = streamer.resample_lookahead
    total_length = streamer.total_length
    chunk_dur_s = stride / 16000.0
    frame_context_ms = (frame_length / 16000.0) * 1000.0
    resample_lookahead_ms = (resample_lookahead / 16000.0) * 1000.0
    total_input_buffer_window_ms = (total_length / 16000.0) * 1000.0
    extra_buffer_beyond_chunk_ms = ((total_length - stride) / 16000.0) * 1000.0

    # Pad to multiple of stride
    n_chunks = len(wav) // stride
    x = torch.from_numpy(wav[: n_chunks * stride]).unsqueeze(0).to(device)

    # Warm-up 5 chunks
    for i in range(min(5, n_chunks)):
        _ = streamer.feed(x[:, i * stride : (i + 1) * stride])
        if device.type == "cuda":
            torch.cuda.synchronize()

    streamer = DemucsStreamer(model, dry=0.0, num_frames=num_frames)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    chunk_times_ms = []
    for i in range(n_chunks):
        chunk = x[:, i * stride : (i + 1) * stride]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = streamer.feed(chunk)
        if device.type == "cuda":
            torch.cuda.synchronize()
        chunk_times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else None
    )
    mean_ms = float(np.mean(chunk_times_ms))
    p95_ms = float(np.percentile(chunk_times_ms, 95))
    return {
        "num_frames": num_frames,
        "chunk_samples": int(stride),
        "chunk_duration_ms": round(chunk_dur_s * 1000.0, 2),
        "frame_context_samples": int(frame_length),
        "frame_context_window_ms": round(frame_context_ms, 2),
        "resample_lookahead_samples": int(resample_lookahead),
        "resample_lookahead_ms": round(resample_lookahead_ms, 2),
        "total_input_buffer_samples": int(total_length),
        "total_input_buffer_window_ms": round(total_input_buffer_window_ms, 2),
        "extra_buffer_beyond_chunk_ms": round(extra_buffer_beyond_chunk_ms, 2),
        "n_chunks_timed": len(chunk_times_ms),
        "total_audio_sec": round(n_chunks * chunk_dur_s, 3),
        "mean_chunk_latency_ms": round(mean_ms, 3),
        "median_chunk_latency_ms": round(float(np.median(chunk_times_ms)), 3),
        "p95_chunk_latency_ms": round(p95_ms, 3),
        "streaming_rtf": round((mean_ms / 1000.0) / chunk_dur_s, 5),
        "peak_gpu_vram_mb": round(float(peak_vram_mb), 2) if peak_vram_mb is not None else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(REPO_ROOT / "manifests" / "test_manifest.csv")
    # Load 100 real test utterances spanning all SNRs/noises for offline benchmark
    sample_df = manifest.iloc[::8].head(100)
    waveforms = []
    for _, r in sample_df.iterrows():
        w, sr = sf.read(args.wav_dir / r["noisy_rel_path"], dtype="float32")
        assert sr == 16000
        waveforms.append(w)

    # Concatenate a 10-second real test stream for chunk-based streaming benchmark
    long_stream = np.concatenate(waveforms[:10])[: 16000 * 10].astype(np.float32)

    rows = []
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.insert(0, torch.device("cuda"))

    for dev in devices:
        hw_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor()
        print(f"Benchmarking on {dev.type.upper()} ({hw_name}) ...")
        model = load_finetuned_dns48(args.ckpt, dev)

        # 1. Offline full-utterance inference
        subset = waveforms if dev.type == "cuda" else waveforms[:40]
        off = benchmark_offline(model, subset, dev, warmup=10 if dev.type == "cuda" else 3)
        rows.append({
            "mode": "offline_full_utterance",
            "device": dev.type.upper(),
            "hardware": hw_name,
            "chunk_ms": "full_utterance",
            "algo_lookahead_ms": 0.0,
            "n_items": off["n_runs"],
            "audio_sec": off["total_audio_sec"],
            "mean_latency_ms": off["mean_latency_ms"],
            "median_latency_ms": off["median_latency_ms"],
            "p95_latency_ms": off["p95_latency_ms"],
            "rtf": off["overall_rtf"],
            "peak_gpu_vram_mb": off["peak_gpu_vram_mb"],
            "process_rss_mb": off["process_rss_mb"],
        })

        # 2. Chunk-based streaming via official denoiser.dsp.Streamer (num_frames=1)
        try:
            st = benchmark_streamer(model, long_stream, dev, num_frames=1)
            rows.append({
                "mode": "streaming_chunk_streamer_1frame",
                "device": dev.type.upper(),
                "hardware": hw_name,
                "chunk_ms": st["chunk_duration_ms"],
                "algo_lookahead_ms": st["algorithmic_lookahead_ms"],
                "n_items": st["n_chunks_timed"],
                "audio_sec": st["total_audio_sec"],
                "mean_latency_ms": st["mean_chunk_latency_ms"],
                "median_latency_ms": st["median_chunk_latency_ms"],
                "p95_latency_ms": st["p95_chunk_latency_ms"],
                "rtf": st["streaming_rtf"],
                "peak_gpu_vram_mb": st["peak_gpu_vram_mb"],
                "process_rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2),
            })
        except Exception as exc:
            print(f"WARNING: Streamer benchmark failed on {dev}: {exc}")

    exp_dir = args.out_dir / "experiments"
    data_dir = args.out_dir / "data"
    exp_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(exp_dir / "inference_benchmark.csv", index=False)

    env_info = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_threads": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "rtf_definition": "RTF = processing_time_sec / audio_duration_sec",
        "benchmark_results": rows,
    }
    with open(data_dir / "environment_info.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2)

    print("=== PHASE 6B INFERENCE BENCHMARK ===")
    print(json.dumps(env_info, indent=2))


if __name__ == "__main__":
    main()
