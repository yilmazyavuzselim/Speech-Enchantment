"""Phase 6B: Non-training metric computation (SI-SDR, DNSMOS P.835, acoustic error diagnostics)
across all 824 official VoiceBank-DEMAND test utterances using the existing Epoch 14 checkpoint.
Zero training or weight modification is performed.
"""

import argparse
import json
import os
import platform
import sys
import tarfile
import urllib.request
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf
import torch
from pystoi import stoi

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from src.models.demucs_loader import build_demucs_dns48_architecture, load_pretrained_dns48

DNSMOS_ONNX_URL = (
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
)
INPUT_LENGTH_SEC = 9.01
SR = 16000


def compute_si_sdr(reference: np.ndarray, estimation: np.ndarray, eps: float = 1e-8) -> float:
    """Scale-Invariant Signal-to-Distortion Ratio (Le Roux et al., ICASSP 2019)."""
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
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading official Microsoft DNSMOS P.835 ONNX model to {onnx_path} ...")
            urllib.request.urlretrieve(DNSMOS_ONNX_URL, str(onnx_path))
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        # Official Microsoft DNSMOS P.835 calibration polynomials (dnsmos_local.py)
        self.p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        self.p_sig = np.poly1d([-0.08397278, 1.22083953, 0.00524390])
        self.p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

    def _audio_melspec(self, audio: np.ndarray, n_mels: int = 120) -> np.ndarray:
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=SR, n_fft=321, hop_length=160, win_length=320, n_mels=n_mels
        )
        log_mel = (librosa.power_to_db(mel_spec, ref=np.max) + 40.0) / 40.0
        return log_mel.T.astype(np.float32)

    def score(self, audio: np.ndarray) -> dict:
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
            sig_raw, bak_raw, ovr_raw = float(out[0]), float(out[1]), float(out[2])
            sigs.append(float(self.p_sig(sig_raw)))
            baks.append(float(self.p_bak(bak_raw)))
            ovrs.append(float(self.p_ovr(ovr_raw)))
        return {
            "dnsmos_sig": float(np.mean(sigs)),
            "dnsmos_bak": float(np.mean(baks)),
            "dnsmos_ovrl": float(np.mean(ovrs)),
        }


def extract_test_wavs(tar_path: Path, out_dir: Path) -> None:
    clean_dir = out_dir / "clean_testset_wav"
    noisy_dir = out_dir / "noisy_testset_wav"
    if clean_dir.exists() and len(list(clean_dir.glob("*.wav"))) == 824 and noisy_dir.exists() and len(list(noisy_dir.glob("*.wav"))) == 824:
        print(f"Test WAVs already extracted at {out_dir} (824 pairs verified).")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting official test WAV pairs from {tar_path} ...")
    with tarfile.open(tar_path, "r") as tf:
        members = [
            m for m in tf.getmembers()
            if ("clean_testset_wav/" in m.name or "noisy_testset_wav/" in m.name) and m.name.endswith(".wav")
        ]
        for m in members:
            # Normalize leading ./ or folder prefix
            parts = Path(m.name).parts
            sub = Path(parts[-2]) / parts[-1]
            target = out_dir / sub
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
    print(f"Extracted {len(list(clean_dir.glob('*.wav')))} clean and {len(list(noisy_dir.glob('*.wav')))} noisy test WAVs.")


def load_finetuned_dns48(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_demucs_dns48_architecture()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def enhance_demucs(model: torch.nn.Module, noisy: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(noisy.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    y = model(x).squeeze(0).squeeze(0).cpu().numpy()
    if len(y) > len(noisy):
        y = y[: len(noisy)]
    elif len(y) < len(noisy):
        y = np.pad(y, (0, len(noisy) - len(y)))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def enhance_spectral_gating(noisy: np.ndarray) -> np.ndarray:
    y = nr.reduce_noise(
        y=noisy.astype(np.float32),
        sr=SR,
        stationary=True,
        n_fft=512,
        win_length=512,
        hop_length=128,
        n_std_thresh_stationary=1.5,
        prop_decrease=1.0,
    )
    return np.clip(y[: len(noisy)], -1.0, 1.0).astype(np.float32)


def acoustic_diagnostics(clean: np.ndarray, noisy: np.ndarray, zs: np.ndarray, ft: np.ndarray) -> dict:
    eps = 1e-8
    rms_clean = float(np.sqrt(np.mean(clean ** 2) + eps))
    rms_zs = float(np.sqrt(np.mean(zs ** 2) + eps))
    rms_ft = float(np.sqrt(np.mean(ft ** 2) + eps))
    # First 250 ms onset energy ratio (FT vs clean)
    n_onset = min(int(0.25 * SR), len(clean))
    onset_ratio_db = float(20.0 * np.log10((np.sqrt(np.mean(ft[:n_onset] ** 2)) + eps) / (np.sqrt(np.mean(clean[:n_onset] ** 2)) + eps)))
    # Silent frames residual noise energy (frames where clean RMS < 5% of utterance RMS)
    frame_len = 320
    n_frames = len(clean) // frame_len
    sil_ft, sil_zs = [], []
    for i in range(n_frames):
        sl = slice(i * frame_len, (i + 1) * frame_len)
        if np.sqrt(np.mean(clean[sl] ** 2)) < 0.05 * rms_clean:
            sil_ft.append(np.mean(ft[sl] ** 2))
            sil_zs.append(np.mean(zs[sl] ** 2))
    res_noise_diff_db = float(10.0 * np.log10((np.mean(sil_ft) + eps) / (np.mean(sil_zs) + eps))) if sil_ft else 0.0
    return {
        "rms_ratio_ft_vs_clean_db": round(float(20.0 * np.log10(rms_ft / rms_clean)), 3),
        "rms_ratio_zs_vs_clean_db": round(float(20.0 * np.log10(rms_zs / rms_clean)), 3),
        "onset_250ms_ratio_ft_db": round(onset_ratio_db, 3),
        "silent_residual_ft_vs_zs_db": round(res_noise_diff_db, 3),
    }


def summarize_series(vals: np.ndarray) -> dict:
    return {
        "n": int(len(vals)),
        "mean": round(float(np.mean(vals)), 4),
        "std": round(float(np.std(vals, ddof=1)), 4),
        "median": round(float(np.median(vals)), 4),
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 6B metrics on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    wav_dir = args.cache_dir / "test_16k"
    extract_test_wavs(args.tar, wav_dir)

    manifest = pd.read_csv(REPO_ROOT / "manifests" / "test_manifest.csv")
    assert len(manifest) == 824, f"Expected 824 test rows, got {len(manifest)}"

    # Load existing Phase 4 PESQ/STOI for cross-verification & error-case matching
    p4_base = pd.read_csv(REPO_ROOT / "results" / "test_baseline_per_utterance.csv")
    p4_ft = pd.read_csv(REPO_ROOT / "results" / "test_finetuned_per_utterance.csv")
    p4_map = {}
    for _, r in p4_base.iterrows():
        p4_map[(r["utterance_id"], r["condition"])] = (float(r["pesq_wb"]), float(r["stoi"]))
    for _, r in p4_ft.iterrows():
        p4_map[(r["utterance_id"], "dns48_finetuned")] = (float(r["pesq_wb"]), float(r["stoi"]))

    dnsmos_scorer = None
    dnsmos_status = "AVAILABLE"
    try:
        dnsmos_scorer = DNSMOSP835Scorer(args.cache_dir / "sig_bak_ovr.onnx")
        print("DNSMOS P.835 ONNX scorer loaded successfully.")
    except Exception as exc:
        dnsmos_status = f"UNAVAILABLE: {exc}"
        print(f"WARNING: DNSMOS P.835 unavailable: {exc}")

    print("Loading Zero-Shot and Fine-Tuned Demucs dns48 models ...")
    model_zs = load_pretrained_dns48(device=device)
    model_zs.eval()
    model_ft = load_finetuned_dns48(args.ckpt, device=device)

    per_utt_rows = []
    diag_rows = []
    target_error_ids = {
        "p257_083", "p257_158", "p257_067", "p257_335", "p232_242",
        "p232_048", "p257_239", "p257_407", "p232_187", "p257_427",
        "p232_023", "p257_008", "p232_012", "p257_014"
    }

    for idx, row in manifest.iterrows():
        uid = row["utterance_id"]
        clean, sr_c = sf.read(wav_dir / row["clean_rel_path"], dtype="float32")
        noisy, sr_n = sf.read(wav_dir / row["noisy_rel_path"], dtype="float32")
        assert sr_c == SR and sr_n == SR and len(clean) == len(noisy)

        sg = enhance_spectral_gating(noisy)
        zs = enhance_demucs(model_zs, noisy, device)
        ft = enhance_demucs(model_ft, noisy, device)

        cond_wavs = {
            "noisy": noisy,
            "spectral_gating": sg,
            "dns48_zeroshot": zs,
            "dns48_finetuned": ft,
        }

        for cname, wav in cond_wavs.items():
            si_sdr_val = compute_si_sdr(clean, wav)
            p4_pesq, p4_stoi = p4_map[(uid, cname)]
            rec = {
                "utterance_id": uid,
                "speaker_id": row["speaker_id"],
                "noise_type": row["noise_type"],
                "snr_db": float(row["snr_db"]),
                "duration_sec": float(row["duration_sec"]),
                "condition": cname,
                "pesq_wb": p4_pesq,
                "stoi": p4_stoi,
                "si_sdr_db": round(si_sdr_val, 4),
            }
            if dnsmos_scorer is not None:
                dm = dnsmos_scorer.score(wav)
                rec["dnsmos_sig"] = round(dm["dnsmos_sig"], 4)
                rec["dnsmos_bak"] = round(dm["dnsmos_bak"], 4)
                rec["dnsmos_ovrl"] = round(dm["dnsmos_ovrl"], 4)
            per_utt_rows.append(rec)

        if uid in target_error_ids:
            diag = acoustic_diagnostics(clean, noisy, zs, ft)
            zs_p, zs_s = p4_map[(uid, "dns48_zeroshot")]
            ft_p, ft_s = p4_map[(uid, "dns48_finetuned")]
            diag_rows.append({
                "utterance_id": uid,
                "speaker_id": row["speaker_id"],
                "noise_type": row["noise_type"],
                "snr_db": float(row["snr_db"]),
                "duration_sec": round(float(row["duration_sec"]), 2),
                "delta_pesq": round(ft_p - zs_p, 4),
                "delta_stoi": round(ft_s - zs_s, 4),
                "delta_si_sdr_db": round(compute_si_sdr(clean, ft) - compute_si_sdr(clean, zs), 4),
                **diag,
            })

        if (idx + 1) % 100 == 0 or (idx + 1) == len(manifest):
            print(f"Processed {idx + 1}/824 utterances ...")

    exp_dir = args.out_dir / "experiments"
    data_dir = args.out_dir / "data"
    exp_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(per_utt_rows)
    df.to_csv(exp_dir / "per_utterance_metrics.csv", index=False)

    # Summarize SI-SDR and DNSMOS per condition + FT vs ZS paired improvements
    cond_order = ["noisy", "spectral_gating", "dns48_zeroshot", "dns48_finetuned"]
    sisdr_summary, dnsmos_summary, full_summary = [], [], []

    piv_sisdr = df.pivot(index="utterance_id", columns="condition", values="si_sdr_db")
    d_sisdr = (piv_sisdr["dns48_finetuned"] - piv_sisdr["dns48_zeroshot"]).values

    for c in cond_order:
        sub = df[df["condition"] == c]
        s_pesq = summarize_series(sub["pesq_wb"].values)
        s_stoi = summarize_series(sub["stoi"].values)
        s_sisdr = summarize_series(sub["si_sdr_db"].values)
        sisdr_row = {"condition": c, **s_sisdr}
        sisdr_summary.append(sisdr_row)

        m_row = {
            "condition": c,
            "n_utterances": s_sisdr["n"],
            "pesq_mean": s_pesq["mean"], "pesq_std": s_pesq["std"], "pesq_median": s_pesq["median"],
            "stoi_mean": s_stoi["mean"], "stoi_std": s_stoi["std"], "stoi_median": s_stoi["median"],
            "si_sdr_mean_db": s_sisdr["mean"], "si_sdr_std_db": s_sisdr["std"], "si_sdr_median_db": s_sisdr["median"],
            "si_sdr_min_db": s_sisdr["min"], "si_sdr_max_db": s_sisdr["max"],
        }
        if dnsmos_scorer is not None:
            s_sig = summarize_series(sub["dnsmos_sig"].values)
            s_bak = summarize_series(sub["dnsmos_bak"].values)
            s_ovrl = summarize_series(sub["dnsmos_ovrl"].values)
            dnsmos_summary.append({
                "condition": c, "n": s_ovrl["n"],
                "sig_mean": s_sig["mean"], "sig_std": s_sig["std"], "sig_median": s_sig["median"], "sig_min": s_sig["min"], "sig_max": s_sig["max"],
                "bak_mean": s_bak["mean"], "bak_std": s_bak["std"], "bak_median": s_bak["median"], "bak_min": s_bak["min"], "bak_max": s_bak["max"],
                "ovrl_mean": s_ovrl["mean"], "ovrl_std": s_ovrl["std"], "ovrl_median": s_ovrl["median"], "ovrl_min": s_ovrl["min"], "ovrl_max": s_ovrl["max"],
            })
            m_row.update({
                "dnsmos_sig_mean": s_sig["mean"], "dnsmos_bak_mean": s_bak["mean"],
                "dnsmos_ovrl_mean": s_ovrl["mean"], "dnsmos_ovrl_std": s_ovrl["std"], "dnsmos_ovrl_median": s_ovrl["median"],
            })
        full_summary.append(m_row)

    pd.DataFrame(sisdr_summary).to_csv(exp_dir / "si_sdr_results.csv", index=False)
    pd.DataFrame(full_summary).to_csv(exp_dir / "metrics_summary.csv", index=False)
    if dnsmos_summary:
        pd.DataFrame(dnsmos_summary).to_csv(exp_dir / "dnsmos_results.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(exp_dir / "error_analysis_acoustic_diagnostics.csv", index=False)

    paired_info = {
        "si_sdr_ft_minus_zs": {
            **summarize_series(d_sisdr),
            "improved_count": int(np.sum(d_sisdr > 0)),
            "degraded_count": int(np.sum(d_sisdr < 0)),
            "improved_pct": round(100.0 * float(np.mean(d_sisdr > 0)), 2),
        }
    }
    if dnsmos_scorer is not None:
        for col in ["dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]:
            piv = df.pivot(index="utterance_id", columns="condition", values=col)
            diff = (piv["dns48_finetuned"] - piv["dns48_zeroshot"]).values
            paired_info[f"{col}_ft_minus_zs"] = {
                **summarize_series(diff),
                "improved_count": int(np.sum(diff > 0)),
                "degraded_count": int(np.sum(diff < 0)),
                "improved_pct": round(100.0 * float(np.mean(diff > 0)), 2),
            }

    summary_json = {
        "phase": "Phase 6B - Non-Training Experiments",
        "training_performed": False,
        "checkpoint_used": str(args.ckpt.name),
        "n_test_utterances": 824,
        "dnsmos_status": dnsmos_status,
        "condition_summaries": full_summary,
        "paired_ft_vs_zs_new_metrics": paired_info,
    }
    with open(data_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("=== PHASE 6B METRICS SUMMARY ===")
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
