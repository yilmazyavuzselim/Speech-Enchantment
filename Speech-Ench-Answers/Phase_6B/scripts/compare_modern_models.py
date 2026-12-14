"""Phase 6B: Inference-only controlled comparison of recent pretrained speech enhancement models
on the exact same 824 official VoiceBank-DEMAND test utterances (16 kHz mono):
  - Causal: DeepFilterNet3 (Schroter et al., 2023; native 48 kHz via resample 16k->48k->16k)
  - Non-Causal: MetricGAN+ (Fu et al., Interspeech 2021; speechbrain/metricgan-plus-voicebank, 16 kHz)
Computes STOI, SI-SDR (dB), and DNSMOS P.835 (SIG, BAK, OVRL). Zero training performed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from pystoi import stoi

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from calculate_metrics import DNSMOSP835Scorer, compute_si_sdr, summarize_series

REPO_ROOT = Path(__file__).resolve().parents[3]
SR = 16000


def eval_deepfilternet3(manifest, wav_dir: Path, dnsmos: DNSMOSP835Scorer):
    from df.enhance import enhance, init_df

    model, df_state, _ = init_df()
    df_sr = df_state.sr()
    resamp_up = torchaudio.transforms.Resample(SR, df_sr)
    resamp_dn = torchaudio.transforms.Resample(df_sr, SR)

    rows = []
    t0 = time.perf_counter()
    for idx, r in manifest.iterrows():
        uid = r["utterance_id"]
        clean, _ = sf.read(wav_dir / r["clean_rel_path"], dtype="float32")
        noisy, _ = sf.read(wav_dir / r["noisy_rel_path"], dtype="float32")

        noisy_48 = resamp_up(torch.from_numpy(noisy).unsqueeze(0))
        enh_48 = enhance(model, df_state, noisy_48)
        enh_16 = resamp_dn(enh_48).squeeze(0).cpu().numpy()
        if len(enh_16) > len(clean):
            enh_16 = enh_16[: len(clean)]
        elif len(enh_16) < len(clean):
            enh_16 = np.pad(enh_16, (0, len(clean) - len(enh_16)))
        enh_16 = np.clip(enh_16, -1.0, 1.0).astype(np.float32)

        st = float(stoi(clean, enh_16, SR, extended=False))
        sisdr = compute_si_sdr(clean, enh_16)
        dm = dnsmos.score(enh_16)
        rows.append({
            "utterance_id": uid,
            "model": "DeepFilterNet3_Causal",
            "stoi": round(st, 4),
            "si_sdr_db": round(sisdr, 4),
            "dnsmos_sig": round(dm["dnsmos_sig"], 4),
            "dnsmos_bak": round(dm["dnsmos_bak"], 4),
            "dnsmos_ovrl": round(dm["dnsmos_ovrl"], 4),
        })
        if (idx + 1) % 200 == 0 or (idx + 1) == len(manifest):
            print(f"[DeepFilterNet3] {idx + 1}/824 ({time.perf_counter() - t0:.1f}s)")
    return rows


def eval_metricgan_plus(manifest, wav_dir: Path, cache_dir: Path, dnsmos: DNSMOSP835Scorer, device: str):
    from speechbrain.inference.enhancement import SpectralMaskEnhancement
    from speechbrain.utils.fetching import LocalStrategy

    enhancer = SpectralMaskEnhancement.from_hparams(
        source="speechbrain/metricgan-plus-voicebank",
        savedir=str(cache_dir / "sb_metricgan_plus"),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )
    rows = []
    t0 = time.perf_counter()
    for idx, r in manifest.iterrows():
        uid = r["utterance_id"]
        clean, _ = sf.read(wav_dir / r["clean_rel_path"], dtype="float32")
        noisy, _ = sf.read(wav_dir / r["noisy_rel_path"], dtype="float32")

        noisy_t = torch.from_numpy(noisy).unsqueeze(0).to(device)
        lengths = torch.tensor([1.0], device=device)
        with torch.no_grad():
            enh = enhancer.enhance_batch(noisy_t, lengths=lengths).squeeze(0).cpu().numpy()
        if len(enh) > len(clean):
            enh = enh[: len(clean)]
        elif len(enh) < len(clean):
            enh = np.pad(enh, (0, len(clean) - len(enh)))
        enh = np.clip(enh, -1.0, 1.0).astype(np.float32)

        st = float(stoi(clean, enh, SR, extended=False))
        sisdr = compute_si_sdr(clean, enh)
        dm = dnsmos.score(enh)
        rows.append({
            "utterance_id": uid,
            "model": "MetricGANPlus_NonCausal",
            "stoi": round(st, 4),
            "si_sdr_db": round(sisdr, 4),
            "dnsmos_sig": round(dm["dnsmos_sig"], 4),
            "dnsmos_bak": round(dm["dnsmos_bak"], 4),
            "dnsmos_ovrl": round(dm["dnsmos_ovrl"], 4),
        })
        if (idx + 1) % 200 == 0 or (idx + 1) == len(manifest):
            print(f"[MetricGAN+] {idx + 1}/824 ({time.perf_counter() - t0:.1f}s)")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(REPO_ROOT / "manifests" / "test_manifest.csv")
    wav_dir = args.cache_dir / "test_16k"
    dnsmos = DNSMOSP835Scorer(args.cache_dir / "sig_bak_ovr.onnx")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_rows = []
    status = {}

    try:
        df_rows = eval_deepfilternet3(manifest, wav_dir, dnsmos)
        all_rows.extend(df_rows)
        status["DeepFilterNet3_Causal"] = "SUCCESS (824/824)"
    except Exception as exc:
        status["DeepFilterNet3_Causal"] = f"FAILED: {exc}"
        print(f"ERROR DeepFilterNet3: {exc}")

    try:
        mg_rows = eval_metricgan_plus(manifest, wav_dir, args.cache_dir, dnsmos, device)
        all_rows.extend(mg_rows)
        status["MetricGANPlus_NonCausal"] = "SUCCESS (824/824)"
    except Exception as exc:
        status["MetricGANPlus_NonCausal"] = f"FAILED: {exc}"
        print(f"ERROR MetricGAN+: {exc}")

    exp_dir = args.out_dir / "experiments"
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(exp_dir / "modern_models_per_utterance.csv", index=False)

    summaries = []
    for m in df_all["model"].unique():
        sub = df_all[df_all["model"] == m]
        s_st = summarize_series(sub["stoi"].values)
        s_si = summarize_series(sub["si_sdr_db"].values)
        s_sig = summarize_series(sub["dnsmos_sig"].values)
        s_bak = summarize_series(sub["dnsmos_bak"].values)
        s_ov = summarize_series(sub["dnsmos_ovrl"].values)
        summaries.append({
            "model": m,
            "causal": "Yes" if "Causal" in m and "NonCausal" not in m else "No",
            "n_utterances": s_st["n"],
            "stoi_mean": s_st["mean"], "stoi_std": s_st["std"], "stoi_median": s_st["median"],
            "si_sdr_mean_db": s_si["mean"], "si_sdr_std_db": s_si["std"], "si_sdr_median_db": s_si["median"],
            "dnsmos_sig_mean": s_sig["mean"], "dnsmos_bak_mean": s_bak["mean"],
            "dnsmos_ovrl_mean": s_ov["mean"], "dnsmos_ovrl_std": s_ov["std"], "dnsmos_ovrl_median": s_ov["median"],
            "protocol_note": "Pretrained 48kHz->16kHz resampled; DNS+VB" if "DeepFilter" in m else "Pretrained SpeechBrain 16kHz; non-causal 28-spk VB-DEMAND"
        })

    pd.DataFrame(summaries).to_csv(exp_dir / "modern_models_comparison.csv", index=False)
    print("=== MODERN MODELS COMPARISON SUMMARY ===")
    print(json.dumps({"status": status, "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
