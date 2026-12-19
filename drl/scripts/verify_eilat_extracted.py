"""
Verifies the trained PIML-PPO acoustic classifier (`ppo_model.pt`) on the
lower-SNR field recordings in:
  D:\\RoyStudies\\Recordings\\Eilat_30_11_2026\\extracted

Handles both 16-bit (`96 kHz` buoy/Hydrocord) and 24-bit (`256 kHz` icListen) WAVs,
resamples to `4800 Hz`, extracts 0.5s DSP/TiB/PLL features, runs deterministic PPO
inference, prints per-recording acoustic & classification metrics, and saves
`drl/output/drl_eilat_extracted_verification.png`.
"""

import os
import sys
import wave
from math import gcd

import numpy as np
import scipy.signal as signal
import torch
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRL_DIR = os.path.dirname(SCRIPT_DIR)
if DRL_DIR not in sys.path:
    sys.path.insert(0, DRL_DIR)

from config import CLASS_NAMES, CLASS_SURFACE, CLASS_UNDERWATER, DSPConfig, OUTPUT_DIR, PPO_MODEL_PATH  # noqa: E402
from dsp.feature_extractor import OfflineFeatureExtractor  # noqa: E402
from rl import PIMLActorCritic  # noqa: E402

EXTRACTED_DIR = r"D:\RoyStudies\Recordings\Eilat_30_11_2026\extracted"


def _read_wav_float32(filepath: str):
    """Reads mono/multi-channel 16-bit or 24-bit PCM WAV into normalized float32 [-1, 1]."""
    with wave.open(filepath, "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        fs = w.getframerate()
        nf = w.getnframes()
        raw = w.readframes(nf)

    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} bytes in {filepath}")

    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return fs, arr


def _resample_to_target(audio: np.ndarray, fs_raw: int, target_fs: int = 4800) -> np.ndarray:
    if fs_raw == target_fs:
        return audio
    g = gcd(int(fs_raw), int(target_fs))
    up = int(target_fs) // g
    down = int(fs_raw) // g
    return signal.resample_poly(audio, up, down).astype(np.float32)


def main() -> None:
    ckpt = torch.load(PPO_MODEL_PATH, map_location="cpu", weights_only=False)
    model = PIMLActorCritic(
        state_dim=ckpt["state_dim"],
        action_dim=ckpt["action_dim"],
        reward_dim=ckpt["reward_dim"],
        hidden_dim=ckpt["hidden_dim"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    state_indices = list(ckpt["state_indices"])

    dsp_cfg = DSPConfig(use_bellhop_synthetic=False)
    extractor = OfflineFeatureExtractor(dsp_cfg)

    wav_files = sorted(
        f for f in os.listdir(EXTRACTED_DIR)
        if f.lower().endswith(".wav") and not f.startswith("._")
    )

    rows = []
    print(f"Verifying {len(wav_files)} recordings in {EXTRACTED_DIR}...\n", flush=True)
    for fname in wav_files:
        fpath = os.path.join(EXTRACTED_DIR, fname)
        fs_raw, audio_raw = _read_wav_float32(fpath)
        dur_s = len(audio_raw) / float(fs_raw)
        audio_4800 = _resample_to_target(audio_raw, fs_raw, int(dsp_cfg.target_fs))
        audio_4800 = audio_4800 - float(np.mean(audio_4800))

        steps, dom_lobe, minute_stats = extractor.extract_recording_features(
            audio_4800, f_low=300.0, f_high=1600.0
        )

        preds = []
        p_uw_list = []
        with torch.no_grad():
            for st in steps:
                obs = torch.tensor(st["s_t"][state_indices], dtype=torch.float32).unsqueeze(0)
                logits = model.get_logits(obs)
                probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
                preds.append(int(np.argmax(probs)))
                p_uw_list.append(float(probs[CLASS_UNDERWATER]))

        preds_arr = np.asarray(preds, dtype=np.int32)
        p_uw_arr = np.asarray(p_uw_list, dtype=np.float64)
        uw_pct = float(np.mean(preds_arr == CLASS_UNDERWATER) * 100.0)
        surf_pct = 100.0 - uw_pct
        maj_cls = CLASS_UNDERWATER if uw_pct >= 50.0 else CLASS_SURFACE
        mean_p_uw = float(np.mean(p_uw_arr))

        row = {
            "name": fname.replace("_all_merged", "").replace(".wav", ""),
            "fname": fname,
            "dur_s": dur_s,
            "n_steps": len(steps),
            "snr_peak": float(dom_lobe["snr_peak"]),
            "snr_band_db": float(dom_lobe.get("snr_band_db", dom_lobe["snr_peak"])),
            "f_dom": float(dom_lobe["peak_freq"]),
            "bw_mean": float(np.mean([s["bw_mean"] for s in steps])),
            "mean_tib": float(minute_stats["minute_mean_tib"]),
            "jain_tib": float(minute_stats["minute_fair_tib"]),
            "delta_tib": float(minute_stats["delta_tib"]),
            "plv_r": float(np.mean([s["plv_r"] for s in steps])),
            "low_mid_db": float(dom_lobe["low_mid_ratio_db"]),
            "uw_pct": uw_pct,
            "surf_pct": surf_pct,
            "mean_p_uw": mean_p_uw,
            "pred_label": CLASS_NAMES[maj_cls],
            "maj_cls": maj_cls,
        }
        rows.append(row)

    print("=" * 124)
    print(
        f"{'Clip':<24} | {'Dur(s)':>6} | {'SNR_pk':>6} | {'SNR_bd':>6} | {'f_dom':>6} | "
        f"{'BW(Hz)':>6} | {'TiB':>5} | {'Jain':>5} | {'dTiB':>6} | {'PLL_R':>5} | "
        f"{'P(UW)':>6} | {'UW%':>6} | {'Prediction':<10}"
    )
    print("-" * 124)
    for r in rows:
        print(
            f"{r['name']:<24} | {r['dur_s']:6.1f} | {r['snr_peak']:6.2f} | {r['snr_band_db']:6.2f} | "
            f"{r['f_dom']:6.1f} | {r['bw_mean']:6.1f} | {r['mean_tib']:5.2f} | {r['jain_tib']:5.3f} | "
            f"{r['delta_tib']:+6.3f} | {r['plv_r']:5.3f} | {r['mean_p_uw']:6.3f} | "
            f"{r['uw_pct']:5.1f}% | {r['pred_label']:<10}"
        )
    print("=" * 124)

    # 2-panel verification figure
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))

    # Left: Peak SNR vs. Mean Bandwidth colored by predicted class
    ax0 = axes[0]
    for r in rows:
        c = "#ea580c" if r["maj_cls"] == CLASS_UNDERWATER else "#2563eb"
        m = "o" if r["maj_cls"] == CLASS_UNDERWATER else "s"
        ax0.scatter(r["snr_peak"], r["bw_mean"], color=c, marker=m, s=110, edgecolors="#111827", zorder=3)
        ax0.annotate(
            r["name"],
            (r["snr_peak"], r["bw_mean"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.0,
        )
    ax0.axhline(65.0, color="#6b7280", ls="--", lw=1.1, label="BW Threshold (65 Hz)")
    ax0.axvline(6.0, color="#9ca3af", ls=":", lw=1.1, label="Tilt SNR Gate (6 dB)")
    ax0.scatter([], [], color="#ea580c", marker="o", s=90, label="Pred: Underwater")
    ax0.scatter([], [], color="#2563eb", marker="s", s=90, label="Pred: Surface")
    ax0.set_title("Acoustic Regime: Peak SNR vs. Mean Bandwidth", fontweight="bold")
    ax0.set_xlabel("Peak SNR (dB)")
    ax0.set_ylabel("Mean -3 dB Bandwidth (Hz)")
    ax0.grid(alpha=0.3)
    ax0.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Right: Per-clip Underwater vote % and mean P(Underwater)
    ax1 = axes[1]
    y_pos = np.arange(len(rows))
    colors = ["#ea580c" if r["maj_cls"] == CLASS_UNDERWATER else "#2563eb" for r in rows]
    ax1.barh(y_pos, [r["uw_pct"] for r in rows], color=colors, alpha=0.85, height=0.62)
    ax1.axvline(50.0, color="#111827", ls="--", lw=1.2, label="50% Decision Boundary")
    for idx, r in enumerate(rows):
        ax1.text(
            min(98.0, r["uw_pct"] + 1.5),
            idx,
            f"SNR={r['snr_peak']:.1f} dB | P(UW)={r['mean_p_uw']:.2f}",
            va="center",
            fontsize=8.0,
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["name"] for r in rows], fontsize=8.5)
    ax1.set_xlim(0.0, 138.0)
    ax1.set_xlabel("Steps Predicted as Underwater (%)")
    ax1.set_title("PPO Policy Predictions on Eilat Extracted Recordings", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Eilat 30-11-2026 Lower-SNR Extracted Recordings — PIML-PPO Verification",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_fig = os.path.join(OUTPUT_DIR, "drl_eilat_extracted_verification.png")
    plt.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"\n[Saved] Eilat Extracted Verification Figure -> {out_fig}", flush=True)


if __name__ == "__main__":
    main()
