"""
Inference script for SpecTransformerSeparator.
Loads a trained checkpoint, runs separation on a mixed audio file,
and saves the results for listening comparison.

Usage:
    python infer.py                          # auto-picks a random sample
    python infer.py --idx 42                 # pick sample by index
    python infer.py --file path/to/mixed.wav # use a custom file
"""

import argparse
import random
import torch
import soundfile as sf
import numpy as np
from pathlib import Path

from model import SpecTransformerSeparator
from loss import si_sdr

# ── Config ────────────────────────────────────────────────────────────
CKPT_PATH   = Path("/home/jiashu/mix_voice_dataset/checkpoints/best.pt")
DATA_DIR    = Path("/home/jiashu/mix_voice_dataset/output")
OUT_DIR     = Path("/home/jiashu/mix_voice_dataset/infer_output")
SAMPLE_RATE = 22050
MAX_LEN     = SAMPLE_RATE * 10
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# Model hyperparams (must match training)
N_FFT      = 1024
HOP_LENGTH = 256
D_MODEL    = 256
NHEAD      = 8
NUM_LAYERS = 4
# ──────────────────────────────────────────────────────────────────────


def load_audio(path, max_len=None):
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if max_len is not None:
        if len(audio) > max_len:
            audio = audio[:max_len]
        else:
            audio = np.pad(audio, (0, max_len - len(audio)))
    return torch.tensor(audio)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idx",  type=int,  default=None, help="Sample index")
    parser.add_argument("--file", type=str,  default=None, help="Custom mixed wav file")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load model ──
    print(f"Loading checkpoint: {CKPT_PATH}")
    model = SpecTransformerSeparator(
        n_fft=N_FFT, hop_length=HOP_LENGTH,
        d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS
    ).to(DEVICE)

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  Loaded from epoch {ckpt['epoch']}  |  "
          f"val_loss={ckpt['val_loss']:.4f}  |  "
          f"val_SI-SDR={ckpt['val_si_sdr']:.2f}dB")

    # ── Pick sample ──
    if args.file:
        mixed_path   = Path(args.file)
        speech_gt_path = None
        noise_gt_path  = None
        stem = mixed_path.stem
    else:
        mixed_files = sorted((DATA_DIR / "mixed").glob("*.wav"))
        idx = args.idx if args.idx is not None else random.randint(0, len(mixed_files) - 1)
        mixed_path     = mixed_files[idx]
        stem           = mixed_path.stem
        speech_gt_path = DATA_DIR / "speech" / mixed_path.name
        noise_gt_path  = DATA_DIR / "noise"  / mixed_path.name
        print(f"\nSample index: {idx}")

    print(f"Input file: {mixed_path.name}")

    # ── Load audio ──
    mixed = load_audio(mixed_path, MAX_LEN).unsqueeze(0).to(DEVICE)  # (1, T)

    if speech_gt_path and speech_gt_path.exists():
        speech_gt = load_audio(speech_gt_path, MAX_LEN)
        noise_gt  = load_audio(noise_gt_path,  MAX_LEN)
        has_gt = True
    else:
        has_gt = False

    # ── Run separation ──
    with torch.no_grad():
        speech_est, noise_est = model(mixed)

    speech_est = speech_est.squeeze(0).cpu()
    noise_est  = noise_est.squeeze(0).cpu()
    mixed_cpu  = mixed.squeeze(0).cpu()

    # ── Compute SI-SDR if GT available ──
    if has_gt:
        sisdr_speech = si_sdr(speech_est.unsqueeze(0), speech_gt.unsqueeze(0)).item()
        sisdr_noise  = si_sdr(noise_est.unsqueeze(0),  noise_gt.unsqueeze(0)).item()
        print(f"\nSI-SDR (speech): {sisdr_speech:.2f} dB")
        print(f"SI-SDR (noise):  {sisdr_noise:.2f} dB")

    # ── Save output wav files ──
    def save(tensor, filename):
        audio = tensor.numpy()
        audio = np.clip(audio, -1.0, 1.0)
        sf.write(str(OUT_DIR / filename), audio, SAMPLE_RATE)

    save(mixed_cpu,  f"{stem}__input_mixed.wav")
    save(speech_est, f"{stem}__est_speech.wav")
    save(noise_est,  f"{stem}__est_noise.wav")

    if has_gt:
        save(speech_gt, f"{stem}__gt_speech.wav")
        save(noise_gt,  f"{stem}__gt_noise.wav")

    print(f"\nSaved to: {OUT_DIR}/")
    print(f"  {stem}__input_mixed.wav   ← 输入混合音频")
    print(f"  {stem}__est_speech.wav    ← 模型分离出的语音")
    print(f"  {stem}__est_noise.wav     ← 模型分离出的噪声")
    if has_gt:
        print(f"  {stem}__gt_speech.wav    ← 真实语音 (ground truth)")
        print(f"  {stem}__gt_noise.wav     ← 真实噪声 (ground truth)")


if __name__ == "__main__":
    main()
