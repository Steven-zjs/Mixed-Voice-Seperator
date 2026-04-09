"""
Evaluation script for SpecTransformerSeparator.
Runs the trained model on a test dataset and reports SI-SDR / SI-SNR metrics.

Usage:
    # Evaluate on our existing output/ dataset
    python evaluate.py

    # Evaluate on a custom test dataset directory
    python evaluate.py --data_dir /path/to/test_dataset

    # The test dataset directory must have the same structure:
    #   data_dir/
    #     mixed/   *.wav
    #     speech/  *.wav
    #     noise/   *.wav
"""

import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path

from dataset import MixedAudioDataset
from model import SpecTransformerSeparator
from loss import si_sdr, si_snr

# ── Config ────────────────────────────────────────────────────────────
CKPT_PATH   = Path("/home/jiashu/mix_voice_dataset/checkpoints/best.pt")
DATA_DIR    = Path("/home/jiashu/mix_voice_dataset/output")
SAMPLE_RATE = 22050
MAX_LEN     = SAMPLE_RATE * 10
BATCH_SIZE  = 8
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# Model hyperparams (must match training)
N_FFT      = 1024
HOP_LENGTH = 256
D_MODEL    = 256
NHEAD      = 8
NUM_LAYERS = 4
# ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(DATA_DIR),
                        help="Path to test dataset (must have mixed/speech/noise subfolders)")
    parser.add_argument("--ckpt", type=str, default=str(CKPT_PATH),
                        help="Path to model checkpoint")
    args = parser.parse_args()

    data_dir  = Path(args.data_dir)
    ckpt_path = Path(args.ckpt)

    # ── Load model ──
    print(f"Loading checkpoint: {ckpt_path}")
    model = SpecTransformerSeparator(
        n_fft=N_FFT, hop_length=HOP_LENGTH,
        d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS
    ).to(DEVICE)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  Trained at epoch {ckpt['epoch']}  |  "
          f"val_SI-SDR={ckpt['val_si_sdr']:.2f}dB\n")

    # ── Load test dataset ──
    dataset = MixedAudioDataset(data_dir, sample_rate=SAMPLE_RATE, max_len=MAX_LEN)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"Test samples: {len(dataset)}")
    print(f"Device: {DEVICE}\n")

    # ── Evaluate ──
    all_sisdr_speech = []
    all_sisdr_noise  = []
    all_sisnr_speech = []

    with torch.no_grad():
        for i, (mixed, speech_gt, noise_gt) in enumerate(loader):
            mixed, speech_gt, noise_gt = (
                mixed.to(DEVICE), speech_gt.to(DEVICE), noise_gt.to(DEVICE)
            )
            speech_est, noise_est = model(mixed)

            sisdr_sp = si_sdr(speech_est, speech_gt).cpu().numpy()
            sisdr_ns = si_sdr(noise_est,  noise_gt).cpu().numpy()
            sisnr_sp = si_snr(speech_est, speech_gt).cpu().numpy()

            all_sisdr_speech.extend(sisdr_sp.tolist())
            all_sisdr_noise.extend(sisdr_ns.tolist())
            all_sisnr_speech.extend(sisnr_sp.tolist())

            if (i + 1) % 10 == 0:
                print(f"  Processed {(i+1)*BATCH_SIZE}/{len(dataset)} samples...", flush=True)

    # ── Report ──
    all_sisdr_speech = np.array(all_sisdr_speech)
    all_sisdr_noise  = np.array(all_sisdr_noise)
    all_sisnr_speech = np.array(all_sisnr_speech)

    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Test samples:            {len(all_sisdr_speech)}")
    print(f"Dataset:                 {data_dir}")
    print(f"Checkpoint:              {ckpt_path}")
    print()
    print(f"SI-SDR  (speech) mean:   {all_sisdr_speech.mean():.2f} dB")
    print(f"SI-SDR  (speech) median: {np.median(all_sisdr_speech):.2f} dB")
    print(f"SI-SDR  (speech) std:    {all_sisdr_speech.std():.2f} dB")
    print()
    print(f"SI-SNR  (speech) mean:   {all_sisnr_speech.mean():.2f} dB")
    print()
    print(f"SI-SDR  (noise)  mean:   {all_sisdr_noise.mean():.2f} dB")
    print(f"SI-SDR  (noise)  median: {np.median(all_sisdr_noise):.2f} dB")
    print("="*50)


if __name__ == "__main__":
    main()
