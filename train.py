"""
Training script for SpecTransformerSeparator.
Usage:
    python train.py
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path
import sys

from dataset import MixedAudioDataset
from model import SpecTransformerSeparator
from loss import separation_loss, si_sdr

# ── Config ────────────────────────────────────────────────────────────
DATA_DIR    = Path("/home/jiashu/mix_voice_dataset/output")
CKPT_DIR    = Path("/home/jiashu/mix_voice_dataset/checkpoints")
SAMPLE_RATE = 22050
MAX_LEN     = SAMPLE_RATE * 10   # pad/trim to 10 seconds

BATCH_SIZE  = 4
NUM_EPOCHS  = 50
LR          = 1e-4
VAL_SPLIT   = 0.1
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# Model hyperparams
N_FFT       = 1024
HOP_LENGTH  = 256
D_MODEL     = 256
NHEAD       = 8
NUM_LAYERS  = 4
# ──────────────────────────────────────────────────────────────────────

CKPT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = CKPT_DIR / "train_log.txt"
log_f = open(LOG_FILE, "a")

def log(msg):
    print(msg)
    print(msg, file=log_f, flush=True)

log(f"Device: {DEVICE}")

# Dataset
dataset = MixedAudioDataset(DATA_DIR, sample_rate=SAMPLE_RATE, max_len=MAX_LEN)
val_size   = max(1, int(len(dataset) * VAL_SPLIT))
train_size = len(dataset) - val_size
train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

log(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

# Model
model = SpecTransformerSeparator(
    n_fft=N_FFT, hop_length=HOP_LENGTH,
    d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS
).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f"Model parameters: {total_params/1e6:.2f}M")

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

best_val_loss = float("inf")

for epoch in range(1, NUM_EPOCHS + 1):
    # ── Train ──
    model.train()
    train_loss = 0.0
    for mixed, speech_gt, noise_gt in train_loader:
        mixed, speech_gt, noise_gt = (
            mixed.to(DEVICE), speech_gt.to(DEVICE), noise_gt.to(DEVICE)
        )
        optimizer.zero_grad()
        speech_est, noise_est = model(mixed)
        loss, l_sp, l_ns = separation_loss(speech_est, noise_est, speech_gt, noise_gt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ── Validate ──
    model.eval()
    val_loss = 0.0
    val_sisdr_speech = 0.0
    with torch.no_grad():
        for mixed, speech_gt, noise_gt in val_loader:
            mixed, speech_gt, noise_gt = (
                mixed.to(DEVICE), speech_gt.to(DEVICE), noise_gt.to(DEVICE)
            )
            speech_est, noise_est = model(mixed)
            loss, _, _ = separation_loss(speech_est, noise_est, speech_gt, noise_gt)
            val_loss += loss.item()
            val_sisdr_speech += si_sdr(speech_est, speech_gt).mean().item()

    val_loss         /= len(val_loader)
    val_sisdr_speech /= len(val_loader)
    scheduler.step(val_loss)

    log(f"Epoch [{epoch:3d}/{NUM_EPOCHS}] "
        f"train_loss={train_loss:.4f}  "
        f"val_loss={val_loss:.4f}  "
        f"val_SI-SDR(speech)={val_sisdr_speech:.2f}dB")

    # Save best
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_si_sdr": val_sisdr_speech,
        }, CKPT_DIR / "best.pt")
        log(f"  → Saved best checkpoint (val_loss={val_loss:.4f})")

log("\nTraining complete.")
log(f"Best val_loss: {best_val_loss:.4f}")
log_f.close()
