"""
Mix WaveFake generated audio with ESC-50 noise.
Output structure:
  output/
    mixed/   - mixed audio (speech + noise)
    speech/  - clean speech (ground truth)
    noise/   - noise segment (ground truth)
"""

import os
import random
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path

# Paths
WAVEFAKE_DIR = Path("/home/jiashu/mix_voice_dataset/waveFake_dataset/generated_audio")
ESC50_DIR = Path("/home/jiashu/mix_voice_dataset/ESC50/audio")
OUTPUT_DIR = Path("/home/jiashu/mix_voice_dataset/output")

# Config
TARGET_SR = 22050   # resample everything to WaveFake's native SR
SNR_DB = 5          # signal-to-noise ratio in dB (lower = noisier)
NUM_SAMPLES = 5000  # number of mixed pairs to generate (set higher for full run)
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

# Create output dirs
for d in ["mixed", "speech", "noise"]:
    (OUTPUT_DIR / d).mkdir(parents=True, exist_ok=True)


def mix_at_snr(speech, noise, snr_db):
    """Mix speech and noise at a given SNR (dB)."""
    speech_power = np.mean(speech ** 2) + 1e-9
    noise_power = np.mean(noise ** 2) + 1e-9
    target_noise_power = speech_power / (10 ** (snr_db / 10))
    noise_scaled = noise * np.sqrt(target_noise_power / noise_power)
    return speech + noise_scaled, noise_scaled


def load_and_resample(path, target_sr):
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    return audio


def trim_or_pad_noise(noise, length):
    """Trim or tile noise to match speech length."""
    if len(noise) >= length:
        start = random.randint(0, len(noise) - length)
        return noise[start:start + length]
    else:
        repeats = int(np.ceil(length / len(noise)))
        return np.tile(noise, repeats)[:length]


# Collect all speech and noise files
speech_files = list(WAVEFAKE_DIR.rglob("*.wav"))
noise_files = list(ESC50_DIR.glob("*.wav"))

print(f"Found {len(speech_files)} speech files, {len(noise_files)} noise files")
print(f"Generating {NUM_SAMPLES} mixed samples at SNR={SNR_DB}dB...")

random.shuffle(speech_files)
selected_speech = speech_files[:NUM_SAMPLES]

for i, speech_path in enumerate(selected_speech):
    noise_path = random.choice(noise_files)

    # Load and resample
    speech = load_and_resample(speech_path, TARGET_SR)
    noise = load_and_resample(noise_path, TARGET_SR)

    # Match lengths
    noise = trim_or_pad_noise(noise, len(speech))

    # Mix
    mixed, noise_scaled = mix_at_snr(speech, noise, SNR_DB)

    # Clip to [-1, 1]
    mixed = np.clip(mixed, -1.0, 1.0)

    # Build output filename
    stem = f"{speech_path.parent.name}__{speech_path.stem}__{noise_path.stem}"
    sf.write(OUTPUT_DIR / "mixed"  / f"{stem}.wav", mixed,        TARGET_SR)
    sf.write(OUTPUT_DIR / "speech" / f"{stem}.wav", speech,       TARGET_SR)
    sf.write(OUTPUT_DIR / "noise"  / f"{stem}.wav", noise_scaled, TARGET_SR)

    if (i + 1) % 10 == 0:
        print(f"  [{i+1}/{NUM_SAMPLES}] done")

print(f"\nFinished! Output saved to: {OUTPUT_DIR}")
print(f"  mixed/:  {len(list((OUTPUT_DIR/'mixed').glob('*.wav')))} files")
print(f"  speech/: {len(list((OUTPUT_DIR/'speech').glob('*.wav')))} files")
print(f"  noise/:  {len(list((OUTPUT_DIR/'noise').glob('*.wav')))} files")
