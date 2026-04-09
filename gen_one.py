import random
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path

WAVEFAKE_DIR = Path("waveFake_dataset/generated_audio")
ESC50_DIR    = Path("ESC50/audio")
OUTPUT_DIR   = Path("output")
TARGET_SR    = 22050
SNR_DB       = 5

random.seed(999)
np.random.seed(999)

speech_files = list(WAVEFAKE_DIR.rglob("*.wav"))
noise_files  = list(ESC50_DIR.glob("*.wav"))

existing = set(p.name.split("__")[1] for p in (OUTPUT_DIR/"mixed").glob("*.wav"))
new_speech = [f for f in speech_files if f.stem not in existing]
speech_path = random.choice(new_speech)
noise_path  = random.choice(noise_files)

speech = librosa.load(speech_path, sr=TARGET_SR, mono=True)[0]
noise  = librosa.load(noise_path,  sr=TARGET_SR, mono=True)[0]

L = len(speech)
if len(noise) >= L:
    start = random.randint(0, len(noise) - L)
    noise = noise[start:start + L]
else:
    noise = np.tile(noise, int(np.ceil(L / len(noise))))[:L]

speech_power = np.mean(speech ** 2) + 1e-9
noise_power  = np.mean(noise ** 2) + 1e-9
target_noise_power = speech_power / (10 ** (SNR_DB / 10))
noise_scaled = noise * np.sqrt(target_noise_power / noise_power)
mixed = np.clip(speech + noise_scaled, -1.0, 1.0)

stem = f"new_test__{speech_path.parent.name}__{speech_path.stem}__{noise_path.stem}"
sf.write(str(OUTPUT_DIR / "mixed"  / f"{stem}.wav"), mixed,        TARGET_SR)
sf.write(str(OUTPUT_DIR / "speech" / f"{stem}.wav"), speech,       TARGET_SR)
sf.write(str(OUTPUT_DIR / "noise"  / f"{stem}.wav"), noise_scaled, TARGET_SR)
print(stem)
