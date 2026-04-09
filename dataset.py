import os
import torch
import numpy as np
import soundfile as sf
from torch.utils.data import Dataset
from pathlib import Path


class MixedAudioDataset(Dataset):
    def __init__(self, output_dir, sample_rate=22050, max_len=None):
        self.output_dir = Path(output_dir)
        self.sample_rate = sample_rate
        self.max_len = max_len

        self.mixed_files = sorted((self.output_dir / "mixed").glob("*.wav"))
        self.speech_files = sorted((self.output_dir / "speech").glob("*.wav"))
        self.noise_files  = sorted((self.output_dir / "noise").glob("*.wav"))

        assert len(self.mixed_files) == len(self.speech_files) == len(self.noise_files), \
            "Mismatch in number of files across mixed/speech/noise"

    def __len__(self):
        return len(self.mixed_files)

    def _load(self, path):
        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if self.max_len is not None:
            if len(audio) > self.max_len:
                audio = audio[:self.max_len]
            else:
                audio = np.pad(audio, (0, self.max_len - len(audio)))
        return torch.tensor(audio)

    def __getitem__(self, idx):
        mixed  = self._load(self.mixed_files[idx])
        speech = self._load(self.speech_files[idx])
        noise  = self._load(self.noise_files[idx])
        return mixed, speech, noise
