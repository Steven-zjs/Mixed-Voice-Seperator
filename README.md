# Mix Voice Dataset & Audio Separation

A speech separation pipeline that mixes AI-generated (fake) speech with environmental noise, trains a Transformer-based separator, and evaluates separation quality using SI-SDR / SI-SNR metrics.

## Project Structure

```
mix_voice_dataset/
├── mix_audio.py       # Mix WaveFake speech + ESC-50 noise to build dataset
├── gen_one.py         # Generate a single new mixed sample
├── dataset.py         # PyTorch Dataset for loading mixed/speech/noise triples
├── model.py           # SpecTransformerSeparator model
├── loss.py            # SI-SDR and SI-SNR loss functions
├── train.py           # Training script
├── infer.py           # Inference: separate a single audio file
├── evaluate.py        # Evaluation: compute metrics over a test set
├── checkpoints/
│   ├── best.pt        # Best model checkpoint
│   └── train_log.txt  # Training log
└── output/
    ├── mixed/         # Mixed audio (model input)
    ├── speech/        # Clean speech ground truth
    └── noise/         # Noise ground truth
```

---

## Data Sources

| Dataset | Description | Link |
|---------|-------------|------|
| **WaveFake** | AI-generated speech from 7 vocoders (LJSpeech, JSUT) | [Zenodo](https://zenodo.org/records/5642694) |
| **ESC-50** | 2000 environmental sound clips across 50 categories | [GitHub](https://github.com/karoldvl/ESC-50) |

---

## Pipeline Overview

```
WaveFake speech + ESC-50 noise
        ↓  mix_audio.py (SNR=5dB)
  mixed / speech / noise triplets
        ↓  train.py
  SpecTransformerSeparator
        ↓  infer.py / evaluate.py
  SI-SDR / SI-SNR metrics
```

---

## Model: SpecTransformerSeparator

Spectrum-domain Transformer separator.

```
Waveform (B, T)
    ↓ STFT (n_fft=1024, hop=256, Hann window)
Complex spectrum (B, F=513, T')
    ↓ Split into real + imag → (B, T', 1026)
    ↓ Linear projection → (B, T', 256)
    ↓ Transformer Encoder (4 layers, 8 heads)
    ↓ Two output heads + sigmoid
speech_mask (B, T', 1026)   noise_mask (B, T', 1026)
    ↓ Complex mask multiplication
speech_spectrum              noise_spectrum
    ↓ ISTFT
speech_waveform (B, T)       noise_waveform (B, T)
```

**Parameters:** ~3.95M

| Hyperparameter | Value |
|----------------|-------|
| n_fft | 1024 |
| hop_length | 256 |
| d_model | 256 |
| nhead | 8 |
| num_layers | 4 |
| dropout | 0.1 |

---

## Loss Function

Combined SI-SDR loss over both output streams:

```
loss = 0.5 × (-SI-SDR(speech_est, speech_gt))
     + 0.5 × (-SI-SDR(noise_est,  noise_gt))
```

SI-SDR (Scale-Invariant Signal-to-Distortion Ratio) is scale-invariant and measures separation quality in dB — higher is better.

---

## Training Results

Trained on 5000 mixed samples (4500 train / 500 val), 50 epochs.

| Epoch | val_loss | val SI-SDR (speech) |
|-------|----------|---------------------|
| 1 | -6.67 | 10.29 dB |
| 10 | -9.5x | ~13 dB |
| 50 | -11.65 | **14.93 dB** |

---

## Usage

### 1. Build the dataset

```bash
python mix_audio.py
```

Generates `output/mixed/`, `output/speech/`, `output/noise/` with 5000 triplets.

### 2. Train

```bash
conda activate aasist3
python train.py
```

Monitor training progress:
```bash
tail -f checkpoints/train_log.txt
```

### 3. Inference (single file)

```bash
# Random sample from dataset
python infer.py

# Specific sample by index
python infer.py --idx 42

# Custom mixed audio file
python infer.py --file path/to/mixed.wav
```

Output saved to `infer_output/`:
- `*__input_mixed.wav` — original mixed input
- `*__est_speech.wav` — separated speech
- `*__est_noise.wav` — separated noise
- `*__gt_speech.wav` — ground truth speech (if available)
- `*__gt_noise.wav` — ground truth noise (if available)

### 4. Evaluate on a test set

```bash
# Evaluate on default output/ dataset
python evaluate.py

# Evaluate on a custom test dataset
python evaluate.py --data_dir /path/to/test_dataset
```

The test dataset must follow the same structure:
```
test_dataset/
├── mixed/
├── speech/
└── noise/
```

---

## Requirements

```bash
conda activate aasist3
pip install librosa soundfile torch
```

---

## Metrics

| Metric | Description |
|--------|-------------|
| **SI-SDR** | Scale-Invariant SDR — main separation quality metric (dB, higher is better) |
| **SI-SNR** | Scale-Invariant SNR — equivalent to SI-SDR for zero-mean signals |
