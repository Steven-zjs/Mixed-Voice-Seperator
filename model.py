"""
Spectrum-domain Transformer separator.

Pipeline:
  waveform -> STFT -> Transformer -> 2x mask -> ISTFT -> [speech, noise]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpecTransformerSeparator(nn.Module):
    def __init__(
        self,
        n_fft=1024,
        hop_length=256,
        d_model=256,
        nhead=8,
        num_layers=4,
        dropout=0.1,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.freq_bins = n_fft // 2 + 1   # 513

        # Project freq_bins → d_model
        self.input_proj = nn.Linear(self.freq_bins * 2, d_model)  # real + imag

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Two output heads: speech mask + noise mask (sigmoid → [0,1])
        self.speech_head = nn.Linear(d_model, self.freq_bins * 2)
        self.noise_head  = nn.Linear(d_model, self.freq_bins * 2)

    # ------------------------------------------------------------------
    def _stft(self, x):
        """x: (B, T) → complex STFT (B, F, T')"""
        window = torch.hann_window(self.n_fft, device=x.device)
        return torch.stft(x, self.n_fft, self.hop_length,
                          window=window, return_complex=True)

    def _istft(self, spec, length):
        """spec: (B, F, T') complex → (B, T)"""
        window = torch.hann_window(self.n_fft, device=spec.device)
        return torch.istft(spec, self.n_fft, self.hop_length,
                           window=window, length=length)

    # ------------------------------------------------------------------
    def forward(self, mixed):
        """
        mixed: (B, T) waveform
        returns: speech (B, T), noise (B, T)
        """
        B, T = mixed.shape

        # --- Spectrum ---
        spec = self._stft(mixed)                        # (B, F, T')
        real = spec.real                                # (B, F, T')
        imag = spec.imag

        # Interleave real/imag along feature dim: (B, T', F*2)
        F_, T_ = real.shape[1], real.shape[2]
        x = torch.stack([real, imag], dim=-1)           # (B, F, T', 2)
        x = x.permute(0, 2, 1, 3).reshape(B, T_, F_ * 2)  # (B, T', F*2)

        # --- Transformer ---
        x = self.input_proj(x)                          # (B, T', d_model)
        x = self.transformer(x)                         # (B, T', d_model)

        # --- Masks (sigmoid keeps values in [0,1]) ---
        speech_mask = torch.sigmoid(self.speech_head(x))   # (B, T', F*2)
        noise_mask  = torch.sigmoid(self.noise_head(x))

        # Reshape back to (B, F, T', 2)
        def apply_mask(mask, spec_real, spec_imag):
            m = mask.reshape(B, T_, F_, 2).permute(0, 2, 1, 3)
            mr, mi = m[..., 0], m[..., 1]
            out_real = mr * spec_real - mi * spec_imag
            out_imag = mr * spec_imag + mi * spec_real
            return torch.complex(out_real, out_imag)

        speech_spec = apply_mask(speech_mask, real, imag)
        noise_spec  = apply_mask(noise_mask,  real, imag)

        # --- ISTFT ---
        speech_wav = self._istft(speech_spec, T)
        noise_wav  = self._istft(noise_spec,  T)

        return speech_wav, noise_wav
