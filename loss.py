"""
SI-SDR and SI-SNR losses (scale-invariant, as used in speech separation).
"""

import torch


def si_sdr(estimate, target, eps=1e-8):
    """
    Scale-Invariant Signal-to-Distortion Ratio.
    estimate, target: (B, T)
    returns: mean SI-SDR in dB (higher is better)
    """
    # Zero-mean
    target   = target   - target.mean(dim=-1, keepdim=True)
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)

    # Projection of estimate onto target
    dot = (estimate * target).sum(dim=-1, keepdim=True)
    t_norm_sq = (target ** 2).sum(dim=-1, keepdim=True) + eps
    proj = dot / t_norm_sq * target

    noise = estimate - proj

    ratio = (proj ** 2).sum(dim=-1) / ((noise ** 2).sum(dim=-1) + eps)
    return 10 * torch.log10(ratio + eps)


def si_snr(estimate, target, eps=1e-8):
    """
    Scale-Invariant Signal-to-Noise Ratio.
    Same formulation as SI-SDR (they are equivalent for zero-mean signals).
    """
    return si_sdr(estimate, target, eps)


def separation_loss(speech_est, noise_est, speech_gt, noise_gt, alpha=0.5):
    """
    Combined SI-SDR loss for both output streams.
    alpha: weight between speech and noise losses
    Returns scalar loss (negative SI-SDR, lower is better for optimizer).
    """
    loss_speech = -si_sdr(speech_est, speech_gt).mean()
    loss_noise  = -si_sdr(noise_est,  noise_gt).mean()
    return alpha * loss_speech + (1 - alpha) * loss_noise, loss_speech, loss_noise
