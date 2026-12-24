"""Raw-observation quality policy and training-only synthetic modality masking."""
from __future__ import annotations

import torch
from torch import nn


def observed_quality(images: torch.Tensor, mask: torch.Tensor | None):
    """Clean nonfinite input and compute availability from observed pixels only."""
    if images.ndim != 4 or not images.is_floating_point():
        raise ValueError("Expected a floating point BCHW image tensor")
    finite = torch.isfinite(images)
    if mask is not None:
        if mask.shape != images.shape or mask.device != images.device:
            raise ValueError("Observed mask must match BCHW image shape and device")
        if mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Observed mask must contain only zero and one")
        finite = finite & mask.bool()
    cleaned = torch.where(finite, images, torch.zeros_like(images))
    fraction = finite.float().mean(dim=(-2, -1))
    available = finite.any(dim=(-2, -1))
    return cleaned, finite, fraction, available, available.any(dim=1)


class ModalityDropout(nn.Module):
    """Separate synthetic effective mask from the original observed mask."""
    def __init__(self, probabilities, partial_probability=0.0, partial_fraction=0.15):
        super().__init__()
        probs = torch.as_tensor(probabilities, dtype=torch.float32)
        if probs.ndim != 1 or not torch.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all():
            raise ValueError("Modality dropout probabilities must be in [0, 1]")
        if not 0 <= partial_probability <= 1 or not 0 < partial_fraction < 1:
            raise ValueError("Invalid partial masking settings")
        self.register_buffer("probabilities", probs)
        self.partial_probability = partial_probability
        self.partial_fraction = partial_fraction

    def forward(self, images, observed_mask):
        cleaned, observed, fraction, available, eligible = observed_quality(images, observed_mask)
        if images.shape[1] != len(self.probabilities):
            raise ValueError("Dropout probabilities must match selected channel count")
        effective = observed.clone()
        if self.training:
            drop = (torch.rand(available.shape, device=images.device) < self.probabilities) & available
            effective = effective & ~drop[:, :, None, None]
            if self.partial_probability > 0:
                b, c, height, width = images.shape
                # One small random square per selected channel; fractional AREA, not width.
                side = self.partial_fraction ** 0.5
                rh, rw = max(1, int(height * side)), max(1, int(width * side))
                selected = torch.rand((b, c), device=images.device) < self.partial_probability
                y = torch.randint(0, height-rh+1, (b,c), device=images.device)
                x = torch.randint(0, width-rw+1, (b,c), device=images.device)
                ys = torch.arange(height, device=images.device)[None,None,:,None]
                xs = torch.arange(width, device=images.device)[None,None,None,:]
                region = (ys >= y[:,:,None,None]) & (ys < y[:,:,None,None]+rh) & (xs >= x[:,:,None,None]) & (xs < x[:,:,None,None]+rw)
                effective = effective & ~(selected[:,:,None,None] & region)
            # If synthetic masking erased the last observed pixel, restore the best-covered channel.
            lost = eligible & ~effective.flatten(1).any(dim=1)
            best = fraction.argmax(dim=1)
            restore = lost[:,None] & (torch.arange(images.shape[1],device=images.device)[None,:] == best[:,None])
            effective = torch.where(restore[:,:,None,None], observed, effective)
        return torch.where(effective, cleaned, torch.zeros_like(cleaned)), effective, {
            "observed_mask": observed,
            "effective_fraction": effective.float().mean(dim=(-2,-1)),
            "effective_available": effective.any(dim=(-2,-1)),
            "eligible": eligible,
        }
