"""Raw TCIR preprocessing and cached research inference."""
import logging
import threading

import numpy as np
import torch

from src.data.channels import BASELINE_CHANNELS, CHANNEL_NAMES, normalize_frame, validate_stats
from src.models.classifier import vmax_to_category
from .registry import Registry, CHANNELS, PREPROCESSING_VERSION

logger = logging.getLogger(__name__)


def resolve_device(device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested device is unavailable; use auto or cpu")
    return torch.device(device)


class BaselinePreprocessor:
    """Reproduce the historical VIS guard, using the shared Phase 1 normalizer."""
    def __init__(self, stats):
        self.mean, self.std = validate_stats(stats, BASELINE_CHANNELS)

    def prepare(self, frame, channels=CHANNEL_NAMES, compare_repaired=False):
        channels = tuple(channels)
        if channels not in (CHANNELS, CHANNEL_NAMES):
            raise ValueError("Channels must be IR1,WV,VIS or IR1,WV,VIS,PMW in exact order")
        raw = np.asarray(frame)
        if raw.shape != (201, 201, len(channels)) or raw.dtype.kind not in "fiu":
            raise ValueError("Expected raw numeric HWC 201x201 with explicit channel order")
        raw = raw.astype(np.float32, copy=True)
        missing = ~np.isfinite(raw)
        quality = {f"{name.lower()}_missing_fraction": float(missing[..., i].mean())
                   for i, name in enumerate(channels)}
        quality["raw_channel_availability"] = {name: bool((~missing[..., i]).any()) for i, name in enumerate(channels)}
        vis = quality["vis_missing_fraction"]
        quality["vis_group"] = "fully_available" if vis == 0 else "fully_missing" if vis == 1 else "partially_missing"
        if len(channels) == 3:
            raw = np.concatenate([raw, np.full((201, 201, 1), np.nan, np.float32)], axis=-1)
        quality["historical_vis_sentinel_pixels"] = int((np.abs(raw[..., 2]) > 1e10).sum())
        # The old baseline accidentally guarded VIS; replay it to preserve exact provenance.
        guarded = raw.copy()
        guarded[..., 2][np.abs(guarded[..., 2]) > 1e10] = np.nan
        normalized = normalize_frame(guarded, BASELINE_CHANNELS, self.mean, self.std)
        if compare_repaired:
            repaired = normalize_frame(raw, BASELINE_CHANNELS, self.mean, self.std)
            quality["phase1_preprocessing_equal"] = bool(np.array_equal(normalized, repaired))
        return torch.from_numpy(np.ascontiguousarray(normalized)), quality


class InferenceEngine:
    def __init__(self, registry=None, device="auto"):
        self.registry = registry or Registry()
        self.device = resolve_device(device)
        self.preprocessor = BaselinePreprocessor(self.registry.stats)
        self._models = {}
        self._lock = threading.RLock()

    def model(self, model_id):
        with self._lock:
            if model_id not in self._models:
                self._models[model_id] = self.registry.load(model_id, self.device)
                logger.info("loaded_model model_id=%s device=%s", model_id, self.device)
            return self._models[model_id]

    def forward_normalized(self, model_id, tensor):
        if tensor.ndim != 4 or tuple(tensor.shape[1:]) != (3, 201, 201) or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError("Expected finite normalized float32 BCHW tensor")
        with self._lock, torch.inference_mode():
            output = self.model(model_id)(tensor.to(self.device))
        if output.shape != (len(tensor), 1) or not torch.isfinite(output).all():
            raise RuntimeError("Model produced invalid output")
        return output[:, 0].cpu().numpy()

    def predict(self, model_id, frames, channels=CHANNEL_NAMES):
        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None]
        if frames.ndim != 4 or len(frames) == 0:
            raise ValueError("Expected one raw HWC frame or nonempty BHWC batch")
        prepared = [self.preprocessor.prepare(frame, channels) for frame in frames]
        values = self.forward_normalized(model_id, torch.stack([item[0] for item in prepared]))
        spec = self.registry.get(model_id)
        return [{"model_id": model_id, "model_version": spec.version,
                 "preprocessing_version": PREPROCESSING_VERSION, "vmax_knots": float(value),
                 "provisional_category": vmax_to_category(float(value)) if value >= 0 else None,
                 "data_quality": quality, "research_estimate": True}
                for value, (_, quality) in zip(values, prepared)]
