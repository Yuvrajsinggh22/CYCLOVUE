"""Canonical TCIR channel layout and shared pixel preprocessing."""
import numpy as np

CHANNEL_NAMES = ("IR1", "WV", "VIS", "PMW")
BASELINE_CHANNELS = (0, 1, 2)
INPUT_MODES = {"ir1_wv_vis": (0, 1, 2), "ir1_wv_pmw": (0, 1, 3),
               "ir1_wv_vis_pmw": (0, 1, 2, 3)}
PMW_CHANNEL = 3
PMW_SENTINEL_THRESHOLD = 1e10


def select_clean_channels(frame, selected, threshold=PMW_SENTINEL_THRESHOLD):
    """Return float32 HWC data; invalid pixels remain NaN until normalization."""
    if frame.ndim != 3 or frame.shape[-1] != len(CHANNEL_NAMES):
        raise ValueError(f"Expected TCIR HWC with four channels, got {frame.shape}")
    if len(selected) == 0 or len(set(selected)) != len(selected) or any(c not in range(4) for c in selected):
        raise ValueError(f"Invalid TCIR channel selection: {selected}")
    result = frame[..., list(selected)].astype(np.float32)
    result[~np.isfinite(result)] = np.nan
    if PMW_CHANNEL in selected:
        pmw = result[..., list(selected).index(PMW_CHANNEL)]
        pmw[np.abs(pmw) > threshold] = np.nan
    return result


def validate_stats(stats, selected):
    if "selected_channels" in stats and list(stats["selected_channels"]) != list(selected):
        raise ValueError("Normalization statistics channel order differs from selected channels")
    if "channel_names" in stats and list(stats["channel_names"]) != [CHANNEL_NAMES[c] for c in selected]:
        raise ValueError("Normalization statistics channel names differ from selected channels")
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if mean.shape != (len(selected),) or std.shape != mean.shape:
        raise ValueError("Normalization statistics length differs from selected channels")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Normalization means/stds must be finite and stds positive")
    return mean[:, None, None], std[:, None, None]


def normalize_frame(frame, selected, mean, std, threshold=PMW_SENTINEL_THRESHOLD):
    """CHW z-score, then map missing pixels to the normalized channel mean."""
    frame = select_clean_channels(frame, selected, threshold).transpose(2, 0, 1)
    return np.nan_to_num((frame - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)


def stats_for_channels(stats, selected):
    """Strictly validate a matching artifact, or project a declared four-channel v2 artifact."""
    source = list(stats.get("selected_channels", selected))
    selected = list(selected)
    if source == selected:
        return validate_stats(stats, selected)
    if source != [0, 1, 2, 3] or stats.get("fit_split") != "train":
        raise ValueError("Requested channels require a training-only four-channel statistics artifact")
    mean, std = validate_stats(stats, source)
    positions = [source.index(channel) for channel in selected]
    return mean[positions], std[positions]


def normalize_with_mask(frame, selected, mean, std, threshold=PMW_SENTINEL_THRESHOLD):
    """Normalized CHW and observed-pixel uint8 mask; quality is based on raw validity."""
    cleaned = select_clean_channels(frame, selected, threshold).transpose(2, 0, 1)
    mask = np.isfinite(cleaned)
    image = np.nan_to_num((cleaned - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    valid_fraction = mask.mean(axis=(1, 2)).astype(np.float32)
    return image, mask.astype(np.uint8), valid_fraction, mask.any(axis=(1, 2))
