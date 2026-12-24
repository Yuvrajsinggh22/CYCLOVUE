"""Immutable provenance for the recovered historical baselines."""
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from src.config import load_config
from src.models.classifier import (create_efficientnet_b0_regressor,
    create_mobilenet_v2_regressor, create_resnet50_regressor)

DATASET_VERSION = "tcir-historical-2017-v1"
PREPROCESSING_VERSION = "historical-ir1-wv-vis-zscore-v1"
CHANNELS = ("IR1", "WV", "VIS")
INPUT_SHAPE = (3, 201, 201)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    architecture: str
    factory: object
    weights: Path
    weight_sha256: str
    stats_path: Path
    stats_sha256: str
    historical: dict

    @property
    def version(self):
        return f"historical-{self.weight_sha256[:12]}"

    def public(self):
        return dict(model_id=self.model_id, architecture=self.architecture, model_version=self.version,
                    weight_sha256=self.weight_sha256, weight_bytes=self.weights.stat().st_size,
                    normalization_sha256=self.stats_sha256, channels=list(CHANNELS), input_shape=list(INPUT_SHAPE),
                    dataset_version=DATASET_VERSION, preprocessing_version=PREPROCESSING_VERSION,
                    training_provenance="historical frame-year split; two train/validation storm overlaps",
                    historical_metrics={key: self.historical[key] for key in ("test_mae", "test_rmse", "best_val_mae", "test_samples")})


class Registry:
    def __init__(self, root=None):
        self.root = Path(root) if root else load_config().models_dir / "recovered_phase2"
        with (self.root / "artifact_manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
            self.manifest = {row["path"].replace("\\", "/"): row for row in csv.DictReader(stream)}
        self.stats_path = self.root / "data/metadata/normalization_stats.json"
        self.index_path = self.root / "data/metadata/tcir_merged_index.csv"
        self.stats_sha256 = self.verify("data/metadata/normalization_stats.json")
        self.index_sha256 = self.verify("data/metadata/tcir_merged_index.csv")
        self.stats = json.loads(self.stats_path.read_text())
        self.models = {}
        for model_id, name, factory, folder in (
            ("efficientnet_b0", "EfficientNet-B0", create_efficientnet_b0_regressor, "phase2_baseline"),
            ("mobilenetv2", "MobileNetV2", create_mobilenet_v2_regressor, "phase2_comparison/mobilenetv2"),
            ("resnet50", "ResNet50", create_resnet50_regressor, "phase2_comparison/resnet50"),
        ):
            relative = f"models/{folder}/{model_id}_best.pth"
            metrics = f"models/{folder}/test_metrics.json"
            self.verify(metrics)
            self.models[model_id] = ModelSpec(model_id, name, factory, self.root / relative,
                self.manifest[relative]["sha256"].lower(), self.stats_path, self.stats_sha256,
                json.loads((self.root / metrics).read_text()))

    def verify(self, relative):
        entry = self.manifest[relative]
        path = self.root / relative
        digest = sha256(path)
        if path.stat().st_size != int(entry["bytes"]) or digest != entry["sha256"].lower():
            raise ValueError(f"Artifact integrity mismatch: {relative}")
        return digest

    def verify_all(self):
        return {relative: self.verify(relative) for relative in self.manifest}

    def get(self, model_id):
        if model_id not in self.models:
            raise KeyError(model_id)
        return self.models[model_id]

    def load(self, model_id, device):
        spec = self.get(model_id)
        if sha256(spec.weights) != spec.weight_sha256:
            raise ValueError(f"Weight integrity mismatch: {model_id}")
        model = spec.factory(pretrained=False)
        state = torch.load(spec.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()
