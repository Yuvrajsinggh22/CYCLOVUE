"""Official ImageNet initialization, with explicit file and hash provenance."""
from pathlib import Path
import torch
from torchvision.models import EfficientNet_B0_Weights
from src.config import PROJECT_ROOT
from src.data.normalization_v2 import file_hash

WEIGHT_NAME = 'efficientnet_b0_rwightman-7f5810bc.pth'
WEIGHT_SHA256 = '7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934'
DEFAULT_WEIGHT_PATH = PROJECT_ROOT / 'models/pretrained_imagenet' / WEIGHT_NAME


def verified_weights(path=None):
    path = Path(path or DEFAULT_WEIGHT_PATH)
    if not path.is_file():
        raise FileNotFoundError('Approved official ImageNet weight file is required; no automatic download.')
    if file_hash(path) != WEIGHT_SHA256:
        raise ValueError('ImageNet EfficientNet-B0 checkpoint checksum mismatch')
    return path, {'initialization': 'torchvision EfficientNet_B0_Weights.IMAGENET1K_V1',
                  'weight_sha256': WEIGHT_SHA256, 'weight_bytes': path.stat().st_size,
                  'weight_url': EfficientNet_B0_Weights.IMAGENET1K_V1.url,
                  'input_preprocessing': 'original TCIR v2 201x201 physical channel normalization, no ImageNet resizing/cropping'}


def load_imagenet_state(path):
    path, _ = verified_weights(path)
    return torch.load(path, map_location='cpu', weights_only=True)
