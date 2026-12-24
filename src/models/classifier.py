"""Provisional intensity categories based on IMD-style wind thresholds.
The historical TCIR wind averaging convention has not been harmonized to
IMD's three-minute sustained surface wind convention. Boundaries are
continuous lower-inclusive thresholds (17, 28, 34, 48, 64, 90, 120 kt).
"""

from __future__ import annotations

import math
from numbers import Real

_IMD_THRESHOLDS = [
    (17, "Depression (D)"),
    (28, "Deep Depression (DD)"),
    (34, "Cyclonic Storm (CS)"),
    (48, "Severe Cyclonic Storm (SCS)"),
    (64, "Very Severe Cyclonic Storm (VSCS)"),
    (90, "Extremely Severe Cyclonic Storm (ESCS)"),
    (120, "Super Cyclonic Storm (SuCS)"),
]


def vmax_to_category(vmax_knots: float) -> str:
    """Map finite, nonnegative wind in knots to a provisional category."""
    if isinstance(vmax_knots, bool) or not isinstance(vmax_knots, Real) or not math.isfinite(vmax_knots) or vmax_knots < 0:
        raise ValueError("Expected finite nonnegative wind speed in knots")
    if vmax_knots < 17:
        return "Below Depression (Low Pressure Area / Well-Marked LPA)"
    category = _IMD_THRESHOLDS[0][1]
    for threshold, name in _IMD_THRESHOLDS:
        if vmax_knots >= threshold:
            category = name
        else:
            break
    return category


def create_efficientnet_b0_regressor(pretrained: bool = True):
    """
    Build an EfficientNet-B0 backbone with a single-unit regression head
    for predicting Vmax (max sustained wind speed, in knots).

    Input: (B, 3, H, W) tensor — channels are IR1/WV/VIS (NOT RGB).
    EfficientNet-B0's first conv layer expects 3 input channels, which
    matches our 3 selected TCIR channels.  We intentionally reuse
    ImageNet-pretrained conv1 weights on these non-RGB channels — the
    low-level filters (edges, textures) still provide a useful
    initialisation for satellite imagery (a well-documented transfer-
    learning practice in remote-sensing literature).

    Output: (B, 1) tensor — predicted Vmax in knots (squeeze at call
    site if a scalar is needed).
    """
    import torch.nn as nn
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    # Replace the classification head:
    #   Original: Sequential(Dropout(p=0.2), Linear(1280, 1000))
    #   Ours:     Sequential(Dropout(p=0.2), Linear(1280, 1))
    in_features = model.classifier[1].in_features  # 1280
    model.classifier[1] = nn.Linear(in_features, 1)

    return model


def create_resnet50_regressor(pretrained: bool = True):
    """
    Build a ResNet50 backbone with a single-unit regression head.
    """
    import torch.nn as nn
    from torchvision.models import resnet50, ResNet50_Weights

    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet50(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)

    return model


def create_mobilenet_v2_regressor(pretrained: bool = True):
    """
    Build a MobileNetV2 backbone with a single-unit regression head.
    """
    import torch.nn as nn
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)

    return model


if __name__ == "__main__":
    for v in [10, 20, 30, 40, 55, 75, 100, 130]:
        print(f"Vmax={v:>4} kt -> {vmax_to_category(v)}")

    # Quick sanity check for the regressors
    import torch
    dummy = torch.randn(2, 3, 201, 201)
    
    m_eff = create_efficientnet_b0_regressor(pretrained=False)
    print(f"\nEfficientNet-B0 output shape: {tuple(m_eff(dummy).shape)}")
    
    m_res = create_resnet50_regressor(pretrained=False)
    print(f"ResNet50 output shape: {tuple(m_res(dummy).shape)}")
    
    m_mob = create_mobilenet_v2_regressor(pretrained=False)
    print(f"MobileNetV2 output shape: {tuple(m_mob(dummy).shape)}")
