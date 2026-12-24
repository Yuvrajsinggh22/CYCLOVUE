"""Rank-consistent seven cumulative logits for the existing eight categories."""
import torch
from torch import nn
import torch.nn.functional as F

from .classifier import _IMD_THRESHOLDS, vmax_to_category

THRESHOLDS = tuple(boundary for boundary, _ in _IMD_THRESHOLDS)
CATEGORY_NAMES = (vmax_to_category(0), *[name for _,name in _IMD_THRESHOLDS])


def ordinal_targets(wind):
    if not torch.isfinite(wind).all() or (wind < 0).any():
        raise ValueError("Wind targets must be finite and nonnegative")
    thresholds=wind.new_tensor(THRESHOLDS)
    return (wind.reshape(-1,1) >= thresholds).float()


def decode_ordinal(logits):
    if logits.shape[-1] != len(THRESHOLDS):
        raise ValueError("Expected seven cumulative logits")
    return (logits >= 0).sum(dim=-1)


def category_probabilities(logits):
    if logits.shape[-1] != len(THRESHOLDS):
        raise ValueError("Expected seven cumulative logits")
    cumulative=torch.sigmoid(logits.float())
    return torch.cat([1-cumulative[...,:1], cumulative[...,:-1]-cumulative[...,1:], cumulative[...,-1:]],dim=-1)


class CoralHead(nn.Module):
    """Shared score with learned strictly ordered cutpoints (positive gaps)."""
    def __init__(self, features):
        super().__init__()
        self.score=nn.Linear(features,1,bias=False)
        self.first=nn.Parameter(torch.tensor(-1.5))
        self.gaps=nn.Parameter(torch.full((len(THRESHOLDS)-1,), -0.4))

    def forward(self, embedding):
        cutpoints=torch.cat([self.first.reshape(1),self.first+torch.cumsum(F.softplus(self.gaps)+1e-4,dim=0)])
        return self.score(embedding).float()-cutpoints.float()
