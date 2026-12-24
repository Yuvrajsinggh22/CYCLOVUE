"""Scale-aware regression, CORAL and differentiable consistency objectives."""
import torch
from torch import nn
import torch.nn.functional as F
from .ordinal import THRESHOLDS, ordinal_targets


class MultiTaskLoss(nn.Module):
    def __init__(self, regression_weight=1.0, ordinal_weight=0.0, consistency_weight=0.0,
                 regression_scale=10.0, consistency_temperature=8.0, intensity_weights=None, class_weights=None):
        super().__init__()
        if any(w<0 for w in (regression_weight,ordinal_weight,consistency_weight)) or regression_weight<=0 or regression_scale<=0 or consistency_temperature<=0:
            raise ValueError("Invalid loss configuration")
        self.regression_weight=regression_weight
        self.ordinal_weight=ordinal_weight
        self.consistency_weight=consistency_weight
        self.regression_scale=regression_scale
        self.temperature=consistency_temperature
        self.register_buffer("intensity_weights",self._weights(intensity_weights,5))
        self.register_buffer("class_weights",self._weights(class_weights,8))

    @staticmethod
    def _weights(weights,count):
        values=torch.ones(count) if weights is None else torch.as_tensor(weights,dtype=torch.float32)
        if values.shape!=(count,) or not torch.isfinite(values).all() or (values<=0).any():
            raise ValueError("Weights must be finite, positive and match the bins/categories")
        return values

    @staticmethod
    def weighted_mean(values,weights):
        return (values*weights).sum()/weights.sum().clamp_min(1e-8)

    def forward(self, outputs, target):
        eligible=outputs["eligible"].bool()
        if not eligible.any():
            return None  # caller must skip backward/optimizer for empty eligible batches
        y=target.reshape(-1)[eligible].float()
        pred=outputs["vmax"][eligible].float()
        ordered=ordinal_targets(y)
        bins=(y[:,None]>=y.new_tensor([34,64,90,120])).sum(1)
        regression=F.smooth_l1_loss(pred/self.regression_scale,y/self.regression_scale,reduction="none",beta=1.)
        regression=self.weighted_mean(regression,self.intensity_weights[bins])
        ordinal=regression.new_zeros(())
        consistency=regression.new_zeros(())
        if self.ordinal_weight>0 or self.consistency_weight>0:
            logits=outputs["ordinal_logits"]
            if logits is None:
                raise ValueError("Ordinal logits required by configured objective")
            logits=logits[eligible].float()
            ordinal=self.weighted_mean(F.binary_cross_entropy_with_logits(logits,ordered,reduction="none").mean(1),self.class_weights[ordered.sum(1).long()])
            implied=torch.sigmoid((pred[:,None]-pred.new_tensor(THRESHOLDS))/self.temperature)
            consistency=F.mse_loss(torch.sigmoid(logits),implied)
        total=self.regression_weight*regression+self.ordinal_weight*ordinal+self.consistency_weight*consistency
        return {"total":total,"regression":regression,"ordinal":ordinal,"consistency":consistency}
