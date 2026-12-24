"""Phase 3 shared EfficientNet-B0, independent of historical model factories."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0

from src.data.quality_policy import observed_quality
from .fusion import ReliabilityGate, LocalGlobalPooling
from .ordinal import CoralHead, CATEGORY_NAMES, decode_ordinal, category_probabilities
from .classifier import vmax_to_category


class CycloneModel(nn.Module):
    def __init__(self, channels=3, use_masks=False, gated=False, local_global=False, ordinal=False, backbone_state=None):
        super().__init__()
        if channels not in (3,4):
            raise ValueError("Expected three or four physical satellite channels")
        self.channels=channels
        self.use_masks=use_masks
        # Historical Phase 3B smoke calls keep fresh initialization. Full Phase 3C
        # receives a locally verified official ImageNet state; no automatic downloads.
        backbone=efficientnet_b0(weights=None)
        if backbone_state is not None:
            backbone.load_state_dict(backbone_state, strict=True)
        self.features=backbone.features
        self.gate=ReliabilityGate(channels) if gated else None
        old=self.features[0][0]
        stem_channels=channels*(2 if use_masks else 1)
        if stem_channels!=old.in_channels:
            new=nn.Conv2d(stem_channels,old.out_channels,old.kernel_size,old.stride,old.padding,bias=False)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:,:3].copy_(old.weight)
                if channels==4:
                    new.weight[:,3:4].copy_(old.weight.mean(dim=1,keepdim=True))
                # Explicit mask planes start at zero and are learned during training.
            self.features[0][0]=new
        self.local_global=LocalGlobalPooling(112,64) if local_global else None
        self.embedding_dim=1280+(self.local_global.output_dim if self.local_global else 0)
        self.regression=nn.Linear(self.embedding_dim,1)
        nn.init.constant_(self.regression.bias,40.0)  # fixed v2 training-median prior, shared by E0/E1/E2
        self.dropout=nn.Dropout(0.2)
        self.ordinal=CoralHead(self.embedding_dim) if ordinal else None

    def forward(self, images, observed_mask=None):
        if images.ndim!=4 or images.shape[1]!=self.channels:
            raise ValueError("Input shape does not match configured physical channels")
        if self.use_masks and observed_mask is None:
            raise ValueError("This model requires an explicit observed validity mask")
        cleaned,mask,fraction,available,valid=observed_quality(images,observed_mask)
        # The training runner filters before the CNN. Also support safe standalone all-invalid forward.
        if self.gate is not None:
            cleaned,gates=self.gate(cleaned,mask)
        else:
            gates=available.float()/available.sum(dim=1,keepdim=True).clamp_min(1)
        inputs=torch.cat([cleaned,mask.to(cleaned.dtype)],dim=1) if self.use_masks else cleaned
        local=None
        intermediate_shape=None
        for stage,layer in enumerate(self.features):
            inputs=layer(inputs)
            if stage==5 and self.local_global is not None:
                intermediate_shape=tuple(inputs.shape[-2:])
                local=self.local_global(inputs)
        embedding=F.adaptive_avg_pool2d(inputs,1).flatten(1)
        if local is not None:
            embedding=torch.cat([embedding,local],dim=1)
        embedding=torch.where(valid[:,None],embedding,torch.zeros_like(embedding))
        features=self.dropout(embedding)
        vmax=F.softplus(self.regression(features).float()).squeeze(1)
        # Invalid slots are internal placeholders, always accompanied by eligible=False.
        vmax=torch.where(valid,vmax,torch.zeros_like(vmax))
        logits=self.ordinal(features) if self.ordinal is not None else None
        if logits is not None:
            logits=torch.where(valid[:,None],logits,torch.zeros_like(logits))
        return {"vmax":vmax,"ordinal_logits":logits,"embedding":embedding,"gating_weights":gates,
                "eligible":valid,"valid_fraction":fraction,"intermediate_shape":intermediate_shape}

    @torch.inference_mode()
    def predict(self, images, observed_mask):
        """New-model inference on normalized BCHW with required physical masks.

        Return insufficient-data and no Vmax/category for all-invalid observations.
        """
        if self.training:
            raise RuntimeError("Use model.eval() for inference")
        if images.ndim!=4 or images.shape[1]!=self.channels:
            raise ValueError("Prediction input shape does not match configured satellite channels")
        if observed_mask is None:
            raise ValueError("Prediction requires the observed mask for data-quality decisions")
        # Filter before the backbone, including when the whole request is invalid.
        _,_,fractions,_,eligible=observed_quality(images,observed_mask)
        result=[{"status":"insufficient_data","vmax_knots":None,"provisional_category":None,
                 "regression_provisional_category":None,"gating_weights":None,"valid_fraction":fractions[i].cpu().tolist(),"ordinal_probabilities":None}
                for i in range(len(images))]
        if eligible.any():
            outputs=self(images[eligible],observed_mask[eligible])
            for j,i in enumerate(eligible.nonzero(as_tuple=True)[0].cpu().tolist()):
                wind=float(outputs["vmax"][j])
                logits=outputs["ordinal_logits"]
                result[i]={"status":"ok","vmax_knots":wind,
                           "provisional_category":vmax_to_category(wind) if logits is None else CATEGORY_NAMES[int(decode_ordinal(logits[j]))],
                           "regression_provisional_category":vmax_to_category(wind),
                           "gating_weights":outputs["gating_weights"][j].cpu().tolist(),
                           "valid_fraction":fractions[i].cpu().tolist(),
                           "ordinal_probabilities":None if logits is None else category_probabilities(logits[j]).cpu().tolist()}
        return result
