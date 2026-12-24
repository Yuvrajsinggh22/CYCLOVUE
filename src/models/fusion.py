"""Small reliability and local/global feature modules for a shared CNN."""
import torch
from torch import nn
import torch.nn.functional as F


class ReliabilityGate(nn.Module):
    def __init__(self, channels, hidden=16):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(channels*3, hidden), nn.SiLU(), nn.Linear(hidden, channels))
        # Begin with uniform weights among available channels, then learn a data-dependent gate.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, images, mask):
        observed = mask.float()
        values = torch.where(mask.bool(),images.float(),torch.zeros_like(images,dtype=torch.float32))
        count = observed.sum(dim=(-2,-1))
        fraction = observed.mean(dim=(-2,-1))
        average = values.sum(dim=(-2,-1)) / count.clamp_min(1)
        magnitude = values.abs().sum(dim=(-2,-1)) / count.clamp_min(1)
        available = count > 0
        logits = self.network(torch.cat([average, magnitude, fraction], dim=1)).float()
        # Finite softmax even for empty samples; zero unavailable weights then renormalize.
        weights = torch.softmax(logits.masked_fill(~available, -1e9), dim=1) * available.float()
        weights = weights / weights.sum(dim=1,keepdim=True).clamp_min(1e-12)
        scale = weights * available.sum(dim=1,keepdim=True)
        return values.to(images.dtype) * scale[:,:,None,None].to(images.dtype), weights


class LocalGlobalPooling(nn.Module):
    """Pool central-half and full intermediate maps, with one small projection."""
    def __init__(self, channels=112, output_dim=64):
        super().__init__()
        self.output_dim = output_dim
        self.projection = nn.Sequential(nn.Linear(2*channels,output_dim),nn.SiLU())

    def forward(self, features):
        h,w=features.shape[-2:]
        if min(h,w)<4:
            raise ValueError("Intermediate map is too small for meaningful local pooling")
        ch,cw=max(1,(h+1)//2),max(1,(w+1)//2)
        top,left=(h-ch)//2,(w-cw)//2
        local=F.adaptive_avg_pool2d(features[:,:,top:top+ch,left:left+cw],1).flatten(1)
        global_=F.adaptive_avg_pool2d(features,1).flatten(1)
        return self.projection(torch.cat([local,global_],dim=1))
