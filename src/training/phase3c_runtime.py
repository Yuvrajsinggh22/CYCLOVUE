"""Shared efficient Phase 3C runtime components and measured epoch summaries."""
from __future__ import annotations

import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Sampler

from src.config import PROJECT_ROOT
from .train_phase3 import train_or_evaluate_batch


def runtime_settings():
    return yaml.safe_load((PROJECT_ROOT/'configs/phase3/phase3c_runtime.yaml').read_text())


class EpochSampler(Sampler):
    """Full random permutation per epoch with deterministic seed and no dropped rows."""
    def __init__(self,dataset,seed,shuffle):
        self.dataset=dataset
        self.seed=seed
        self.shuffle=shuffle
        self.epoch=0

    def set_epoch(self,epoch):
        self.epoch=int(epoch)

    def __iter__(self):
        if not self.shuffle:
            return iter(range(len(self.dataset)))
        generator=torch.Generator().manual_seed(self.seed+self.epoch)
        return iter(torch.randperm(len(self.dataset),generator=generator).tolist())

    def __len__(self):
        return len(self.dataset)


def make_persistent_loader(dataset,batch_size,workers,shuffle,seed,device,runtime):
    if batch_size<1 or workers<0:
        raise ValueError('Invalid batch size or worker count')
    sampler=EpochSampler(dataset,seed,shuffle)
    options={"batch_size":batch_size,"num_workers":workers,"sampler":sampler,"drop_last":False,
             "pin_memory":bool(runtime['pin_memory'] and device.type=='cuda'),
             "generator":torch.Generator().manual_seed(seed)}
    if workers>0:
        options.update(prefetch_factor=int(runtime['prefetch_factor']),persistent_workers=bool(runtime['persistent_workers']))
    return DataLoader(dataset,**options),sampler


def fine_tune_optimizer(model,runtime,device):
    """Train every parameter. Adapted stem and task/fusion heads use the higher LR."""
    stem_and_heads=[]
    backbone=[]
    for name,param in model.named_parameters():
        if name.startswith('features.') and not name.startswith('features.0.'):
            backbone.append(param)
        else:
            stem_and_heads.append(param)
    if len(backbone)+len(stem_and_heads)!=len(list(model.parameters())):
        raise RuntimeError('Optimizer groups do not cover all parameters')
    if not all(p.requires_grad for p in model.parameters()):
        raise ValueError('Unexpected frozen parameters')
    return torch.optim.AdamW([{'params':backbone,'lr':runtime['backbone_learning_rate'],'name':'backbone'},
                              {'params':stem_and_heads,'lr':runtime['stem_and_head_learning_rate'],'name':'stem_and_heads'}],
                             weight_decay=runtime['weight_decay'],fused=device.type=='cuda')


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def _confusion_summary(confusion):
    total=confusion.sum().item()
    support=confusion.sum(1)
    precision=confusion.diag()/confusion.sum(0).clamp_min(1)
    recall=confusion.diag()/support.clamp_min(1)
    f1=2*precision*recall/(precision+recall).clamp_min(1e-8)
    observed=support.gt(0)
    return {'confusion':confusion.tolist(),'accuracy':confusion.diag().sum().item()/total if total else None,
            'balanced_accuracy':float(recall[observed].mean()) if observed.any() else None,
            'macro_f1':float(f1[observed].mean()) if observed.any() else None,
            'support':support.tolist()}


def execute_epoch(loader,model,criterion,dropout,optimizer,scaler,device,max_grad_norm,training,
                  *, max_batches=None, quiet=False):
    """All rows by default. max_batches is an isolated pilot-only bound."""
    model.train(training)
    dropout.train(training)
    counts={key:0 for key in ('observations','eligible','excluded_all_invalid','synthetic_masked_pixels','common_eligible',
                              'absolute_error_sum','common_absolute_error_sum','ordinal_correct','regression_category_correct',
                              'extreme_count','extreme_absolute_error_sum','extreme_signed_error_sum','common_extreme_count','common_extreme_absolute_error_sum')}
    totals={name:0. for name in ('total','regression','ordinal','consistency')}
    updates=empty=nonfinite=0
    timing={'loader_wait_seconds':0.,'step_seconds':0.}
    reg_conf=torch.zeros(8,8,dtype=torch.float64)
    ordinal_conf=torch.zeros_like(reg_conf)
    sync(device)
    start=time.perf_counter()
    cursor=start
    iterator=iter(loader)
    batches=0
    while max_batches is None or batches<max_batches:
        try:batch=next(iterator)
        except StopIteration:break
        before=time.perf_counter()
        timing['loader_wait_seconds']+=before-cursor
        record=train_or_evaluate_batch(batch,model,criterion,dropout,optimizer,scaler,device,max_grad_norm,training,optimized=True,diagnostics=False)
        sync(device)
        cursor=time.perf_counter()
        timing['step_seconds']+=cursor-before
        batches+=1
        for key in counts: counts[key]+=record[key]
        updates+=int(record['updated'])
        empty+=int(record['eligible']==0)
        nonfinite+=int(record['nonfinite_gradient'])
        if record['loss'] is not None:
            for key,value in record['loss'].items():totals[key]+=value*record['eligible']
        if 'regression_confusion' in record:reg_conf+=torch.tensor(record['regression_confusion'])
        if 'ordinal_confusion' in record:ordinal_conf+=torch.tensor(record['ordinal_confusion'])
        if not quiet and batches%100==0:
            print(f"{'train' if training else 'val'} batch {batches}: {counts['observations']} seen, {counts['eligible']} eligible",flush=True)
    sync(device)
    wall=time.perf_counter()-start
    n=counts['eligible'];c=counts['common_eligible'];ext=counts['extreme_count'];common_ext=counts['common_extreme_count']
    observations=counts['observations']
    result={**counts,'batches':batches,'updates':updates,'empty_batches':empty,'nonfinite_gradient_batches':nonfinite,
            'coverage':n/observations if observations else 0.,'common_coverage':c/observations if observations else 0.,
            'mae_kt':counts['absolute_error_sum']/n if n else None,'common_mae_kt':counts['common_absolute_error_sum']/c if c else None,
            'extreme_mae_kt':counts['extreme_absolute_error_sum']/ext if ext else None,'extreme_bias_kt':counts['extreme_signed_error_sum']/ext if ext else None,
            'common_extreme_mae_kt':counts['common_extreme_absolute_error_sum']/common_ext if common_ext else None,
            'regression_category_accuracy':counts['regression_category_correct']/n if n else None,
            'ordinal_accuracy':counts['ordinal_correct']/n if n and model.ordinal is not None else None,
            'loss':{key:value/n if n else None for key,value in totals.items()},
            'timing':{**timing,'wall_seconds':wall,'observations_per_second':observations/wall if wall else 0.,'eligible_per_second':n/wall if wall else 0.}}
    if not training:
        result['regression_classification']=_confusion_summary(reg_conf)
        if model.ordinal is not None:result['ordinal_classification']=_confusion_summary(ordinal_conf)
    return result
