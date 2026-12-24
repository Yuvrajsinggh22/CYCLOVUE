"""Representative Phase 3C pilot; never saves or reuses pilot-trained weights."""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from src.data.tcir_dataset import TCIRDataset
from src.data.normalization_v2 import train_sample
from .experiment import read_artifacts, load_experiment, build_components
from .pretrained import verified_weights, load_imagenet_state
from .phase3c_runtime import runtime_settings, make_persistent_loader, fine_tune_optimizer, execute_epoch, sync
from .train_phase3 import choose_device, seed_all, train_or_evaluate_batch, write_json

KEYS=['source_file','source_row_idx']


def representative_rows(index,quality,train_count=256,val_count=128):
    # Sample the provenance-verified Phase 3A training strata; never use test rows.
    sample=quality[KEYS].merge(index,on=KEYS,validate='one_to_one')
    if not sample.split.eq('train').all():
        raise ValueError('Pilot quality sample contains nontraining observations')
    train=train_sample(sample,sample_size=train_count,seed=42,block_size=16)
    val=index[index.split.eq('val')].copy()
    # Select source-stratified contiguous validation blocks spanning the available tracks.
    groups=list(val.groupby('source_file',sort=True))
    rng=np.random.default_rng(42)
    sizes=np.array([len(g) for _,g in groups]); target=min(val_count,len(val))
    allocation=np.floor(target*sizes/sizes.sum()).astype(int)
    for i in np.argsort(-(target*sizes/sizes.sum()-allocation),kind='stable')[:target-allocation.sum()]:allocation[i]+=1
    parts=[]
    for (_,group),n in zip(groups,allocation):
        if n==0:continue
        group=group.sort_values('source_row_idx').reset_index(drop=True)
        windows=np.array_split(np.arange(len(group)),max(1,int(np.ceil(n/16))))
        quotas=np.array_split(np.arange(n),len(windows))
        for window,quota in zip(windows,quotas):
            start=int(rng.integers(0,len(window)-len(quota)+1));parts.append(group.iloc[window[start:start+len(quota)]])
    validation=pd.concat(parts,ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    assert len(train)==min(train_count,len(sample)) and len(validation)==target
    return train,validation


def compact_pilot_cache(cfg,train,val,path):
    """One small temporary four-channel cache for local mounted-Drive testing only."""
    path=Path(path)
    if path.exists():raise FileExistsError('Pilot cache path already exists')
    rows=pd.concat([train,val],ignore_index=True)
    start=time.perf_counter()
    # Read sorted by original source and restore sample identity to the temporary matrix.
    ordered=rows.sort_values(KEYS)
    with h5py.File(path,'x') as output:
        matrix=output.create_dataset('matrix',shape=(len(rows),201,201,4),dtype='float32')
        for source,group in ordered.groupby('source_file',sort=False):
            with h5py.File(cfg.active_tcir_paths()[source],'r') as handle:
                indices=group.source_row_idx.to_numpy(dtype=int)
                # Read contiguous runs without fetching unrelated frames.
                cuts=np.where(np.diff(indices)!=1)[0]+1
                for positions in np.split(np.arange(len(group)),cuts):
                    block=handle['matrix'][indices[positions[0]]:indices[positions[-1]]+1]
                    for offset,pos in enumerate(positions):matrix[int(group.index[pos])]=block[offset]
    elapsed=time.perf_counter()-start
    mapped=rows.copy();mapped['source_file']='pilot_cache';mapped['source_row_idx']=np.arange(len(mapped))
    mapped_cfg=replace(cfg,data_mode='local',local_root=path.parent,tcir_files={'pilot_cache':path.name})
    return mapped_cfg,mapped[mapped.split.eq('train')],mapped[mapped.split.eq('val')],{'seconds':elapsed,'bytes':path.stat().st_size,'frames':len(rows),'kind':'temporary representative subset; not full SSD cache'}


def measure_loader(dataset,runtime,device,candidates):
    results=[]
    for workers in candidates:
        loader=None
        try:
            loader,sampler=make_persistent_loader(dataset,32,workers,True,42,device,runtime)
            timings=[]
            for epoch in (0,1):
                sampler.set_epoch(epoch);start=time.perf_counter();seen=0
                for batch in loader:seen+=len(batch[0])
                timings.append(time.perf_counter()-start)
                if seen!=len(dataset):raise RuntimeError('Loader omitted observations')
            results.append({'workers':workers,'status':'passed','first_pass_seconds':timings[0],
                            'second_pass_seconds':timings[1],'second_pass_frames_per_second':len(dataset)/timings[1]})
        except (RuntimeError,OSError) as exc:
            results.append({'workers':workers,'status':'failed','reason':str(exc)[:300]})
        finally:
            del loader
            gc.collect()
    successful=[r for r in results if r['status']=='passed']
    if not successful:raise RuntimeError('No DataLoader worker configuration passed')
    selected=max(successful,key=lambda r:r['second_pass_frames_per_second'])['workers']
    return results,selected


def benchmark_candidate(cfg,stats,weights,train,val,experiment,batch_size,workers,runtime,device,state):
    config=load_experiment(experiment);settings=config['training']
    seed_all(settings['seed'])
    train_ds=TCIRDataset('train',train,stats,cfg,input_mode=config['input_mode'],return_quality=True)
    val_ds=TCIRDataset('val',val,stats,cfg,input_mode=config['input_mode'],return_quality=True)
    model=loss=dropout=optimizer=scaler=train_loader=val_loader=None
    result={'experiment':experiment,'batch_size':batch_size,'workers':workers,'status':'failed'}
    try:
        if device.type=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();free,total=torch.cuda.mem_get_info()
        else:free=total=None
        model,loss,dropout,_=build_components(config,weights,backbone_state=state)
        model=model.to(device,memory_format=torch.channels_last);loss=loss.to(device);dropout=dropout.to(device)
        optimizer=fine_tune_optimizer(model,runtime,device);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda',init_scale=1024.)
        train_loader,train_sampler=make_persistent_loader(train_ds,batch_size,workers,True,42,device,runtime)
        val_loader,val_sampler=make_persistent_loader(val_ds,batch_size,workers,False,42,device,runtime)
        model.train();dropout.train()
        warm=next(iter(train_loader))
        warm_record=train_or_evaluate_batch(warm,model,loss,dropout,optimizer,scaler,device,settings['max_grad_norm'],True,optimized=True,diagnostics=False)
        del warm
        sync(device)
        train_sampler.set_epoch(1)
        measured=execute_epoch(train_loader,model,loss,dropout,optimizer,scaler,device,settings['max_grad_norm'],True,quiet=True)
        # Separate first-use worker startup and CUDA kernel setup from the
        # sustained validation timing (workers persist across full epochs).
        model.eval();dropout.eval()
        start=time.perf_counter()
        warm=next(iter(val_loader))
        with torch.no_grad():
            train_or_evaluate_batch(warm,model,loss,dropout,optimizer,scaler,device,settings['max_grad_norm'],False,optimized=True,diagnostics=False)
        del warm
        sync(device)
        result['validation_startup_seconds']=time.perf_counter()-start
        validation=execute_epoch(val_loader,model,loss,dropout,optimizer,scaler,device,settings['max_grad_norm'],False,quiet=True)
        allocated=torch.cuda.max_memory_allocated() if device.type=='cuda' else None
        reserved=torch.cuda.max_memory_reserved() if device.type=='cuda' else None
        training_rate=measured['timing']['observations_per_second'];val_rate=validation['timing']['observations_per_second']
        stable=warm_record['updated'] and measured['updates']>0 and measured['nonfinite_gradient_batches']==0 and validation['eligible']>0
        headroom=reserved <= free*(1-runtime['vram_headroom_fraction']) if device.type=='cuda' else True
        result.update(status='passed' if stable and headroom else 'unstable_or_insufficient_headroom',
                      train=measured,val=validation,warmup_updated=warm_record['updated'],stable_gradients=stable,
                      gpu_free_before_bytes=free,gpu_total_bytes=total,peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,
                      vram_headroom_pass=headroom,estimated_epoch_seconds=60059/training_rate+10540/val_rate)
    except (torch.OutOfMemoryError,RuntimeError) as exc:
        if isinstance(exc,torch.OutOfMemoryError) or 'out of memory' in str(exc).lower():
            result.update(status='oom',reason=str(exc)[:300])
        elif any(message in str(exc).lower() for message in ('dataloader worker', 'shared memory', 'bus error')):
            result.update(status='loader_failed',reason=str(exc)[:300])
        else:raise
    finally:
        train_ds.close();val_ds.close()
        del model,loss,dropout,optimizer,scaler,train_loader,val_loader
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    print(experiment,batch_size,result['status'],f"train {result.get('train',{}).get('timing',{}).get('observations_per_second','-')} frames/s",flush=True)
    return result


def select_common(results, experiments=('E2','E0')):
    by={(r['experiment'],r['batch_size']):r for r in results if r['status']=='passed'}
    stable=sorted({batch for _,batch in by if all((name,batch) in by for name in experiments)})
    if not stable:raise RuntimeError(f'No stable comparable batch size across {experiments}')
    best=min(stable,key=lambda b:sum(by[name,b]['estimated_epoch_seconds'] for name in experiments))
    return best,{name:by[name,best]['estimated_epoch_seconds'] for name in experiments}


def run_pilot(output, *, device_name='auto', train_count=256,val_count=128,workers=None,weights_path=None,compact=False,cache_manifest=None,include_e1=False):
    if train_count<128 or val_count<64:raise ValueError('Representative pilot requires >=128 train and >=64 validation rows')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    cfg,index,stats,weights,quality,provenance=read_artifacts()
    path,init=verified_weights(weights_path);state=load_imagenet_state(path)
    device=choose_device(device_name);torch.set_num_threads(min(4,os.cpu_count() or 1));runtime=runtime_settings()
    train,val=representative_rows(index,quality,train_count,val_count)
    pd.concat([train,val]).to_csv(output/'source_rows.csv',index=False)
    original_mode=cfg.data_mode
    temporary=None;local_stage=None
    try:
        if compact:
            temporary=output/'pilot_temporary_cache.h5'
            cfg,train,val,local_stage=compact_pilot_cache(cfg,train,val,temporary)
            print('Representative subset staged once:',local_stage,flush=True)
        dataset=TCIRDataset('train',train,stats,cfg,input_mode='ir1_wv_vis_pmw',return_quality=True)
        try:loader_results,selected_workers=measure_loader(dataset,runtime,device,runtime['worker_candidates'] if workers is None else workers)
        finally:dataset.close()
        results=[]
        experiments=('E2','E0','E1') if include_e1 else ('E2','E0')
        for name in experiments:
            for batch in runtime['batch_candidates']:
                results.append(benchmark_candidate(cfg,stats,weights,train,val,name,batch,selected_workers,runtime,device,state))
                write_json(output/'pilot_progress.json',{'results':results,'loader_results':loader_results})
        selected,epoch_seconds=select_common(results)
        optional_status='not_requested'
        if include_e1:
            try:
                selected,epoch_seconds=select_common(results,experiments)
                optional_status='passed'
            except RuntimeError:
                optional_status='no_stable_common_batch'
        primary_seconds=20*sum(epoch_seconds[name] for name in ('E2','E0'))
        planned_seconds=20*sum(epoch_seconds.values())
        cache=json.loads(Path(cache_manifest).read_text()) if cache_manifest else None
        cache_seconds=cache.get('copy_seconds',0) if cache else 0
        report={'status':'complete','runtime_platform':platform.platform(),'colab':bool(os.environ.get('COLAB_RELEASE_TAG') or os.environ.get('COLAB_GPU')),
                'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
                'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory if device.type=='cuda' else None,
                'torch':torch.__version__,'runtime':runtime,'dataset_mode':original_mode,'cache_kind':'compact_representative_subset' if compact else 'dataset_direct',
                'compact_cache':local_stage,'full_cache_manifest':cache,'pretrained':init,'provenance':provenance,
                'pilot_train_frames':len(train),'pilot_val_frames':len(val),'loader_results':loader_results,'results':results,
                'selected_batch_size':selected,'selected_workers':selected_workers,'estimated_epoch_seconds':epoch_seconds,
                'requested_experiments':list(experiments),'optional_e1_status':optional_status,
                'estimated_e0_e2_20epoch_hours_excluding_full_cache':primary_seconds/3600,
                'estimated_e0_e2_hours_including_measured_full_cache':(primary_seconds+cache_seconds)/3600 if cache else None,
                'estimated_planned_20epoch_hours_excluding_full_cache':planned_seconds/3600,
                'estimated_planned_hours_including_measured_full_cache':(planned_seconds+cache_seconds)/3600 if cache else None,
                'estimate_limitations':'Pilot only; timing depends on runtime/storage/cache warmth, coverage, checkpoint overhead, and epoch variability. No test or model selection/tuning.'}
        write_json(output/'pilot_report.json',report)
        print(json.dumps({key:report[key] for key in ('selected_batch_size','selected_workers','estimated_epoch_seconds','estimated_e0_e2_20epoch_hours_excluding_full_cache')},indent=2),flush=True)
        return report
    finally:
        # Only remove the new disposable representative cache owned by this pilot.
        if temporary is not None and temporary.is_file():temporary.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--device',default='auto',choices=('auto','cpu','cuda'));p.add_argument('--train-count',type=int,default=256);p.add_argument('--val-count',type=int,default=128);p.add_argument('--workers',type=int,nargs='+');p.add_argument('--weights');p.add_argument('--compact-pilot-cache',action='store_true');p.add_argument('--cache-manifest');p.add_argument('--include-e1',action='store_true');a=p.parse_args()
    run_pilot(a.output,device_name=a.device,train_count=a.train_count,val_count=a.val_count,workers=a.workers,weights_path=a.weights,compact=a.compact_pilot_cache,cache_manifest=a.cache_manifest,include_e1=a.include_e1)
