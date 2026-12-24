"""Authorized full Phase 3C training using a measured, comparable pilot plan."""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import torch

from src.data.tcir_dataset import TCIRDataset
from src.data.normalization_v2 import file_hash
from .experiment import read_artifacts,load_experiment,build_components
from .pretrained import verified_weights,load_imagenet_state
from .phase3c_runtime import runtime_settings,make_persistent_loader,fine_tune_optimizer,execute_epoch
from .phase3c_checkpoint import retain_epoch_checkpoint,write_best_weights
from .checkpoint import restore_checkpoint
from .train_phase3 import choose_device,seed_all,write_json,local_tracking


def validate_pilot(path,cfg,device,provenance,init,runtime,required_batch=None,experiment='E2'):
    pilot=json.loads(Path(path).read_text())
    if pilot.get('status')!='complete' or pilot.get('cache_kind')!='dataset_direct':
        raise ValueError('Full training requires a completed direct-dataset pilot; compact subset timing is not valid for full I/O')
    if pilot['dataset_mode']!=cfg.data_mode or pilot['provenance']!=provenance or pilot['pretrained']!=init or pilot['runtime']!=runtime:
        raise ValueError('Pilot provenance, data mode or settings differ from the full run')
    if device.type!='cuda' or pilot['device']!='cuda' or pilot['gpu']!=torch.cuda.get_device_name(0) or pilot['torch']!=torch.__version__:
        raise ValueError('Full run requires a pilot on the same CUDA runtime/GPU/software configuration')
    batch=int(required_batch or pilot['selected_batch_size']);workers=int(pilot['selected_workers'])
    if batch not in runtime['batch_candidates'] or workers not in runtime['worker_candidates']:
        raise ValueError('Invalid selected pilot plan')
    required={'E2','E0',experiment}
    candidates=[r for r in pilot['results'] if r['batch_size']==batch and r['experiment'] in required]
    if len(candidates)!=len(required) or {r['experiment'] for r in candidates}!=required or any(r['status']!='passed' for r in candidates):
        raise ValueError(f'Selected batch requires a passing pilot for {sorted(required)}')
    free,_=torch.cuda.mem_get_info()
    if max(r['peak_reserved_bytes'] for r in candidates)>free*(1-runtime['vram_headroom_fraction']):
        raise ValueError('Available VRAM no longer supports the measured batch; stop and rerun pilot')
    return pilot,batch,workers


def _record_epoch(output,record):
    path=output/f"epoch_{record['epoch']:04d}.json"
    attempt=1
    while path.exists():
        # Previous records are retained when explicitly recovering from backup.
        attempt+=1;path=output/f"epoch_{record['epoch']:04d}_attempt{attempt}.json"
    write_json(path,record)


def run_full(experiment,output,pilot_report,*,weights_path=None,resume=None,mlflow=False,extend_to=None,approve_extension=False,device_name='auto',comparable_batch_size=None):
    device=choose_device(device_name)
    config=load_experiment(experiment);settings=config['training'];runtime=runtime_settings()
    cfg,index,stats,weights,quality,provenance=read_artifacts()
    weight_path,init=verified_weights(weights_path)
    output=Path(output);manifest_path=output/'run_manifest.json'
    previous=json.loads(manifest_path.read_text()) if resume and manifest_path.is_file() else None
    required_batch=previous['provenance']['batch_size'] if previous else comparable_batch_size
    pilot,batch,workers=validate_pilot(pilot_report,cfg,device,provenance,init,runtime,required_batch,experiment)
    provenance={**provenance,'phase':'3C','initialization':init,'configuration':config,'runtime':runtime,
                'pilot_sha256':file_hash(pilot_report),'batch_size':batch,'workers':workers}
    if resume:
        resume=Path(resume)
        if resume.resolve().parent!=output.resolve() or resume.name not in ('latest.pt','backup.pt') or not manifest_path.is_file():
            raise ValueError('Resume must use latest.pt or backup.pt in its original Phase 3C directory')
        manifest=previous
        # New Colab hardware may require a fresh pilot. Preserve all scientific
        # settings and the original effective batch; only I/O workers may vary.
        original=manifest['provenance']
        if manifest['mode']!='full' or any(original.get(k)!=v for k,v in provenance.items() if k not in ('pilot_sha256','workers')):
            raise ValueError('Run provenance mismatch')
        provenance=original
    elif output.exists():raise FileExistsError('Fresh full run requires unused directory; retention never targets historical folders')
    else:
        output.mkdir(parents=True)
        manifest={'phase':'3C','mode':'full','experiment':experiment,'status':'running','provenance':provenance,
                  'full_train_count':int(index.split.eq('train').sum()),'full_val_count':int(index.split.eq('val').sum()),
                  'device':device.type,'gpu':torch.cuda.get_device_name(0),'platform':platform.platform(),
                  'torch':torch.__version__,'selection_metric':'common_mae_kt','pilot_estimated_epoch_seconds':next(r['estimated_epoch_seconds'] for r in pilot['results'] if r['experiment']==experiment and r['batch_size']==batch),
                  'checkpoint_policy':'best_weights.pt, latest.pt and previous backup.pt; every epoch metrics retained',
                  'test_data_used':False,'max_epochs_approved':settings['epochs']}
    train_rows=index[index.split.eq('train')];val_rows=index[index.split.eq('val')]
    if (len(train_rows),len(val_rows))!=(60059,10540):raise ValueError('Full corrected train/validation cohort sizes changed')
    train=TCIRDataset('train',train_rows,stats,cfg,input_mode=config['input_mode'],return_quality=True)
    val=TCIRDataset('val',val_rows,stats,cfg,input_mode=config['input_mode'],return_quality=True)
    seed_all(settings['seed']);torch.set_num_threads(min(4,os.cpu_count() or 1))
    model,criterion,dropout,probabilities=build_components(config,weights,backbone_state=load_imagenet_state(weight_path))
    model=model.to(device,memory_format=torch.channels_last);criterion=criterion.to(device);dropout=dropout.to(device)
    optimizer=fine_tune_optimizer(model,runtime,device)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=settings['lr_factor'],patience=settings['lr_patience'])
    scaler=torch.amp.GradScaler('cuda',enabled=True,init_scale=1024.)
    progress={'epoch':0,'best_val_mae':None,'best_epoch':None,'bad_epochs':0,'optimizer_updates':0}
    recovering=bool(resume and resume.name=='backup.pt')
    if resume:
        progress=restore_checkpoint(resume,model,optimizer,scheduler,scaler,provenance,'full')
        best=None
        if (output/'best_weights.pt').is_file():
            best=torch.load(output/'best_weights.pt',map_location='cpu',weights_only=True)
            if best['provenance']!=provenance:raise ValueError('Best weights provenance mismatch')
            if progress['best_val_mae'] is None or best['value']<progress['best_val_mae']:
                progress.update(best_val_mae=best['value'],best_epoch=best['epoch'])
        # If the runtime stopped after latest.pt was committed but before best
        # weights were written, the latest model state is the missing best.
        if progress['best_epoch']==progress['epoch'] and (best is None or progress['best_val_mae']<best['value']):
            write_best_weights(output,model,progress,provenance)
        # Recover epoch JSON if a crash followed the checkpoint write but preceded metrics commit.
        last=progress.get('last_epoch_record')
        if last and not any(output.glob(f"epoch_{last['epoch']:04d}*.json")):
            _record_epoch(output,last)
    budget=int(manifest['max_epochs_approved'])
    if extend_to is not None:
        if not approve_extension or not resume or extend_to<=budget or progress['epoch']<budget or progress['bad_epochs']>=settings['early_stopping_patience'] or progress['best_epoch'] is None or progress['best_epoch']<budget-settings['early_stopping_patience']+1:
            raise ValueError('Extension requires explicit approval, completed existing budget and recent validation improvement')
        budget=int(extend_to);manifest['max_epochs_approved']=budget
    elif approve_extension:raise ValueError('Specify the explicitly approved extension epoch budget')
    manifest.update(status='running',parameter_count=sum(p.numel() for p in model.parameters()),
                    synthetic_complete_dropout_probabilities=probabilities,progress={k:v for k,v in progress.items() if k!='last_epoch_record'})
    runtime_record={'pilot_sha256':file_hash(pilot_report),'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'workers':workers,'batch_size':batch,'resume_epoch':progress['epoch']}
    manifest.setdefault('runtime_sessions',[]).append(runtime_record)
    if recovering:manifest['recovered_from_backup_epoch']=progress['epoch']
    write_json(manifest_path,manifest)
    train_loader,train_sampler=make_persistent_loader(train,batch,workers,True,settings['seed'],device,runtime)
    val_loader,val_sampler=make_persistent_loader(val,batch,workers,False,settings['seed']+10000,device,runtime)
    try:
        with local_tracking(mlflow,output,experiment) as tracker:
            if tracker is not None:tracker.log_params({'phase':'3C','experiment':experiment,'batch_size':batch,'workers':workers,'index_sha256':provenance['index_sha256'],'weight_sha256':init['weight_sha256']})
            if progress['bad_epochs']>=settings['early_stopping_patience']:
                manifest['status']='early_stopped'
            else:
                for epoch in range(progress['epoch']+1,budget+1):
                    train_sampler.set_epoch(epoch);val_sampler.set_epoch(epoch)
                    torch.cuda.reset_peak_memory_stats()
                    train_stats=execute_epoch(train_loader,model,criterion,dropout,optimizer,scaler,device,settings['max_grad_norm'],True)
                    val_stats=execute_epoch(val_loader,model,criterion,dropout,optimizer,scaler,device,settings['max_grad_norm'],False)
                    if train_stats['observations']!=len(train) or val_stats['observations']!=len(val):raise RuntimeError('Full epoch did not traverse complete cohorts')
                    if not train_stats['updates'] or val_stats['common_eligible']==0:
                        manifest['status']='stopped_no_eligible_updates_or_common_validation'
                        _record_epoch(output,{'epoch':epoch,'train':train_stats,'val':val_stats,'status':manifest['status']})
                        break
                    mae=val_stats['common_mae_kt'];improved=progress['best_val_mae'] is None or mae<progress['best_val_mae']
                    scheduler.step(mae)
                    progress.update(epoch=epoch,optimizer_updates=progress['optimizer_updates']+train_stats['updates'],bad_epochs=0 if improved else progress['bad_epochs']+1)
                    if improved:progress.update(best_val_mae=mae,best_epoch=epoch)
                    record={'epoch':epoch,'train':train_stats,'val':val_stats,'learning_rates':{g['name']:g['lr'] for g in optimizer.param_groups},
                            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                            'duration_seconds':train_stats['timing']['wall_seconds']+val_stats['timing']['wall_seconds'],
                            'progress':{k:v for k,v in progress.items() if k!='last_epoch_record'},'selection_metric':'common_mae_kt','runtime_session':runtime_record}
                    progress['last_epoch_record']=record
                    retain_epoch_checkpoint(output,model,optimizer,scheduler,scaler,progress,provenance,improved,preserve_backup=recovering)
                    recovering=False
                    _record_epoch(output,record)
                    manifest['progress']=record['progress'];write_json(manifest_path,manifest)
                    if tracker is not None:
                        metrics={'train_coverage':train_stats['coverage'],'val_coverage':val_stats['coverage'],'val_common_mae_kt':mae,'epoch_seconds':record['duration_seconds']}
                        for label,values in [('train',train_stats),('val',val_stats)]:
                            for field in ('mae_kt','extreme_mae_kt','extreme_bias_kt','common_extreme_mae_kt','ordinal_accuracy'):
                                if values[field] is not None:metrics[f'{label}_{field}']=values[field]
                            metrics.update({f'{label}_{k}_loss':v for k,v in values['loss'].items() if v is not None})
                        tracker.log_metrics(metrics,step=epoch)
                    print(f'{experiment} epoch {epoch}/{budget}: common val MAE {mae:.3f} kt, coverage {val_stats["coverage"]:.3f}, extreme MAE {val_stats["extreme_mae_kt"]}, wall {record["duration_seconds"]:.1f}s',flush=True)
                    if progress['bad_epochs']>=settings['early_stopping_patience']:
                        manifest['status']='early_stopped';break
        if manifest['status']=='running':manifest['status']='complete'
        manifest['progress']={k:v for k,v in progress.items() if k!='last_epoch_record'};write_json(manifest_path,manifest)
    finally:
        del train_loader,val_loader
        train.close();val.close()
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',required=True,choices=('E2','E0','E1'));p.add_argument('--output',required=True);p.add_argument('--pilot-report',required=True);p.add_argument('--weights');p.add_argument('--resume');p.add_argument('--mlflow',action='store_true');p.add_argument('--extend-to',type=int);p.add_argument('--approve-extension',action='store_true');p.add_argument('--device',default='auto',choices=('auto','cuda','cpu'));p.add_argument('--comparable-batch-size',type=int,choices=(16,32,64));p.add_argument('--full-train',action='store_true',required=True,help='Explicit full training authorization');a=p.parse_args()
    run_full(a.experiment,a.output,a.pilot_report,weights_path=a.weights,resume=a.resume,mlflow=a.mlflow,extend_to=a.extend_to,approve_extension=a.approve_extension,device_name=a.device,comparable_batch_size=a.comparable_batch_size)
