"""Configuration-driven Phase 3 training, defaulting to a bounded real-data smoke run."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.tcir_dataset import TCIRDataset
from src.data.quality_policy import observed_quality
from src.models.ordinal import category_probabilities, decode_ordinal, ordinal_targets
from .experiment import load_experiment, read_artifacts, build_components, smoke_rows
from .checkpoint import save_checkpoint, restore_checkpoint


def choose_device(requested="auto"):
    device="cuda" if requested=="auto" and torch.cuda.is_available() else "cpu" if requested=="auto" else requested
    if device not in ("cpu","cuda") or (device=="cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested device unavailable")
    return torch.device(device)


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(dataset, batch_size, workers, shuffle, seed, device):
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=batch_size,num_workers=workers,shuffle=shuffle,generator=generator,
                      pin_memory=device.type=="cuda",drop_last=False)


def train_or_evaluate_batch(batch, model, criterion, dropout, optimizer, scaler, device, max_grad_norm, training, *, optimized=False, diagnostics=True):
    images,target,mask,_quality=batch
    if optimized:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        target = target.to(device, non_blocking=True)
        mask = mask.to(device, dtype=torch.bool, non_blocking=True, memory_format=torch.channels_last)
    else:
        images,target,mask=images.to(device),target.to(device),mask.to(device)
    images,observed,_,_,eligible=observed_quality(images,mask)
    original_count=len(images)
    # The common primary-experiment cohort is eligible under E0 (IR1/WV/VIS).
    common=observed[:,:3].flatten(1).any(dim=1)
    count=int(eligible.sum())
    record={"observations":original_count,"eligible":count,"excluded_all_invalid":original_count-count,
            "updated":False,"nonfinite_gradient":False,"loss":None,"absolute_error_sum":0.,"ordinal_correct":0,
            "synthetic_masked_pixels":0,"output_shapes":None,
            "common_eligible":int(common.sum()),"common_absolute_error_sum":0.,
            "extreme_count":0,"extreme_absolute_error_sum":0.,"extreme_signed_error_sum":0.,
            "common_extreme_count":0,"common_extreme_absolute_error_sum":0.,"regression_category_correct":0}
    if not count:
        return record  # no CNN, loss, gradients or optimizer step for whole-invalid batches
    images,target,observed=images[eligible],target[eligible],observed[eligible]
    if not torch.isfinite(target).all() or (target<0).any():
        raise ValueError("Invalid TCIR training target")
    if training:
        images,effective,quality=dropout(images,observed)
        record["synthetic_masked_pixels"]=int((quality["observed_mask"] & ~effective).sum())
        optimizer.zero_grad(set_to_none=True)
    else:
        effective=observed
    if optimized:
        images = images.contiguous(memory_format=torch.channels_last)
        effective = effective.contiguous(memory_format=torch.channels_last)
    with torch.set_grad_enabled(training):
        with torch.amp.autocast(device_type=device.type,enabled=scaler.is_enabled()):
            outputs=model(images,effective)
        # Loss scaling, ordinal BCE and consistency are explicitly evaluated in float32.
        with torch.amp.autocast(device_type=device.type,enabled=False):
            loss=criterion(outputs,target)
    if loss is None or not all(torch.isfinite(value) for value in loss.values()):
        raise RuntimeError("Unexpected missing or nonfinite loss for eligible observations")
    if training:
        scaler.scale(loss["total"]).backward()
        scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),max_grad_norm)
        finite=bool(torch.isfinite(norm))
        record["gradient_norm"]=float(norm) if finite else None
        record["nonfinite_gradient"]=not finite
        if scaler.is_enabled():
            # GradScaler skips inf/NaN gradients detected by unscale; avoid step if the norm alone overflowed.
            if finite:
                scaler.step(optimizer)
            scaler.update()
        elif finite:
            optimizer.step()
        record["updated"]=finite
        optimizer.zero_grad(set_to_none=True)
    signed = outputs["vmax"].detach().float() - target.float()
    absolute = signed.abs()
    common_selected = common[eligible]
    extreme = target >= 90
    common_extreme = common_selected & extreme
    true_category = ordinal_targets(target).sum(1)
    regression_category = ordinal_targets(outputs["vmax"].detach()).sum(1)
    logits = outputs["ordinal_logits"]
    ordinal_correct = (decode_ordinal(logits.detach()) == true_category).sum() if logits is not None else target.new_zeros(())
    # One host transfer for scalar metrics rather than synchronizing separately for each loss.
    loss_keys = list(loss)
    metrics = [absolute.sum(), absolute[common_selected].sum(), extreme.sum(), absolute[extreme].sum(),
               signed[extreme].sum(), common_extreme.sum(), absolute[common_extreme].sum(),
               (regression_category==true_category).sum(), ordinal_correct]
    packed = torch.stack([value.detach().float() for value in loss.values()] + [value.float() for value in metrics]).cpu().tolist()
    record["loss"] = dict(zip(loss_keys,packed[:len(loss_keys)]))
    names = ("absolute_error_sum","common_absolute_error_sum","extreme_count","extreme_absolute_error_sum",
             "extreme_signed_error_sum","common_extreme_count","common_extreme_absolute_error_sum","regression_category_correct","ordinal_correct")
    record.update(zip(names,packed[len(loss_keys):]))
    if logits is not None and diagnostics:
        record["probability_sum_example"] = float(category_probabilities(logits[0].detach()).sum())
    if not training and optimized:
        record["regression_confusion"] = torch.bincount((true_category.long()*8+regression_category.long()),minlength=64).reshape(8,8).cpu().tolist()
        if logits is not None:
            record["ordinal_confusion"] = torch.bincount((true_category.long()*8+decode_ordinal(logits.detach())),minlength=64).reshape(8,8).cpu().tolist()
    if not diagnostics:
        return record
    record["output_shapes"]={"input":list(images.shape),"vmax":list(outputs["vmax"].shape),
        "ordinal_logits":None if logits is None else list(logits.shape),"embedding":list(outputs["embedding"].shape),
        "gating_weights":list(outputs["gating_weights"].shape),"local_map":outputs["intermediate_shape"]}
    record["gating_example"]=outputs["gating_weights"][0].detach().cpu().tolist()
    record["valid_fraction_example"]=outputs["valid_fraction"][0].detach().cpu().tolist()
    return record


def run_epoch(loader, model, criterion, dropout, optimizer, scaler, device, max_grad_norm, training, smoke=False):
    model.train(training);dropout.train(training)
    totals={"observations":0,"eligible":0,"excluded_all_invalid":0,"empty_batches":0,"updates":0,"nonfinite_gradient_batches":0,
            "synthetic_masked_pixels":0,"absolute_error_sum":0.,"ordinal_correct":0,
            "common_eligible":0,"common_absolute_error_sum":0.}
    sums={key:0. for key in ("total","regression","ordinal","consistency")}
    records=[]
    for batch_number,batch in enumerate(loader,1):
        record=train_or_evaluate_batch(batch,model,criterion,dropout,optimizer,scaler,device,max_grad_norm,training)
        for key in ("observations","eligible","excluded_all_invalid","synthetic_masked_pixels","absolute_error_sum","ordinal_correct","common_eligible","common_absolute_error_sum"):
            totals[key]+=record[key]
        totals["empty_batches"]+=int(record["eligible"]==0)
        totals["updates"]+=int(record["updated"])
        totals["nonfinite_gradient_batches"]+=int(record["nonfinite_gradient"])
        if record["loss"] is not None:
            for key,value in record["loss"].items():sums[key]+=value*record["eligible"]
        if smoke:
            records.append(record)
        if smoke or batch_number%100==0:
            print(f"{'train' if training else 'val'} batch {batch_number}: {record['eligible']}/{record['observations']} eligible, losses={record['loss']}",flush=True)
    n=totals["eligible"]
    return {**totals,"coverage":n/totals["observations"] if totals["observations"] else 0.,
            "mae_kt":totals["absolute_error_sum"]/n if n else None,
            "common_coverage":totals["common_eligible"]/totals["observations"] if totals["observations"] else 0.,
            "common_mae_kt":totals["common_absolute_error_sum"]/totals["common_eligible"] if totals["common_eligible"] else None,
            "ordinal_accuracy":totals["ordinal_correct"]/n if n and model.ordinal is not None else None,
            "loss":{key:value/n if n else None for key,value in sums.items()},"smoke_batches":records}


def write_json(path,value):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    temporary.replace(path)


@contextlib.contextmanager
def local_tracking(enabled,output,name):
    if not enabled:
        yield None;return
    try:
        import mlflow
    except ImportError:
        print("MLflow unavailable; JSON metrics remain enabled",flush=True)
        yield None;return
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE","true")
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY","false")
    mlflow.set_tracking_uri((output.parent/"mlruns").resolve().as_uri())
    mlflow.set_experiment("CYCLOVUE Phase 3")
    with mlflow.start_run(run_name=f"{name}-{output.name}"):
        yield mlflow


def run(experiment, output, *, full_train=False, device_name="auto", resume=None, batch_size=None, workers=None, mlflow=False):
    if full_train:
        raise ValueError("Full Phase 3C training requires the optimized runner with a measured --pilot-report")
    config=load_experiment(experiment)
    settings=config["training"]
    if batch_size is not None:settings["batch_size"]=batch_size
    if workers is not None:settings["num_workers"]=workers
    if settings["batch_size"]<1 or settings["num_workers"]<0:
        raise ValueError("Invalid batch size/workers")
    mode="full" if full_train else "smoke"
    device=choose_device(device_name)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    seed_all(settings["seed"])
    cfg,index,stats,weights,quality,provenance=read_artifacts()
    provenance["config"]=config
    # Exact same original training/validation cohort keys; no IBTrACS table is supplied to the dataset.
    if full_train:
        train_rows=index[index.split.eq("train")]
        val_rows=index[index.split.eq("val")]
    else:
        train_rows,val_rows=smoke_rows(index,quality,settings["smoke_train_frames"],settings["smoke_val_frames"])
    train=TCIRDataset("train",train_rows,stats,cfg,input_mode=config["input_mode"],return_quality=True)
    val=TCIRDataset("val",val_rows,stats,cfg,input_mode=config["input_mode"],return_quality=True)
    model,criterion,dropout,probabilities=build_components(config,weights)
    model=model.to(device);criterion=criterion.to(device);dropout=dropout.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings["learning_rate"],weight_decay=settings["weight_decay"])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=settings["lr_factor"],patience=settings["lr_patience"])
    scaler=torch.amp.GradScaler("cuda",enabled=settings["amp"] and device.type=="cuda",init_scale=1024.)
    progress={"epoch":0,"best_val_mae":None,"bad_epochs":0,"optimizer_updates":0}
    output=Path(output)
    if resume:
        if Path(resume).resolve().parent != output.resolve() or not (output/"run_manifest.json").exists():
            raise ValueError("Resume into the original run directory with its manifest")
        progress=restore_checkpoint(resume,model,optimizer,scheduler,scaler,provenance,mode)
    # A fresh run never overwrites old artifacts; a resume may continue a matching run directory.
    manifest_path=output/"run_manifest.json"
    if output.exists() and not resume:
        raise FileExistsError("Use an unused output run directory")
    if output.exists() and resume and manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if previous["provenance"]!=provenance or previous["mode"]!=mode:
            raise ValueError("Run output provenance differs")
        if any(int(path.stem.split("_")[-1]) > progress["epoch"] for path in output.glob("epoch_*.json")):
            raise ValueError("Resume from the latest checkpoint, not an earlier completed epoch")
    output.mkdir(parents=True,exist_ok=True)
    memory=None
    if device.type=="cuda":
        free,total=torch.cuda.mem_get_info();memory={"free_bytes":free,"total_bytes":total}
    manifest={"experiment":experiment,"mode":mode,"provenance":provenance,"device":str(device),"amp_enabled":scaler.is_enabled(),
              "hardware":{"python":platform.python_version(),"torch":torch.__version__,"platform":platform.platform(),
                          "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,"gpu_memory_at_start":memory},
              "parameter_count":sum(p.numel() for p in model.parameters()),"embedding_dim":model.embedding_dim,
              "synthetic_complete_dropout_probabilities":probabilities,"train_frames":len(train),"val_frames":len(val),
              "training_source_mode":cfg.data_mode,"quality_policy":"skip all-invalid selected channels; no loss or model forward; maintain coverage",
              "smoke_source_rows":None if full_train else {"train":train_rows[["source_file","source_row_idx","ID"]].to_dict("records"),"val":val_rows[["source_file","source_row_idx","ID"]].to_dict("records")},
              "status":"running"}
    write_json(manifest_path,manifest)
    # Resume a smoke checkpoint for one additional bounded epoch, never the full budget.
    end_epoch=settings["epochs"] if full_train else progress["epoch"]+1
    if full_train and progress["bad_epochs"] >= settings["early_stopping_patience"]:
        end_epoch=progress["epoch"]
        manifest["status"]="early_stopped"
    try:
        with local_tracking(mlflow,output,experiment) as tracker:
            if tracker is not None:tracker.log_params({"experiment":experiment,"mode":mode,"index_sha256":provenance["index_sha256"],"normalization_sha256":provenance["normalization_sha256"]})
            for epoch in range(progress["epoch"]+1,end_epoch+1):
                if device.type=="cuda":torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                started=time.perf_counter()
                first=model.regression.weight.detach().clone()
                train_loader=make_loader(train,settings["batch_size"],settings["num_workers"],full_train and settings["shuffle_train"],settings["seed"]+epoch,device)
                val_loader=make_loader(val,settings["batch_size"],settings["num_workers"],False,settings["seed"]+epoch+10000,device)
                train_stats=run_epoch(train_loader,model,criterion,dropout,optimizer,scaler,device,settings["max_grad_norm"],True,not full_train)
                val_stats=run_epoch(val_loader,model,criterion,dropout,optimizer,scaler,device,settings["max_grad_norm"],False,not full_train)
                if device.type=="cuda":torch.cuda.synchronize()
                mae=val_stats["mae_kt"]
                improved=mae is not None and (progress["best_val_mae"] is None or mae<progress["best_val_mae"])
                if mae is not None:
                    scheduler.step(mae)
                    progress["bad_epochs"]=0 if improved else progress["bad_epochs"]+1
                    if improved:progress["best_val_mae"]=mae
                progress["epoch"]=epoch;progress["optimizer_updates"]+=train_stats["updates"]
                record={"epoch":epoch,"train":train_stats,"val":val_stats,"learning_rate":optimizer.param_groups[0]["lr"],
                        "regression_head_changed":not torch.equal(first,model.regression.weight.detach()),"wall_seconds":time.perf_counter()-started,
                        "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else None,
                        "gpu_peak_reserved_bytes":torch.cuda.max_memory_reserved() if device.type=="cuda" else None,
                        "progress":dict(progress),"selection_metric":"validation MAE on eligible frames; coverage separate"}
                checkpoint=output/f"checkpoint_epoch_{epoch:04d}.pt"
                if (output/f"epoch_{epoch:04d}.json").exists():raise FileExistsError("Epoch report already exists")
                save_checkpoint(checkpoint,model,optimizer,scheduler,scaler,progress,provenance,mode)
                write_json(output/f"epoch_{epoch:04d}.json",record)
                if improved:write_json(output/"best_checkpoint.json",{"epoch":epoch,"file":checkpoint.name,"val_mae_kt":mae,"mode":mode})
                if tracker is not None:
                    values={"train_coverage":train_stats["coverage"],"val_coverage":val_stats["coverage"],"learning_rate":record["learning_rate"],"train_common_coverage":train_stats["common_coverage"],"val_common_coverage":val_stats["common_coverage"]}
                    for label,stat in (("train",train_stats),("val",val_stats)):
                        if stat["mae_kt"] is not None:values[f"{label}_mae_kt"]=stat["mae_kt"]
                        if stat["common_mae_kt"] is not None:values[f"{label}_common_mae_kt"]=stat["common_mae_kt"]
                        values.update({f"{label}_{key}_loss":value for key,value in stat["loss"].items() if value is not None})
                    tracker.log_metrics(values,step=epoch)
                print(f"{experiment} {mode} epoch {epoch}: train coverage={train_stats['coverage']:.3f}, val coverage={val_stats['coverage']:.3f}, updates={train_stats['updates']}",flush=True)
                if not full_train:
                    if train_stats["updates"]==0 or not record["regression_head_changed"] or mae is None:
                        raise RuntimeError("Smoke failed to update parameters or produced no eligible validation metric")
                    break
                if mae is None or train_stats["eligible"]==0:
                    manifest["status"]="stopped_no_eligible_observations";break
                if progress["bad_epochs"]>=settings["early_stopping_patience"]:
                    manifest["status"]="early_stopped";break
        if manifest["status"]=="running":manifest["status"]="smoke_complete" if not full_train else "complete"
        manifest["progress"]=progress
        write_json(manifest_path,manifest)
    finally:
        train.close();val.close()
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",required=True,choices=["E0","E1","E2"])
    parser.add_argument("--output",required=True)
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--batch-size",type=int)
    parser.add_argument("--workers",type=int)
    parser.add_argument("--resume")
    parser.add_argument("--mlflow",action="store_true")
    parser.add_argument("--full-train",action="store_true",help="Explicit Phase 3C authorization; default is bounded smoke only")
    parser.add_argument("--pilot-report",help="Measured Phase 3C pilot report for full mode")
    parser.add_argument("--weights",help="Verified official ImageNet file")
    parser.add_argument("--extend-to",type=int)
    parser.add_argument("--approve-extension",action="store_true")
    args=parser.parse_args()
    if args.full_train:
        if args.pilot_report is None or args.batch_size is not None or args.workers is not None:
            parser.error("Full mode requires --pilot-report and uses the measured batch/worker settings")
        from .phase3c_train import run_full
        run_full(args.experiment,args.output,args.pilot_report,weights_path=args.weights,resume=args.resume,mlflow=args.mlflow,
                 extend_to=args.extend_to,approve_extension=args.approve_extension,device_name=args.device)
    else:
        run(args.experiment,args.output,device_name=args.device,resume=args.resume,batch_size=args.batch_size,workers=args.workers,mlflow=args.mlflow)


if __name__=="__main__":main()
