"""Bounded retention for new Phase 3C runs only."""
from pathlib import Path
import json
import uuid
import torch
from .checkpoint import save_checkpoint


def write_best_weights(output,model,progress,provenance):
    path=Path(output)/'best_weights.pt'
    tmp=path.with_suffix('.tmp')
    torch.save({'model':model.state_dict(),'provenance':provenance,'epoch':progress['best_epoch'],
                'selection_metric':'common_mae_kt','value':progress['best_val_mae']},tmp)
    tmp.replace(path)


def retain_epoch_checkpoint(output,model,optimizer,scheduler,scaler,progress,provenance,improved,*,preserve_backup=False):
    output=Path(output)
    latest=output/'latest.pt'
    backup=output/'backup.pt'
    staging=output/f'epoch_{progress["epoch"]:04d}_{uuid.uuid4().hex}_staging.pt'
    # All callers must use a newly created, manifest-validated Phase 3C directory.
    if provenance.get('phase')!='3C':
        raise ValueError('Retention is restricted to Phase 3C checkpoint provenance')
    manifest=json.loads((output/'run_manifest.json').read_text())
    if manifest.get('mode')!='full' or manifest.get('provenance')!=provenance:
        raise ValueError('Retention requires a matching Phase 3C full-run manifest')
    save_checkpoint(staging,model,optimizer,scheduler,scaler,progress,provenance,'full')
    if latest.exists() and not preserve_backup:
        latest.replace(backup)
    staging.replace(latest)
    if improved:
        write_best_weights(output,model,{**progress,'best_epoch':progress['epoch']},provenance)
    # Clean interrupted staging files only after publishing a valid latest
    # checkpoint in the manifest-validated new Phase 3C run directory.
    for abandoned in output.glob('epoch_*_staging.pt'):
        abandoned.unlink()
    return latest
