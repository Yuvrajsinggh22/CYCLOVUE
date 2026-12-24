"""Safe resumable, epoch-boundary Phase 3 checkpoints."""
import random
from pathlib import Path

import torch


def save_checkpoint(path, model, optimizer, scheduler, scaler, progress, provenance, mode):
    path=Path(path)
    if path.exists():
        raise FileExistsError(f"Checkpoint already exists: {path.name}")
    tmp=path.with_suffix(".tmp")
    state={"format_version":1,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
           "scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"amp_enabled":scaler.is_enabled(),
           "progress":progress,"provenance":provenance,"mode":mode,
           "rng":{"python":random.getstate(),"torch":torch.get_rng_state(),
                  "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
    torch.save(state,tmp)
    tmp.replace(path)


def restore_checkpoint(path, model, optimizer, scheduler, scaler, provenance, mode):
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["format_version"]!=1 or state["mode"]!=mode or state["provenance"]!=provenance or state["amp_enabled"]!=scaler.is_enabled():
        raise ValueError("Checkpoint provenance, mode or precision differs; smoke weights cannot resume full training")
    model.load_state_dict(state["model"],strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["rng"]["python"])
    torch.set_rng_state(state["rng"]["torch"])
    if state["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return state["progress"]
