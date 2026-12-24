"""Consistent FP32 latency and throughput benchmark on one real TCIR batch."""
import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.inference.engine import InferenceEngine
from src.inference.registry import Registry
from .runner import atomic_csv,atomic_json,hardware


def measure(fn,device,warmup,repeats):
    def sync():
        if device.type=="cuda":
            torch.cuda.synchronize(device)
    for _ in range(warmup):
        fn()
    sync()
    values=[]
    for _ in range(repeats):
        start=time.perf_counter();fn();sync();values.append((time.perf_counter()-start)*1000)
    return {"mean_ms":float(np.mean(values)),"p50_ms":float(np.median(values)),"p95_ms":float(np.percentile(values,95)),"std_ms":float(np.std(values))}


def benchmark(output,batch_size=4,warmup=2,repeats=5):
    if batch_size < 1 or repeats < 1 or warmup < 0:
        raise ValueError("Positive batch and repeat count, nonnegative warmup required")
    output=Path(output);output.mkdir(exist_ok=True,parents=True)
    registry=Registry();cfg=load_config()
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    with h5py.File(cfg.active_tcir_paths()["all_2017"],"r") as h:
        start=time.perf_counter();raw=h["matrix"][:batch_size];data_ms=(time.perf_counter()-start)*1000
    results=[]
    try:
        import psutil
        process=psutil.Process()
    except ImportError:
        process=None
    for device in (["cpu","cuda"] if torch.cuda.is_available() else ["cpu"]):
        engine=InferenceEngine(registry,device)
        for mid,spec in registry.models.items():
            if device=="cuda":
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            rss_before=process.memory_info().rss if process else None
            start=time.perf_counter();model=engine.model(mid)
            if device=="cuda":torch.cuda.synchronize()
            load_ms=(time.perf_counter()-start)*1000
            rss_after=process.memory_info().rss if process else None
            for n in dict.fromkeys((1,batch_size)):
                print(f"Benchmark {mid} {device} batch={n}: warmup={warmup}, repeats={repeats}", flush=True)
                frames=raw[:n]
                def preprocess():return torch.stack([engine.preprocessor.prepare(frame)[0] for frame in frames])
                tensor=preprocess().to(engine.device)
                with torch.inference_mode():
                    if device=="cuda":torch.cuda.reset_peak_memory_stats()
                    forward=measure(lambda:model(tensor),engine.device,warmup,repeats)
                    gpu_peak=torch.cuda.max_memory_allocated() if device=="cuda" else None
                    prep=measure(preprocess,torch.device("cpu"),warmup,repeats)
                    end=measure(lambda:engine.predict(mid,frames),engine.device,warmup,repeats)
                results.append(dict(model_id=mid,device=device,batch_size=n,warmup=warmup,repeats=repeats,
                    parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    weight_bytes=spec.weights.stat().st_size,model_load_ms=load_ms,
                    **{f"forward_{k}":v for k,v in forward.items()},**{f"preprocess_{k}":v for k,v in prep.items()},
                    **{f"end_to_end_{k}":v for k,v in end.items()},throughput_frames_sec=n/(forward["mean_ms"]/1000),
                    cuda_peak_allocated_bytes=gpu_peak,process_rss_before_load_bytes=rss_before,process_rss_after_load_bytes=rss_after))
            print(f"Completed {mid} {device}", flush=True)
            # One model resident per benchmark to make peak allocations comparable.
            del engine._models[mid],model,tensor
            if device=="cuda":torch.cuda.empty_cache()
    atomic_csv(output/"efficiency_benchmarks.csv",pd.DataFrame(results))
    atomic_json(output/"efficiency_manifest.json",dict(hardware=hardware(),cpu_threads=torch.get_num_threads(),warmup=warmup,repeats=repeats,
        data_loading={"source":"all_2017","start_row":0,"frames":batch_size,"single_read_batch_ms":data_ms},
        settings="FP32, eval/inference mode, TF32 disabled, warm-up per timing, CUDA synchronized; forward uses resident tensors, end-to-end includes raw preprocessing + transfer + inference + structured output, excludes HDF5. GPU peak allocated includes resident model and input; CPU peak not measured; optional process RSS before/after loading includes interpreter, libraries and allocator caches."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True);p.add_argument("--batch-size",type=int,default=4);p.add_argument("--repeats",type=int,default=5);p.add_argument("--warmup",type=int,default=2);a=p.parse_args();benchmark(a.output,a.batch_size,a.warmup,a.repeats)
