"""Small representative mounted-source and DataLoader timing checks."""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import h5py
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from .normalization_v2 import sample_runs, file_hash
from .tcir_dataset import TCIRDataset


def benchmark(output=None, stats_path=None, batch_size=8, *, index_path=None, cfg=None):
    cfg = cfg or load_config()
    if batch_size < 1:
        raise ValueError("Positive batch size required")
    stats_path = Path(stats_path or cfg.metadata_dir/"normalization_stats_v2_4ch.json")
    stats = json.loads(stats_path.read_text())
    index_path = Path(index_path or cfg.metadata_dir/"tcir_merged_index_v2.csv")
    sample_path = stats_path.parent/stats["sample_file"]
    if stats.get("fit_split") != "train" or stats["dataset_index_sha256"] != file_hash(index_path) or stats["sample_file_sha256"] != file_hash(sample_path):
        raise ValueError("Invalid normalization sample or index provenance")
    sample = pd.read_csv(sample_path)
    cfg = replace(cfg, index_file=index_path, normalization_stats_file=stats_path)
    output = Path(output or cfg.metadata_dir/"phase3a_loading_benchmark_v1.json")
    if output.exists():
        raise FileExistsError("Benchmark version already exists")
    timings = []
    for source in sample.source_file.unique():
        runs = [rows for _,rows in sample_runs(sample[sample.source_file.eq(source)],batch_size)]
        rows = max(runs,key=len)
        positions = rows.source_row_idx.to_numpy(dtype=int)
        with h5py.File(cfg.active_tcir_paths()[source],"r") as handle:
            matrix=handle["matrix"]
            t=time.perf_counter(); raw=matrix[positions[0]:positions[-1]+1]; contiguous=time.perf_counter()-t
            t=time.perf_counter(); individual=[matrix[i] for i in positions]; per_row=time.perf_counter()-t
        assert len(raw)==len(individual)==len(rows)
        ds=TCIRDataset("train",index_df=rows,normalization_stats=stats,config=cfg,input_mode="ir1_wv_vis_pmw",return_quality=True)
        try:
            loader=DataLoader(ds,batch_size=len(rows),num_workers=0,shuffle=False)
            t=time.perf_counter();images,targets,masks,quality=next(iter(loader));loader_seconds=time.perf_counter()-t
            assert tuple(images.shape)==(len(rows),4,201,201) and masks.shape==images.shape
            assert torch.isfinite(images).all() and torch.isfinite(targets).all()
            assert torch.all(images[masks.eq(0)]==0)
            assert torch.equal(quality["available"], masks.bool().any(dim=(2,3)))
            timings.append({"source":source,"source_row_indices":positions.tolist(),"frames":len(rows),
                            "contiguous_read_seconds":contiguous,"individual_repeated_read_seconds":per_row,
                            "dataloader_seconds":loader_seconds,"shape":list(images.shape), "valid_fraction":quality["valid_fraction"].mean(0).tolist()})
        finally:
            ds.close()
    result={"version":"phase3a-loading-v1","data_mode":cfg.data_mode,"num_workers":0,"note":"Small reads follow normalization, so mount cache may be warm. Not a cold-drive throughput guarantee.","measurements":timings}
    with output.open("x",encoding="utf-8") as handle:json.dump(result,handle,indent=2)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output");p.add_argument("--stats");p.add_argument("--index");p.add_argument("--batch-size",type=int,default=8);a=p.parse_args();print(json.dumps(benchmark(a.output,a.stats,a.batch_size,index_path=a.index),indent=2))
