"""Render traceable real satellite examples for representative failures."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.inference.cli import read_observation


def render(output):
    output=Path(output);folder=output/"failure_images";folder.mkdir(exist_ok=True)
    rows=pd.read_csv(output/"failure_cases.csv")
    selected=rows.groupby(["model_id","failure_type"],sort=False).head(1)
    for row in selected.drop_duplicates(["source_file","source_row_idx"]).itertuples():
        raw=read_observation(row.source_file,int(row.source_row_idx));fig,axes=plt.subplots(1,3,figsize=(10,3.8))
        for ax,c,name,unit,cmap in zip(axes,range(3),("IR1","WV","VIS"),("K","K","reflectance"),("inferno","viridis","gray")):
            channel=raw[...,c].copy();channel[~np.isfinite(channel)]=np.nan
            image=ax.imshow(channel,cmap=cmap);ax.set_title(f"{name} ({unit})");ax.axis("off");fig.colorbar(image,ax=ax,shrink=.72)
        fig.suptitle(f"{row.storm_id} | {row.timestamp_utc} UTC | actual {row.actual_vmax:g} kt\n{row.model_id}: {row.predicted_vmax:.2f} kt · {row.failure_type.replace('_',' ')}")
        fig.tight_layout();fig.savefig(folder/f"{row.source_file}_{row.source_row_idx}.png",dpi=150);plt.close(fig)
    return len(list(folder.glob("*.png")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True);a=p.parse_args();print(render(a.output))
