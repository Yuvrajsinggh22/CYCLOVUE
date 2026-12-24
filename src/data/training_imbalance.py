"""Training-only label imbalance and sampled satellite missingness analysis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.models.classifier import vmax_to_category
from .channels import CHANNEL_NAMES
from .normalization_v2 import file_hash

CATEGORIES = [vmax_to_category(value) for value in (0, 17, 28, 34, 48, 64, 90, 120)]
BIN_EDGES = [0, 34, 64, 90, 120, float("inf")]
BIN_LABELS = ["<34", "34–<64", "64–<90", "90–<120", ">=120"]


def candidate_weights(counts, exponent):
    counts = np.asarray(counts, dtype=float)
    populated = counts > 0
    weights = np.zeros_like(counts)
    weights[populated] = counts[populated] ** (-exponent)
    weights /= (counts*weights).sum()/counts.sum()
    return weights.tolist()


def analyze(index_path=None, stats_path=None, output_dir=None):
    cfg = load_config()
    index_path = Path(index_path or cfg.metadata_dir/"tcir_merged_index_v2.csv")
    stats_path = Path(stats_path or cfg.metadata_dir/"normalization_stats_v2_4ch.json")
    output = Path(output_dir or cfg.metadata_dir/"training_imbalance_v1")
    if output.exists():
        raise FileExistsError("Training imbalance version already exists")
    index = pd.read_csv(index_path)
    if index.groupby("ID").split.nunique().gt(1).any() or index.duplicated(["source_file", "source_row_idx"]).any():
        raise ValueError("Storm-disjoint unique index required")
    train = index[index.split.eq("train")].copy()
    if train.empty or not np.isfinite(train.Vmax).all() or not train.Vmax.gt(0).all():
        raise ValueError("Training targets must be finite and positive")
    train["category"] = train.Vmax.map(vmax_to_category)
    train["intensity_bin"] = pd.cut(train.Vmax, BIN_EDGES, labels=BIN_LABELS, right=False)
    cats = train.category.value_counts().reindex(CATEGORIES, fill_value=0)
    bins = train.intensity_bin.value_counts().reindex(BIN_LABELS, fill_value=0)
    category_table = pd.DataFrame({"category": CATEGORIES, "frames": cats.to_numpy(),
                                   "storms": train.groupby("category").ID.nunique().reindex(CATEGORIES, fill_value=0).to_numpy(),
                                   "candidate_class_weight": candidate_weights(cats, 1.0)})
    bin_table = pd.DataFrame({"intensity_bin_kt": BIN_LABELS, "frames": bins.to_numpy(),
                              "storms": train.groupby("intensity_bin", observed=True).ID.nunique().reindex(BIN_LABELS, fill_value=0).to_numpy(),
                              "candidate_regression_weight": candidate_weights(bins, 0.5)})
    storms = train.groupby("ID").agg(frames=("Vmax", "size"), min_vmax=("Vmax", "min"), max_vmax=("Vmax", "max")).reset_index()
    stats = json.loads(stats_path.read_text())
    if stats.get("fit_split") != "train" or stats["dataset_index_sha256"] != file_hash(index_path):
        raise ValueError("Normalization sample does not belong to this training index")
    quality_path = stats_path.parent/stats["quality_file"]
    if file_hash(quality_path) != stats["quality_file_sha256"]:
        raise ValueError("Quality sample integrity mismatch")
    quality = pd.read_csv(quality_path)
    keys = ["source_file", "source_row_idx"]
    aligned = quality.merge(train[keys+["ID", "data_set"]], on=keys, how="left", validate="one_to_one", suffixes=("", "_index"), indicator=True)
    if not aligned._merge.eq("both").all() or not aligned.ID.eq(aligned.ID_index).all() or not aligned.split.eq("train").all():
        raise ValueError("Quality sample contains non-training records")
    missingness = []
    for group_type, label, group in [("all", "all", aligned)]+[("basin", b, g) for b,g in aligned.groupby("data_set")]:
        for name in CHANNEL_NAMES:
            prefix = name.lower()
            valid = group[f"{prefix}_valid"]
            missing = group[f"{prefix}_missing"]
            missingness.append(dict(group_type=group_type, group=label, channel=name, sampled_frames=len(group),
                sampled_storms=group.ID.nunique(), valid_pixels=int(valid.sum()), missing_pixels=int(missing.sum()),
                valid_fraction=float(valid.sum()/(valid+missing).sum()), fully_available_frames=int(missing.eq(0).sum()),
                partially_missing_frames=int((valid.gt(0)&missing.gt(0)).sum()), fully_missing_frames=int(valid.eq(0).sum())))
    quality_table = pd.DataFrame(missingness)
    output.mkdir(parents=True)
    for name, table in (("category_weights", category_table), ("intensity_bin_weights", bin_table),
                        ("per_storm", storms), ("channel_missingness", quality_table),
                        ("vmax_distribution", train.Vmax.value_counts().sort_index().rename("frames").reset_index())):
        table.to_csv(output/f"{name}.csv", index=False)
    report = {"version": "training-imbalance-v1", "fit_split": "train", "index_sha256": file_hash(index_path),
              "normalization_sha256": file_hash(stats_path), "training_frames": len(train), "training_storms": int(train.ID.nunique()),
              "vmax_kt": {k: float(v) for k,v in train.Vmax.describe(percentiles=[.1,.25,.5,.75,.9,.95]).items()},
              "storm_frames": {k: float(v) for k,v in storms.frames.describe().items()},
              "weak_frames_lt34": int(train.Vmax.lt(34).sum()), "extreme_frames_ge90": int(train.Vmax.ge(90).sum()),
              "super_frames_ge120": int(train.Vmax.ge(120).sum()),
              "weak_storms": int(train[train.Vmax.lt(34)].ID.nunique()), "extreme_storms": int(train[train.Vmax.ge(90)].ID.nunique()),
              "super_storms": int(train[train.Vmax.ge(120)].ID.nunique()),
              "candidate_category_weights": category_table.to_dict("records"), "candidate_regression_weights": bin_table.to_dict("records"),
              "weight_definition": "inverse frequency for provisional categories, inverse square root frequency for fixed intensity bins; each normalized to sample-weighted mean one; candidates only, not applied",
              "quality_sample_frames": len(quality), "quality_sample_storms": int(quality.ID.nunique()),
              "quality_scope": "sampled train observations from normalization, not a full-image missingness census",
              "channel_missingness": quality_table[quality_table.group_type.eq("all")].to_dict("records")}
    (output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    plot(train, category_table, storms, quality_table, output)
    return report


def plot(train, categories, storms, quality, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.2})
    fig, axes=plt.subplots(1,2,figsize=(11,4.5))
    axes[0].hist(train.Vmax,bins=np.arange(0,201,5),color="#176b87");axes[0].set(xlabel="Vmax (kt)",ylabel="Training frames",title="Wind-speed distribution")
    axes[1].bar(["BD","D","DD","CS","SCS","VSCS","ESCS","SuCS"],categories.frames,color="#176b87");axes[1].set(xlabel="Provisional threshold category",ylabel="Training frames",title="Intensity category support")
    fig.tight_layout();fig.savefig(output/"training_intensity.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));axes[0].hist(storms.frames,bins=30,color="#c86b35");axes[0].set(xlabel="Frames per storm",ylabel="Storms",title="Storm representation")
    data=quality[quality.group_type.eq("all")]; bottom=np.zeros(len(data));
    for column,label,color in (("fully_available_frames","Fully available","#176b87"),("partially_missing_frames","Partially missing","#d6a34f"),("fully_missing_frames","Fully missing","#b65346")):
        values=data[column]/data.sampled_frames*100;axes[1].bar(data.channel,values,bottom=bottom,label=label,color=color);bottom+=values.to_numpy()
    axes[1].set(ylabel="Sampled training frames (%)",title="Raw channel availability");axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/"training_quality.png",dpi=160);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--index");p.add_argument("--stats");p.add_argument("--output-dir");args=p.parse_args();print(json.dumps(analyze(args.index,args.stats,args.output_dir),indent=2))
