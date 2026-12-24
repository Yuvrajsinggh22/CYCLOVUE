"""Configuration and immutable Phase 3 data provenance."""
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from src.config import PROJECT_ROOT, load_config
from src.data.channels import INPUT_MODES, CHANNEL_NAMES
from src.data.normalization_v2 import file_hash
from src.data.quality_policy import ModalityDropout
from src.models.multimodal import CycloneModel
from src.models.multitask_loss import MultiTaskLoss
from src.models.ordinal import CATEGORY_NAMES


def load_experiment(name):
    if name not in ("E0","E1","E2"):
        raise ValueError("Only E0, E1 and E2 are primary experiments")
    path=PROJECT_ROOT/"configs/phase3"/f"{name}.yaml"
    config=yaml.safe_load(path.read_text())
    if config["experiment"]!=name or config["input_mode"] not in INPUT_MODES:
        raise ValueError("Experiment identity or channel selection mismatch")
    if bool(config["model"]["ordinal"]) != bool(config["loss"]["ordinal_weight"] or config["loss"]["consistency_weight"]):
        raise ValueError("Model ordinal head and loss configuration disagree")
    return config


def read_artifacts(cfg=None):
    cfg=cfg or load_config()
    root=cfg.metadata_dir
    index_path=root/"tcir_merged_index_v2.csv"
    stats_path=root/"normalization_stats_v2_4ch.json"
    weights_path=root/"training_imbalance_v1/summary.json"
    alignment_path=root/"tcir_ibtracs_aligned_v1.csv"
    alignment_manifest=root/"tcir_ibtracs_aligned_v1_manifest.json"
    stats=json.loads(stats_path.read_text())
    weights=json.loads(weights_path.read_text(encoding="utf-8"))
    alignment=json.loads(alignment_manifest.read_text())
    index_hash=file_hash(index_path)
    stats_hash=file_hash(stats_path)
    if stats["fit_split"]!="train" or stats["dataset_index_sha256"]!=index_hash or stats["selected_channels"]!=[0,1,2,3]:
        raise ValueError("Four-channel stats must match the corrected training index")
    if weights["fit_split"]!="train" or weights["index_sha256"]!=index_hash or weights["normalization_sha256"]!=stats_hash:
        raise ValueError("Imbalance artifact belongs to a different fitting cohort")
    if alignment["tcir_index_sha256"]!=index_hash or alignment["outputs"][alignment_path.name]!=file_hash(alignment_path):
        raise ValueError("Offline IBTrACS alignment provenance mismatch")
    quality_path=root/stats["quality_file"]
    if file_hash(quality_path)!=stats["quality_file_sha256"]:
        raise ValueError("Training missingness provenance mismatch")
    index=pd.read_csv(index_path)
    if index.groupby("ID").split.nunique().gt(1).any() or index.duplicated(["source_file","source_row_idx"]).any():
        raise ValueError("Storm-disjoint unique source index required")
    if int(index.split.eq("train").sum()) != weights["training_frames"]:
        raise ValueError("Training count differs from weight provenance")
    cfg=replace(cfg,index_file=index_path,normalization_stats_file=stats_path)
    provenance={"index_sha256":index_hash,"normalization_sha256":stats_hash,"imbalance_sha256":file_hash(weights_path),
                "alignment_sha256":alignment["outputs"][alignment_path.name],"quality_sha256":stats["quality_file_sha256"],
                "split_counts":index.split.value_counts().to_dict(),"initialization":"fresh torchvision EfficientNet-B0 weights=None; seed fixed; no historical checkpoint"}
    return cfg,index,stats,weights,pd.read_csv(quality_path),provenance


def build_components(config, weights, backbone_state=None):
    channels=INPUT_MODES[config["input_mode"]]
    model=CycloneModel(channels=len(channels),backbone_state=backbone_state,**config["model"])
    loss_options=dict(config["loss"])
    intensity=loss_options.pop("intensity_weighted")
    category=loss_options.pop("class_weighted")
    expected_bins=["<34","34–<64","64–<90","90–<120",">=120"]
    if [r["intensity_bin_kt"] for r in weights["candidate_regression_weights"]]!=expected_bins:
        raise ValueError("Unexpected intensity bin ordering")
    if [r["category"] for r in weights["candidate_category_weights"]]!=list(CATEGORY_NAMES):
        raise ValueError("Unexpected severity category ordering")
    loss=MultiTaskLoss(**loss_options,
        intensity_weights=[r["candidate_regression_weight"] for r in weights["candidate_regression_weights"]] if intensity else None,
        class_weights=[r["candidate_class_weight"] for r in weights["candidate_category_weights"]] if category else None)
    missingness={r["channel"]: r["fully_missing_frames"]/r["sampled_frames"] for r in weights["channel_missingness"]}
    policy=config["dropout"]
    probabilities=[min(1.,max(0.,policy["observed_missingness_scale"]*missingness[CHANNEL_NAMES[c]])) if policy["enabled"] else 0. for c in channels]
    dropout=ModalityDropout(probabilities,policy["partial_probability"] if policy["enabled"] else 0.,policy["partial_fraction"])
    return model, loss, dropout, probabilities


def smoke_rows(index, quality, train_count=8, val_count=4):
    """Shared real smoke cohort: six eligible and two known-all-invalid training frames."""
    if train_count!=8 or val_count<1:
        raise ValueError("The bounded real smoke cohort uses eight training observations")
    keys=["source_file","source_row_idx"]
    valid=quality.ir1_valid.gt(0)&quality.wv_valid.gt(0)
    unusable=quality[["ir1_valid","wv_valid","vis_valid","pmw_valid"]].eq(0).all(axis=1)
    chosen=[]
    for _,group in quality[valid].groupby("source_file",sort=True):
        candidates=pd.concat([group.head(1),group[group.vis_valid.eq(0)].head(1),group[group.pmw_missing.gt(0)&group.pmw_valid.gt(0)].head(1),group]).drop_duplicates(keys)
        chosen.extend(candidates.head(3)[keys].to_dict("records"))
    missing=quality[unusable].head(2)[keys].to_dict("records")
    if len(chosen)!=6 or len(missing)!=2:
        raise ValueError("Expected six eligible and two all-invalid training records in Phase 3A quality sample")
    # Same ordering and batch-level invalid sample placement for each E0/E1/E2.
    selection=pd.DataFrame([chosen[0],missing[0],chosen[1],chosen[2],chosen[3],missing[1],chosen[4],chosen[5]])
    train=selection.merge(index,on=keys,how="left",validate="one_to_one",sort=False)
    if not train.split.eq("train").all():
        raise ValueError("Smoke sample contains nontraining observations")
    val=index[index.split.eq("val")].sort_values(keys).head(val_count).copy()
    if len(val)!=val_count:
        raise ValueError("Insufficient validation records")
    return train,val
