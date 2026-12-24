"""Scientific summaries from cached predictions; no inference required."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support)

from src.models.classifier import vmax_to_category
from src.evaluation.runner import atomic_json, atomic_csv, validate_predictions, cohort, KEY
from src.inference.registry import Registry
from src.config import load_config

CATEGORIES = [vmax_to_category(x) for x in (0, 17, 28, 34, 48, 64, 90, 120)]
SHORT = ["BD", "D", "DD", "CS", "SCS", "VSCS", "ESCS", "SuCS"]


def regression_metrics(actual, predicted):
    y, p = np.asarray(actual, float), np.asarray(predicted, float)
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Metrics require matching finite values")
    if not len(y):
        return dict.fromkeys(["mae", "mse", "rmse", "r2", "bias", "median_ae", "error_std", "p90_ae", "p95_ae"])
    error = p-y
    absolute = np.abs(error)
    mse = float(np.mean(error**2))
    denom = np.sum((y-y.mean())**2)
    return {"mae": float(absolute.mean()), "mse": mse, "rmse": float(np.sqrt(mse)),
            "r2": float(1-np.sum(error**2)/denom) if denom > 0 else None,
            "bias": float(error.mean()), "median_ae": float(np.median(absolute)),
            "error_std": float(error.std(ddof=0)), "p90_ae": float(np.quantile(absolute,.9)),
            "p95_ae": float(np.quantile(absolute,.95))}


def summary(data):
    return {"frames": len(data), "storms": int(data.storm_id.nunique()),
            **regression_metrics(data.actual_vmax, data.predicted_vmax)}


def storm_summary(data):
    return pd.DataFrame([{"storm_id": storm, **summary(group)} for storm,group in data.groupby("storm_id")])


def storm_bootstrap(storms, seed=42, repeats=2000):
    if len(storms) < 2:
        return {}
    draw = np.random.default_rng(seed).integers(0, len(storms), (repeats, len(storms)))
    counts = storms.frames.to_numpy()[draw]
    mae = storms.mae.to_numpy()[draw]
    mse = storms.mse.to_numpy()[draw]
    metrics = {"frame_mae": (mae*counts).sum(1)/counts.sum(1),
               "frame_rmse": np.sqrt((mse*counts).sum(1)/counts.sum(1)),
               "storm_balanced_mae": mae.mean(1), "storm_balanced_rmse": np.sqrt(mse.mean(1))}
    return {name: [float(x) for x in np.quantile(values, [.025,.975])] for name,values in metrics.items()}


def category_summary(data):
    actual = data.actual_category
    predicted = data.predicted_category
    matrix = confusion_matrix(actual, predicted, labels=CATEGORIES)
    supports = matrix.sum(axis=1)
    norm = np.divide(matrix, supports[:,None], out=np.zeros_like(matrix,dtype=float), where=supports[:,None]!=0)
    scores = {}
    for average in ("macro", "weighted"):
        values = precision_recall_fscore_support(actual,predicted,labels=CATEGORIES,average=average,zero_division=0)
        scores.update({f"{average}_{key}":float(value) for key,value in zip(("precision","recall","f1"),values[:3])})
    precision, recall, f1, support = precision_recall_fscore_support(actual,predicted,labels=CATEGORIES,zero_division=0)
    distance = predicted.map(dict(zip(CATEGORIES,range(8))))-actual.map(dict(zip(CATEGORIES,range(8))))
    if distance.isna().any():
        raise ValueError("Unknown severity category")
    scores.update(accuracy=float(accuracy_score(actual,predicted)), balanced_accuracy=float(recall[support>0].mean()),
                  mean_category_distance=float(distance.abs().mean()), underclassification_rate=float((distance<0).mean()),
                  overclassification_rate=float((distance>0).mean()), severe_underclassification_rate=float((distance<=-2).mean()),
                  severe_overclassification_rate=float((distance>=2).mean()),
                  confusion_raw=matrix.tolist(), confusion_normalized=norm.tolist(), categories=CATEGORIES)
    rows = [{"category":cat,"support":int(support[i]),"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i]),
             **summary(data[data.actual_category.eq(cat)])} for i,cat in enumerate(CATEGORIES)]
    return scores, rows


def groups(data):
    yield "global", "all", data
    for value, group in data.groupby("basin"):
        yield "basin", value, group
    yield "region", "Indian Ocean (TCIR IO)", data[data.basin.eq("IO")]
    yield "region", "North Indian Ocean geographic proxy", data[data.basin.eq("IO") & data.latitude.ge(0) & data.longitude_normalized.between(40,100)]
    yield "intensity", "weak (<34 kt)", data[data.actual_vmax.lt(34)]
    yield "intensity", "extreme (>=90 kt)", data[data.actual_vmax.ge(90)]
    yield "intensity", "super (>=120 kt)", data[data.actual_vmax.ge(120)]
    for value in ("fully_available", "partially_missing", "fully_missing"):
        yield "VIS", value, data[data.vis_group.eq(value)]
    for value in CATEGORIES:
        yield "category", value, data[data.actual_category.eq(value)]


def paired_comparisons(predictions, repeats=2000, seed=42):
    results = []
    models = sorted(predictions.model_id.unique())
    for a,b in itertools.combinations(models,2):
        x,y = (predictions[predictions.model_id.eq(mid)] for mid in (a,b))
        aligned = x.merge(y,on=KEY,validate="one_to_one",suffixes=("_a","_b"))
        if len(aligned)!=len(x) or len(x)!=len(y) or not aligned.storm_id_a.eq(aligned.storm_id_b).all() or not aligned.actual_vmax_a.eq(aligned.actual_vmax_b).all():
            raise ValueError("Paired models have different observations")
        aligned = aligned.assign(sq_a=aligned.signed_error_a**2,sq_b=aligned.signed_error_b**2)
        agg = aligned.groupby("storm_id_a").agg(n=("absolute_error_a","size"),ae_a=("absolute_error_a","sum"),ae_b=("absolute_error_b","sum"),sq_a=("sq_a","sum"),sq_b=("sq_b","sum"))
        draws = np.random.default_rng(seed).integers(0,len(agg),(repeats,len(agg)))
        sampled = agg.to_numpy()[draws].sum(axis=1)
        dm = (sampled[:,1]-sampled[:,2])/sampled[:,0]
        dr = np.sqrt(sampled[:,3]/sampled[:,0])-np.sqrt(sampled[:,4]/sampled[:,0])
        total = agg.sum()
        results.append(dict(model_a=a,model_b=b,storms=len(agg),frames=len(aligned),seed=seed,repeats=repeats,
            mae_difference=float((total.ae_a-total.ae_b)/total.n),mae_ci_low=float(np.quantile(dm,.025)),mae_ci_high=float(np.quantile(dm,.975)),
            rmse_difference=float(np.sqrt(total.sq_a/total.n)-np.sqrt(total.sq_b/total.n)),rmse_ci_low=float(np.quantile(dr,.025)),rmse_ci_high=float(np.quantile(dr,.975))))
    return results


def analyze(output, repeats=2000, seed=42):
    output = Path(output)
    manifest = json.loads((output/"run_manifest.json").read_text())
    predictions = pd.read_csv(output/"predictions.csv")
    if manifest["status"] != "complete":
        raise ValueError("Only a complete benchmark can produce comprehensive reports")
    registry = Registry()
    expected = cohort(registry, load_config().metadata_dir/"tcir_merged_index_v2.csv")
    validate_predictions(predictions,expected,list(registry.models))
    # Derive explicit availability flags from raw, pre-imputation fractions.
    for name in ("ir1", "wv", "vis", "pmw"):
        predictions[f"{name}_available"] = predictions[f"{name}_missing_fraction"].lt(1)
    atomic_csv(output/"predictions_enriched.csv", predictions)
    overall, storms, subgroups, categories, classifications, comparisons, failures = [], [], [], [], {}, [], []
    for mid,data in predictions.groupby("model_id",sort=False):
        stats = summary(data)
        per_storm = storm_summary(data)
        ci = storm_bootstrap(per_storm,seed,repeats)
        stats.update(model_id=mid,storm_balanced_mae=float(per_storm.mae.mean()),
                     storm_balanced_rmse=float(np.sqrt(per_storm.mse.mean())),
                     vis_error_spearman=float(data.vis_missing_fraction.corr(data.absolute_error,method="spearman")))
        for key, bounds in ci.items():
            stats[f"{key}_ci_low"], stats[f"{key}_ci_high"] = bounds
        overall.append(stats)
        storms.append(per_storm.assign(model_id=mid))
        for group_type,label,group in groups(data):
            subgroups.append(dict(model_id=mid,group_type=group_type,group=label,**summary(group)))
        classifications[mid], rows = category_summary(data)
        categories.extend(dict(model_id=mid,**row) for row in rows)
        ref = registry.get(mid).historical
        comparisons.append(dict(model_id=mid,historical_mae=ref["test_mae"],historical_rmse=ref["test_rmse"],
            recomputed_mae=stats["mae"],recomputed_rmse=stats["rmse"],mae_delta=stats["mae"]-ref["test_mae"],
            rmse_delta=stats["rmse"]-ref["test_rmse"],tolerance_kt=.01,
            within_tolerance=abs(stats["mae"]-ref["test_mae"])<=.01 and abs(stats["rmse"]-ref["test_rmse"])<=.01))
        for reason, subset in (("largest_absolute",data), ("extreme_underprediction",data[data.actual_vmax.ge(90)&data.signed_error.lt(0)]),
            ("weak_overprediction",data[data.actual_vmax.lt(34)&data.signed_error.gt(0)]),
            ("severity_mismatch",data[data.actual_category.ne(data.predicted_category)]),
            ("fully_missing_VIS",data[data.vis_group.eq("fully_missing")]),
            ("highest_error_storm",data[data.storm_id.eq(per_storm.sort_values("mae",ascending=False).iloc[0].storm_id)])):
            failures.append(subset.nlargest(5,"absolute_error").assign(failure_type=reason))
    paired = paired_comparisons(predictions,repeats,seed)
    atomic_csv(output/"overall_metrics.csv",pd.DataFrame(overall))
    atomic_csv(output/"per_storm_metrics.csv",pd.concat(storms,ignore_index=True))
    atomic_csv(output/"subgroup_metrics.csv",pd.DataFrame(subgroups))
    atomic_csv(output/"category_metrics.csv",pd.DataFrame(categories))
    atomic_csv(output/"historical_comparison.csv",pd.DataFrame(comparisons))
    atomic_csv(output/"paired_comparisons.csv",pd.DataFrame(paired))
    atomic_csv(output/"failure_cases.csv",pd.concat(failures,ignore_index=True))
    atomic_json(output/"evaluation_metrics.json",dict(overall=overall,classification=classifications,historical=comparisons,paired=paired,
        bootstrap={"seed":seed,"repeats":repeats,"unit":"storm_id","interval":"95% percentile; paired differences A minus B"},
        preprocessing_equal_frames=int(predictions.drop_duplicates(KEY).phase1_preprocessing_equal.sum()),
        legacy_vis_sentinel_pixels=int(predictions.drop_duplicates(KEY).historical_vis_sentinel_pixels.sum()),
        regional_proxy="IO, latitude >=0, longitude normalized 40–100E; descriptive geographic proxy, no verified IMD agency label",
        notes="Macro classification averages all eight categories (zero for unsupported); balanced accuracy averages supported recalls; zero variance R2 undefined."))
    return overall


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    analyze(args.output)
