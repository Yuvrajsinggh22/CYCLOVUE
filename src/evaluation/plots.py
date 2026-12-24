"""Generate reproducible Phase 2 figures from cached evaluation tables."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import CATEGORIES, SHORT

COLORS = ["#176b87", "#c86b35", "#6c5b9e"]


def plot_report(output):
    output = Path(output)
    plots = output/"plots"
    plots.mkdir(exist_ok=True)
    data = pd.read_csv(output/"predictions.csv")
    overall = pd.read_csv(output/"overall_metrics.csv")
    sub = pd.read_csv(output/"subgroup_metrics.csv")
    cats = pd.read_csv(output/"category_metrics.csv")
    storms = pd.read_csv(output/"per_storm_metrics.csv")
    scores = json.loads((output/"evaluation_metrics.json").read_text())["classification"]
    ids = overall.model_id.tolist()
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.2,"figure.dpi":130})
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(plots/name,dpi=160,bbox_inches="tight")
        plt.close(fig)
    for kind in ("scatter","error_distribution","residual","confusion","percentiles"):
        fig,axes=plt.subplots(1,len(ids),figsize=(15,4.6))
        for mid,ax,color in zip(ids,axes,COLORS):
            d=data[data.model_id.eq(mid)]
            ax.set_title(mid)
            if kind=="scatter":
                ax.scatter(d.actual_vmax,d.predicted_vmax,s=7,alpha=.25,color=color)
                a=min(d.actual_vmax.min(),d.predicted_vmax.min()); b=max(d.actual_vmax.max(),d.predicted_vmax.max())
                ax.plot([a,b],[a,b],color="black",ls="--",lw=1);ax.set_xlabel("Actual Vmax (kt)");ax.set_ylabel("Predicted Vmax (kt)")
            elif kind=="error_distribution":
                ax.hist(d.signed_error,bins=np.arange(-80,85,4),color=color);ax.axvline(0,color="black",ls="--");ax.set_xlabel("Predicted − actual (kt)");ax.set_ylabel("Frames")
            elif kind=="residual":
                ax.scatter(d.actual_vmax,d.signed_error,s=7,color=color,alpha=.25);ax.axhline(0,color="black",ls="--");ax.set_xlabel("Actual Vmax (kt)");ax.set_ylabel("Residual (kt)")
            elif kind=="confusion":
                matrix=np.array(scores[mid]["confusion_raw"]);norm=np.array(scores[mid]["confusion_normalized"])
                ax.imshow(norm,cmap="Blues",vmin=0,vmax=1);ax.grid(False)
                for i in range(8):
                    for j in range(8):
                        ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=7,color="white" if norm[i,j]>.55 else "black")
                ax.set_xticks(range(8),SHORT,rotation=45); ax.set_yticks(range(8),SHORT);ax.set_xlabel("Predicted provisional severity");ax.set_ylabel("Actual provisional severity")
            else:
                q=np.linspace(0,1,101);ax.plot(q*100,np.quantile(d.absolute_error,q),color=color,lw=2);ax.set_xlabel("Percentile");ax.set_ylabel("Absolute error (kt)")
        fig.suptitle(kind.replace("_"," ").title()+" • historical 2017 test cohort",fontweight="bold")
        save(fig,f"{kind}.png")
    for group_type,name in (("category","category_errors"),("basin","basin_errors"),("VIS","vis_missingness")):
        table=sub[sub.group_type.eq(group_type)].copy()
        labels = CATEGORIES if group_type=="category" else list(table.group.unique())
        fig,axes=plt.subplots(1,2,figsize=(14,5))
        for ax,metric in zip(axes,("mae","rmse")):
            x=np.arange(len(labels));width=.24
            for i,(mid,color) in enumerate(zip(ids,COLORS)):
                values=table[table.model_id.eq(mid)].set_index("group").reindex(labels)
                ax.bar(x+(i-1)*width,values[metric],width,label=mid,color=color)
            ax.set_xticks(x,SHORT if group_type=="category" else labels,rotation=25,ha="right");ax.set_ylabel(f"{metric.upper()} (kt)");ax.legend(fontsize=8)
        fig.suptitle(f"{group_type} performance • historical holdout",fontweight="bold");save(fig,f"{name}.png")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,metric in zip(axes,("mae","rmse")):
        values=overall[metric]; low=overall[f"frame_{metric}_ci_low"];high=overall[f"frame_{metric}_ci_high"]
        ax.bar(ids,values,color=COLORS,yerr=np.maximum(0,[values-low,high-values]),capsize=5);ax.set_ylabel(f"{metric.upper()} (kt)");ax.tick_params(axis="x",rotation=20)
    fig.suptitle("Frame-weighted error with 95% storm-bootstrap intervals",fontweight="bold");save(fig,"model_comparison_ci.png")
    fig,ax=plt.subplots(figsize=(9,5));ax.boxplot([storms[storms.model_id.eq(mid)].mae for mid in ids],tick_labels=ids,showmeans=True);ax.set_ylabel("Per-storm MAE (kt)");ax.set_title("Storm-level performance (92 storm IDs per model)");save(fig,"storm_performance.png")
    if (output/"efficiency_benchmarks.csv").exists():
        efficiency=pd.read_csv(output/"efficiency_benchmarks.csv")
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for ax,device in zip(axes,("cpu","cuda")):
            single=efficiency[(efficiency.device==device)&(efficiency.batch_size==1)].set_index("model_id").reindex(ids)
            if single.forward_p50_ms.notna().any():
                ax.bar(ids,single.forward_p50_ms,color=COLORS,label="P50")
                ax.scatter(ids,single.forward_p95_ms,color="black",marker="D",label="P95")
                ax.set_ylabel("Forward latency (ms)");ax.legend();ax.tick_params(axis="x",rotation=20)
                ax.set_title(device.upper())
            else:
                ax.text(.5,.5,"Unavailable",ha="center",va="center",transform=ax.transAxes)
        fig.suptitle("Single-frame FP32 model latency",fontweight="bold");save(fig,"efficiency_latency.png")
    paths = sorted(str(path.relative_to(output)) for path in plots.glob("*.png"))
    (output/"plot_manifest.json").write_text(json.dumps({"plots": paths, "source": "cached complete predictions and summary CSVs", "dpi": 160}, indent=2), encoding="utf-8")
    return paths


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",required=True);args=parser.parse_args();plot_report(args.output)
