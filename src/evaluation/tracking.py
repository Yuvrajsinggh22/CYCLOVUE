"""Record completed local evaluation in optional MLflow file tracking."""
import argparse
import csv
import json
import logging
from pathlib import Path

logger=logging.getLogger(__name__)


def track(output,store=None):
    output=Path(output).resolve()
    manifest=json.loads((output/"run_manifest.json").read_text())
    if manifest["status"]!="complete":
        raise ValueError("Tracking requires a complete evaluation")
    try:
        import mlflow
    except ImportError:
        logger.warning("MLflow unavailable; standalone CSV/JSON remain authoritative")
        result={"status":"unavailable"}
        (output/"tracking_status.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        return result
    import os
    # MLflow 3 uses SQL-backed tracking by default. Explicit local file store here.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE","true")
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY","false")
    store=Path(store or output.parent/"mlruns").resolve()
    mlflow.set_tracking_uri(store.as_uri())
    mlflow.set_experiment("CYCLOVUE historical baseline evaluation")
    metrics=json.loads((output/"evaluation_metrics.json").read_text())
    run_ids={}
    for model in manifest["models"]:
        mid=model["model_id"]
        with mlflow.start_run(run_name=f"{manifest['run_id']}-{mid}") as run:
            mlflow.log_params({"evaluation_run_id":manifest["run_id"],"model_id":mid,"model_version":model["model_version"],
                "weights_sha256":model["weight_sha256"],"historical_index_sha256":manifest["historical_index_sha256"],
                "v2_metadata_sha256":manifest["v2_metadata_sha256"],"normalization_sha256":manifest["normalization_sha256"],
                "dataset_version":manifest["dataset_version"],"preprocessing_version":manifest["preprocessing_version"],
                "batch_size":manifest["batch_size"],"device":manifest["device"],"bootstrap_seed":manifest["bootstrap_seed"]})
            values=next(row for row in metrics["overall"] if row["model_id"]==mid)
            classifications=metrics["classification"][mid]
            mlflow.log_metrics({key:value for key,value in {**values,**classifications}.items() if isinstance(value,(int,float))})
            efficiency = output / "efficiency_benchmarks.csv"
            if efficiency.is_file():
                with efficiency.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        if row["model_id"] == mid:
                            prefix = f'{row["device"]}_batch{row["batch_size"]}'
                            mlflow.log_metrics({f"{prefix}_{key}": float(row[key]) for key in
                                ("forward_p50_ms", "forward_p95_ms", "end_to_end_p50_ms", "throughput_frames_sec", "model_load_ms")})
            for name in ("run_manifest.json","evaluation_metrics.json","overall_metrics.csv","historical_comparison.csv","paired_comparisons.csv","efficiency_benchmarks.csv","efficiency_manifest.json","plot_manifest.json"):
                if (output/name).is_file():mlflow.log_artifact(str(output/name))
            if (output/"plots").is_dir():mlflow.log_artifacts(str(output/"plots"),artifact_path="plots")
            run_ids[mid]=run.info.run_id
    result={"status":"tracked","store":str(store),"mlflow_version":mlflow.__version__,"run_ids":run_ids}
    (output/"tracking_status.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",required=True);parser.add_argument("--store");args=parser.parse_args();print(track(args.output,args.store))
