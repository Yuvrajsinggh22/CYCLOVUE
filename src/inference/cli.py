"""Read a configured TCIR observation and perform saved-model inference."""
import argparse
import json
import logging

import h5py

from src.config import load_config
from .engine import InferenceEngine


def read_observation(source, row, cfg=None):
    paths = (cfg or load_config()).active_tcir_paths()
    if source not in paths or row < 0:
        raise ValueError("Unknown source or invalid nonnegative row index")
    with h5py.File(paths[source], "r") as handle:
        matrix = handle["matrix"]
        if row >= len(matrix):
            raise ValueError("Row index outside configured dataset")
        return matrix[row]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,choices=["efficientnet_b0","mobilenetv2","resnet50"])
    parser.add_argument("--source",required=True,choices=list(load_config().active_tcir_paths()))
    parser.add_argument("--row",required=True,type=int)
    parser.add_argument("--device",choices=["cpu","cuda","auto"],default="auto")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    frame=read_observation(args.source,args.row)
    engine=InferenceEngine(device=args.device)
    payload=engine.predict(args.model,frame)[0]
    print(json.dumps({"source_file":args.source,"source_row_idx":args.row,**payload},indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
