"""Send a real TCIR sample to the local prototype; never sends a file path."""
import argparse
import base64
import json
import urllib.request

import numpy as np
from .cli import read_observation
from src.data.channels import CHANNEL_NAMES


def request_payload(frame, model_id="efficientnet_b0"):
    array=np.asarray(frame,dtype="<f4")[None]
    return dict(model_id=model_id,channels=list(CHANNEL_NAMES),shape=list(array.shape),
                encoding="base64-float32-le",data=base64.b64encode(array.tobytes()).decode("ascii"))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",default="all_2017");p.add_argument("--row",default=0,type=int);p.add_argument("--model",default="efficientnet_b0");args=p.parse_args()
    payload=request_payload(read_observation(args.source,args.row),args.model)
    request=urllib.request.Request("http://127.0.0.1:8000/predict",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=60) as response:
        print(response.read().decode())


if __name__=="__main__":
    main()
