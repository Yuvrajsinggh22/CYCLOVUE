"""Local research prototype. JSON base64 little-endian raw float32 BHWC."""
import base64
import binascii
import logging
import os
from threading import Lock
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from .engine import InferenceEngine
from .registry import CHANNELS
from src.data.channels import CHANNEL_NAMES

logger = logging.getLogger(__name__)
MAX_BATCH = 4
MAX_BODY_BYTES = 4_000_000
CHANNEL_OPTIONS = [list(CHANNELS), list(CHANNEL_NAMES)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model_id: Literal["efficientnet_b0", "mobilenetv2", "resnet50"]
    channels: list[str] = Field(min_length=3,max_length=4)
    shape: list[int] = Field(min_length=4,max_length=4)
    encoding: Literal["base64-float32-le"]
    data: str = Field(max_length=MAX_BODY_BYTES)


def decode_request(payload):
    if payload.channels not in CHANNEL_OPTIONS:
        raise ValueError("Explicit channels must be IR1,WV,VIS or IR1,WV,VIS,PMW in order")
    n,h,w,c=payload.shape
    if not 1<=n<=MAX_BATCH or (h,w,c)!=(201,201,len(payload.channels)):
        raise ValueError("Expected [B,201,201,C], 1 <= B <= 4")
    expected=n*h*w*c*4
    if len(payload.data)!=4*((expected+2)//3):
        raise ValueError("Encoded data length does not match declared shape")
    try:
        raw=base64.b64decode(payload.data,validate=True)
    except (ValueError,binascii.Error) as error:
        raise ValueError("Invalid base64 encoding") from error
    if len(raw)!=expected:
        raise ValueError("Decoded data length does not match declared shape")
    return np.frombuffer(raw,dtype="<f4").reshape(payload.shape)


def create_app(engine=None):
    lock=Lock()
    state={"engine":engine}

    def get_engine():
        with lock:
            if state["engine"] is None:
                state["engine"]=InferenceEngine(device=os.environ.get("CYCLOVUE_INFERENCE_DEVICE","auto"))
            return state["engine"]

    app=FastAPI(title="CYCLOVUE research inference",version="2.0.0",description="Research estimates only. This service does not issue operational forecasts or weather warnings.")

    @app.get("/health")
    def health():
        return {"status":"ok","research_prototype":True}

    @app.get("/models")
    def models():
        try:
            return {"models":[spec.public() for spec in get_engine().registry.models.values()]}
        except Exception:
            logger.exception("registry_unavailable")
            raise HTTPException(503,"Model registry unavailable")

    @app.get("/models/{model_id}")
    def model_detail(model_id:str):
        try:
            return get_engine().registry.get(model_id).public()
        except KeyError:
            raise HTTPException(404,"Unknown model identifier")
        except Exception:
            logger.exception("registry_unavailable")
            raise HTTPException(503,"Model registry unavailable")

    @app.post("/predict", openapi_extra={"requestBody": {"required": True, "content": {"application/json": {"schema": PredictRequest.model_json_schema()}}}})
    async def predict(request:Request):
        if request.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
            raise HTTPException(415,"Content-Type must be application/json")
        # Read bounded chunks instead of allowing the framework to buffer an arbitrary body.
        body=bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>MAX_BODY_BYTES:
                raise HTTPException(413,"Request body too large")
            body.extend(chunk)
        try:
            payload=PredictRequest.model_validate_json(body)
            frames=decode_request(payload)
        except (ValidationError,ValueError):
            logger.info("invalid_predict_request")
            raise HTTPException(422,"Invalid prediction body, model, channel ordering, encoding or shape")
        try:
            predictions=await run_in_threadpool(get_engine().predict,payload.model_id,frames,payload.channels)
            logger.info("prediction model_id=%s batch=%d",payload.model_id,len(frames))
            return {"research_prototype":True,"predictions":predictions}
        except Exception:
            logger.exception("inference_failed model_id=%s",payload.model_id)
            raise HTTPException(503,"Inference unavailable")

    return app


app=create_app()
