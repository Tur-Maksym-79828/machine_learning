"""FastAPI inference service.

    uvicorn app:app --app-dir lab10/src

Settings from the environment: LAB10_LOG_PATH (default lab10/logs/requests.jsonl)
and LAB10_ORT_THREADS (default 1).
"""
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from classifier import MODEL_DIR, Classifier
from monitoring import RequestLogger
from preprocessing import InvalidInput, valid_range, validate_and_prepare

DEFAULT_LOG = Path(__file__).resolve().parents[1] / "logs" / "requests.jsonl"


class PredictRequest(BaseModel):
    image: Any = None      # checked by validate_and_prepare, for clear 400 errors


def create_app(model_dir=MODEL_DIR, log_path=None, threads=None):
    log_path = log_path or os.environ.get("LAB10_LOG_PATH", DEFAULT_LOG)
    threads = threads or int(os.environ.get("LAB10_ORT_THREADS", 1))

    @asynccontextmanager
    async def lifespan(app):
        app.state.classifier = Classifier(model_dir, threads)     # loaded once
        app.state.requests = RequestLogger(log_path)
        app.state.clock = lambda: datetime.now(timezone.utc)
        yield

    app = FastAPI(title="Fashion-MNIST classifier", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def bad_request(request, error):
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"] if part != "body")
        return JSONResponse(
            {"detail": f"invalid request body ({where or 'body'}): {first['msg']}"},
            status_code=400)

    @app.get("/health")
    def health(request: Request):
        info = request.app.state.classifier.info
        return {"status": "ok", "model_loaded": True,
                "onnx_sha256": info["onnx_sha256"]}

    @app.post("/predict")
    def predict(body: PredictRequest, request: Request):
        started = time.perf_counter()
        state = request.app.state
        record = {"time": state.clock().isoformat()}
        try:
            if body.image is None:
                raise InvalidInput("field 'image' is required")
            low, high = valid_range(state.classifier.mean, state.classifier.std)
            x = validate_and_prepare(body.image, low, high)
        except InvalidInput as error:
            record.update(status=400, error=str(error),
                          input_hash=hashlib.sha256(
                              json.dumps(body.image, default=str).encode()
                          ).hexdigest()[:16],
                          latency_ms=1000 * (time.perf_counter() - started))
            state.requests.write(record)
            raise HTTPException(status_code=400, detail=str(error)) from None

        probabilities = state.classifier.predict(x)[0]
        prediction = int(probabilities.argmax())
        latency = 1000 * (time.perf_counter() - started)
        record.update(
            status=200, input_hash=hashlib.sha256(x.tobytes()).hexdigest()[:16],
            prediction=prediction, confidence=float(probabilities[prediction]),
            latency_ms=latency, input_mean=float(x.mean()))
        state.requests.write(record)
        return {"probabilities": [float(p) for p in probabilities],
                "predicted_class": prediction,
                "label": state.classifier.info["classes"][prediction],
                "confidence": float(probabilities[prediction])}

    return app


app = create_app()
