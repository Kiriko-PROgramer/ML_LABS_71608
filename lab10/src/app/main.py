import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import load_config, resolve
from .model import Predictor
from .monitoring import (JsonlWriter, detect_drift, image_features, input_hash, load_reference,
                         read_recent, utc_now)
from .preprocessing import CLASSES, InputValidationError, validate_image
from .schema import ErrorResponse, HealthResponse, PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("lab10.service")


@asynccontextmanager
async def lifespan(app):
    cfg = load_config()
    mon = cfg["monitoring"]
    app.state.started = time.time()
    app.state.predictor = Predictor()
    app.state.request_log = resolve(os.environ.get("REQUEST_LOG", mon["request_log"]))
    app.state.alert_log = resolve(os.environ.get("ALERT_LOG", mon["alert_log"]))
    app.state.requests = JsonlWriter(app.state.request_log)
    app.state.alerts = JsonlWriter(app.state.alert_log)
    app.state.reference = load_reference(resolve(mon["reference"]))
    app.state.monitoring = mon
    log.info("model %s loaded once from %s", app.state.predictor.version, app.state.predictor.artifact)
    yield
    app.state.predictor = None


app = FastAPI(title="Fashion-MNIST classifier", version="1.0.0", lifespan=lifespan)


def _log_rejected(request, message):
    writer = getattr(request.app.state, "requests", None)
    if writer is not None:
        writer.write({"time": utc_now(), "status": 400, "error": message})


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError):
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body") or "body"
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    message = "request body must be JSON of the form {\"image\": [[28 floats] x 28]}; " + "; ".join(parts)
    _log_rejected(request, message)
    return JSONResponse(status_code=400, content={"error": "invalid_request", "message": message})


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    return HealthResponse(
        status="ok" if predictor is not None else "loading",
        model_loaded=predictor is not None,
        model_version=predictor.version if predictor is not None else None,
        load_count=Predictor.load_count,
        uptime_s=round(time.time() - request.app.state.started, 3),
    )


@app.post("/predict", response_model=PredictResponse,
          responses={400: {"model": ErrorResponse, "description": "invalid image shape, type or range"}})
def predict(body: PredictRequest, request: Request):
    started = time.perf_counter()
    state = request.app.state
    try:
        x = validate_image(body.image)
    except InputValidationError as exc:
        _log_rejected(request, str(exc))
        return JSONResponse(status_code=400, content={"error": "invalid_input", "message": str(exc)})

    probs = state.predictor.predict_proba(x)[0]
    cls = int(np.argmax(probs))
    latency_ms = (time.perf_counter() - started) * 1000.0
    request_id = uuid.uuid4().hex[:12]
    feats = image_features(x)
    state.requests.write({
        "time": utc_now(),
        "request_id": request_id,
        "status": 200,
        "input_hash": input_hash(x),
        "prediction": cls,
        "label": CLASSES[cls],
        "confidence": round(float(probs[cls]), 6),
        "latency_ms": round(latency_ms, 4),
        "model_version": state.predictor.version,
        "features": {k: round(float(v[0]), 6) for k, v in feats.items()},
    })
    return PredictResponse(
        request_id=request_id,
        predicted_class=cls,
        label=CLASSES[cls],
        confidence=float(probs[cls]),
        probabilities=[float(p) for p in probs],
        model_version=state.predictor.version,
        latency_ms=round(latency_ms, 4),
    )


@app.get("/monitoring/drift")
def drift(request: Request, window: int = 0, tag: str = ""):
    state = request.app.state
    mon = state.monitoring
    n = window if window > 0 else int(mon["window"])
    records = read_recent(state.request_log, n * 2)
    records = [r for r in records if r.get("status") == 200][-n:]
    result = detect_drift(
        state.reference,
        records,
        p_threshold=float(mon["ks_p_threshold"]),
        psi_threshold=float(mon["psi_threshold"]),
        bins=int(mon["psi_bins"]),
        min_samples=int(mon["min_samples"]),
    )
    result["window"] = n
    if tag:
        result["tag"] = tag
    if result["alert"]:
        state.alerts.write({"time": result["time"], "type": "drift_alert", "tag": tag,
                            "n_samples": result["n_samples"], "reasons": result["reasons"]})
        log.warning("DRIFT ALERT %s: %s", tag, "; ".join(result["reasons"]))
    return result
