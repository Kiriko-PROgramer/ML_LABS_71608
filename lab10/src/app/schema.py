from typing import List, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    image: List[List[float]] = Field(
        ...,
        description="28x28 grayscale image as float32, normalized as (pixel/255 - mean) / std",
    )


class PredictResponse(BaseModel):
    request_id: str
    predicted_class: int
    label: str
    confidence: float
    probabilities: List[float]
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str]
    load_count: int
    uptime_s: float


class ErrorResponse(BaseModel):
    error: str
    message: str
