"""FastAPI service that serves Iris species predictions.

This is the "application" for the Applied AI Course starter: it loads the
trained model artifact and exposes a small HTTP API so predictions can be
requested end to end.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from applied_ai import __version__
from applied_ai.model import FEATURE_NAMES, load_model

# Loaded once at startup and reused across requests.
_state: dict = {}


class IrisFeatures(BaseModel):
    """Input measurements for a single Iris flower (all in centimetres)."""

    sepal_length_cm: float = Field(..., gt=0, examples=[5.1])
    sepal_width_cm: float = Field(..., gt=0, examples=[3.5])
    petal_length_cm: float = Field(..., gt=0, examples=[1.4])
    petal_width_cm: float = Field(..., gt=0, examples=[0.2])

    def as_row(self) -> list[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]


class Prediction(BaseModel):
    species: str
    predicted_class: int
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = load_model()
    _state["model"] = model
    _state["target_names"] = list(getattr(model, "target_names_", []))
    yield
    _state.clear()


app = FastAPI(
    title="Applied AI Course - Iris API",
    description="Train once, then predict Iris species from flower measurements.",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict:
    return {
        "name": "Applied AI Course - Iris API",
        "version": __version__,
        "endpoints": ["/health", "/predict", "/docs"],
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in _state}


@app.post("/predict", response_model=Prediction)
def predict(features: IrisFeatures) -> Prediction:
    model = _state["model"]
    target_names = _state["target_names"]

    row = [features.as_row()]
    predicted_class = int(model.predict(row)[0])
    proba = model.predict_proba(row)[0]

    probabilities = {
        target_names[i]: round(float(p), 4) for i, p in enumerate(proba)
    }
    return Prediction(
        species=target_names[predicted_class],
        predicted_class=predicted_class,
        probabilities=probabilities,
    )
