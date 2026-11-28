"""FastAPI service for local employee-attrition prediction.

Run from the project root:   uvicorn api.main:app --reload --port 8000
Docs (Swagger UI):           http://127.0.0.1:8000/docs
NOTE: this is the LOCAL API. The IBM Watson ML endpoint is separate - see ibm_watson/.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.schemas import (BatchRequest, BatchResponse, EmployeeInput, HealthResponse, PredictionResponse)
from src.predict import AttritionPredictor

log = logging.getLogger("attrition-api")
state: dict = {"predictor": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["predictor"] = AttritionPredictor()
        log.info("Model loaded: %s", state["predictor"].meta["best_model"])
    except Exception as e:  # keep the API up so /health can report the problem
        state["error"] = str(e)
        log.error("Model failed to load: %s", e)
    yield


app = FastAPI(title="Employee Attrition Prediction API", version="1.0.0", lifespan=lifespan,
              description="Predicts attrition probability and Low/Medium/High risk for an employee.")


def _predictor() -> AttritionPredictor:
    if state["predictor"] is None:
        raise HTTPException(status_code=503, detail=f"Model not available: {state['error']}")
    return state["predictor"]


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    p = state["predictor"]
    if p is None:
        return JSONResponse(status_code=503, content={"status": "unavailable", "model_loaded": False})
    return HealthResponse(status="ok", model_loaded=True, model=p.meta["best_model"], trained_at=p.meta["trained_at"])


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(emp: EmployeeInput):
    try:
        return _predictor().predict(emp.model_dump(exclude_none=True))
    except ValueError as e:  # e.g. unknown Department value
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(req: BatchRequest):
    p = _predictor()
    try:
        preds = [p.predict(e.model_dump(exclude_none=True), explain=False) for e in req.employees]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return BatchResponse(count=len(preds), predictions=preds)
