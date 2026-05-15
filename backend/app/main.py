"""
Medical Diagnosis AI — FastAPI application entry point.

Phases 1–7: health, classification, Grad-CAM, segmentation, report generation.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import router as api_router
from app.services import get_report_generator, get_segmenter, get_xray_predictor
from configs.model_config import PROJECT_ROOT

# Load environment variables from project root .env when present
load_dotenv(PROJECT_ROOT / ".env")

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup and shutdown hooks for the API."""
    logger.info("Starting Medical Diagnosis AI API")
    for loader, name in (
        (get_xray_predictor, "classifier"),
        (get_segmenter, "segmenter"),
        (get_report_generator, "report_generator"),
    ):
        try:
            loader()
            logger.info("Loaded %s", name)
        except Exception as exc:
            logger.warning("Could not preload %s: %s", name, exc)
    yield
    logger.info("Shutting down Medical Diagnosis AI API")


app = FastAPI(
    title="Medical Diagnosis AI",
    description=(
        "AI-powered medical imaging assistant for chest X-rays and MRI scans. "
        "Chest X-ray classification, Grad-CAM, segmentation, and report generation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — tighten origins in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, tags=["inference"])


@app.middleware("http")
async def log_request_latency(request: Request, call_next):
    """Log API latency to CloudWatch-compatible logger."""
    import time

    from app.state import app_state

    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000.0
    app_state.cloudwatch.log_api_latency(
        request.url.path,
        request.method,
        response.status_code,
        latency_ms,
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    """
    Liveness probe for load balancers and orchestrators.

    Returns:
        JSON with status ``healthy``.
    """
    return {"status": "healthy"}


@app.get("/", tags=["root"])
async def root() -> dict[str, Any]:
    """API metadata and navigation hint."""
    return {
        "service": "Medical Diagnosis AI",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "predict_xray": "POST /predict/xray",
            "predict_mri": "POST /predict/mri",
            "predict_covid": "POST /predict/covid",
            "segment": "POST /segment",
            "generate_report": "POST /generate_report",
        },
    }
