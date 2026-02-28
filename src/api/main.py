"""
FinReg RAG — FastAPI application entrypoint.

Endpoints:
    POST /query       — Submit a regulatory question, get a grounded answer with citations
    GET  /health      — System health check
    GET  /documents   — List all ingested source documents with chunk counts
    GET  /docs        — Swagger UI (auto-generated)
    GET  /redoc       — ReDoc UI (auto-generated)

Run with:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import time

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

load_dotenv()

from src.api.routes import documents, health, query

app = FastAPI(
    title="FinReg RAG — Regulatory Document Q&A",
    description=(
        "Domain-specific RAG system for fintech regulatory documents. "
        "Ingests BaFIN, Basel III, PSD2, EBA, and KfW documents. "
        "Answers questions with citations and declines if evidence is insufficient."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request latency logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.time()
    response = await call_next(request)
    latency_ms = int((time.time() - t0) * 1000)
    logger.info(f"{request.method} {request.url.path} → {response.status_code} [{latency_ms}ms]")
    return response

# Register routers
app.include_router(query.router, tags=["Query"])
app.include_router(health.router, tags=["System"])
app.include_router(documents.router, tags=["Documents"])


@app.get("/", include_in_schema=False)
async def root():
    return {
        "name": "FinReg RAG",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
