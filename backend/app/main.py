"""FastAPI application entrypoint for the Geospatial AI Disaster Damage Assessment System."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import assessments, auth, buildings, demo, events, imagery
from backend.app.core.config import get_settings
from backend.app.core.security import hash_password
from backend.app.models.db import SessionLocal, init_db
from backend.app.models.entities import User


def _seed_default_users() -> None:
    db = SessionLocal()
    try:
        if not db.query(User).filter(User.email == "analyst@local.dev").first():
            db.add(
                User(
                    name="GIS Analyst",
                    email="analyst@local.dev",
                    password_hash=hash_password("analyst123"),
                    role="analyst",
                )
            )
        if not db.query(User).filter(User.email == "admin@local.dev").first():
            db.add(
                User(
                    name="Response Coordinator",
                    email="admin@local.dev",
                    password_hash=hash_password("admin123"),
                    role="admin",
                )
            )
        db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    _seed_default_users()
    yield


settings = get_settings()
app = FastAPI(
    title="Geospatial AI Disaster Damage Assessment API",
    version="0.1.0",
    description=(
        "Decision-support API for building footprint segmentation, pre/post damage "
        "classification, analyst review, and geospatial export."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(events.router)
app.include_router(imagery.router)
app.include_router(assessments.router)
app.include_router(buildings.router)
app.include_router(demo.router)


@app.get("/api/v1/health", tags=["health"])
def health():
    return {
        "status": "ok",
        "project": settings.PROJECT_NAME,
        "worker_mode": settings.WORKER_MODE,
        "model_version": settings.MODEL_VERSION,
    }
