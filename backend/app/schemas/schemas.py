"""Pydantic request and response schemas for the Disaster Damage Assessment API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class UserRegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=200)
    password: str = Field(..., min_length=6, max_length=128)
    role: Literal["analyst", "coordinator", "viewer"] = "analyst"


class UserLoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict[str, Any]


class EventCreateRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    hazard_type: Literal["earthquake", "flood", "cyclone", "wildfire", "landslide"]
    event_date: str = Field(..., min_length=4, max_length=30)
    description: str = ""
    aoi_geojson: Optional[dict[str, Any]] = None


class EventOut(BaseModel):
    id: str
    title: str
    hazard_type: str
    event_date: str
    description: str
    status: str
    created_at: datetime
    aoi_area_sq_km: float = 0.0
    aoi_bounds: Optional[list[float]] = None
    imagery_count: int = 0
    latest_job_status: Optional[str] = None
    building_count: int = 0


class AOICreateRequest(BaseModel):
    geojson: dict[str, Any]


class AssessmentCreateRequest(BaseModel):
    pre_image_id: str
    post_image_id: str
    model_version: str = "building-damage-v0.1"


class AssessmentJobOut(BaseModel):
    job_id: str
    event_id: str
    pre_image_id: str
    post_image_id: str
    status: str
    progress_percent: int
    tiles_total: int
    tiles_completed: int
    model_version: str
    retry_count: int
    alignment_info: Optional[dict[str, Any]] = None
    warnings: list[str] = []
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime


class BuildingReviewRequest(BaseModel):
    reviewed_class: Literal[
        "no_damage",
        "minor_damage",
        "major_damage",
        "destroyed",
        "unknown_review",
    ]
    review_status: Literal["approved", "corrected"] = "corrected"
    notes: str = ""


class EventSummaryOut(BaseModel):
    event_id: str
    event_title: str
    hazard_type: str
    event_date: str
    aoi_area_sq_km: float
    total_buildings: int
    counts_by_class: dict[str, int]
    affected_ratio: float
    severe_ratio: float
    unreviewed_count: int
    low_confidence_count: int
    imagery_dates: dict[str, Optional[str]]
    latest_model_version: Optional[str] = None
    processing_duration_sec: Optional[float] = None
    warnings: list[str] = []
    disclaimer: str
