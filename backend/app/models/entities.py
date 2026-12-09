"""SQLAlchemy ORM models matching Section 11 of the system design blueprint."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from backend.app.models.db import Base, is_postgres

if is_postgres():
    from geoalchemy2 import Geometry

    def _geom_column(geom_type: str):
        return Column(Geometry(geom_type, srid=4326), nullable=True)
else:

    def _geom_column(geom_type: str):
        return Column(Text, nullable=True)


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(120), nullable=False)
    email = Column(String(200), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(30), nullable=False, default="analyst")
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Event(Base):
    __tablename__ = "events"

    id = Column(String(36), primary_key=True, default=_uuid)
    title = Column(String(200), nullable=False)
    hazard_type = Column(String(50), nullable=False)
    event_date = Column(String(30), nullable=False)
    description = Column(Text, default="", nullable=False)
    created_by = Column(String(36), ForeignKey("users.id"), nullable=True)
    status = Column(String(30), default="created", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    aois = relationship("AreaOfInterest", back_populates="event", cascade="all, delete-orphan")
    imagery_assets = relationship("ImageryAsset", back_populates="event", cascade="all, delete-orphan")
    jobs = relationship("AssessmentJob", back_populates="event", cascade="all, delete-orphan")


class AreaOfInterest(Base):
    __tablename__ = "areas_of_interest"

    id = Column(String(36), primary_key=True, default=_uuid)
    event_id = Column(String(36), ForeignKey("events.id"), nullable=False, index=True)
    geom = _geom_column("MULTIPOLYGON")
    geom_geojson = Column(JSON, nullable=False)
    srid = Column(Integer, default=4326, nullable=False)
    area_sq_km = Column(Float, default=0.0, nullable=False)
    min_lon = Column(Float, nullable=False)
    min_lat = Column(Float, nullable=False)
    max_lon = Column(Float, nullable=False)
    max_lat = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    event = relationship("Event", back_populates="aois")


class ImageryAsset(Base):
    __tablename__ = "imagery_assets"

    id = Column(String(36), primary_key=True, default=_uuid)
    event_id = Column(String(36), ForeignKey("events.id"), nullable=False, index=True)
    asset_role = Column(String(10), nullable=False)  # "pre" or "post"
    source = Column(String(120), default="uploaded_geotiff", nullable=False)
    acquisition_time = Column(String(40), nullable=False)
    crs = Column(String(64), nullable=False)
    resolution_m = Column(Float, nullable=False)
    bands = Column(Integer, nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    bounds_4326 = Column(JSON, nullable=False)
    object_key = Column(String(500), nullable=False)
    license = Column(String(200), default="User-provided / Research", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    event = relationship("Event", back_populates="imagery_assets")


class AssessmentJob(Base):
    __tablename__ = "assessment_jobs"

    id = Column(String(36), primary_key=True, default=_uuid)
    event_id = Column(String(36), ForeignKey("events.id"), nullable=False, index=True)
    pre_image_id = Column(String(36), ForeignKey("imagery_assets.id"), nullable=False)
    post_image_id = Column(String(36), ForeignKey("imagery_assets.id"), nullable=False)
    status = Column(String(30), default="QUEUED", nullable=False, index=True)
    progress_percent = Column(Integer, default=0, nullable=False)
    tiles_total = Column(Integer, default=0, nullable=False)
    tiles_completed = Column(Integer, default=0, nullable=False)
    model_version = Column(String(60), nullable=False)
    retry_count = Column(Integer, default=0, nullable=False)
    alignment_info_json = Column(JSON, nullable=True)
    warnings_json = Column(JSON, nullable=True)
    error = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    event = relationship("Event", back_populates="jobs")


class BuildingFeature(Base):
    __tablename__ = "building_features"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(36), ForeignKey("events.id"), nullable=False, index=True)
    job_id = Column(String(36), ForeignKey("assessment_jobs.id"), nullable=False, index=True)
    geom = _geom_column("MULTIPOLYGON")
    geom_geojson = Column(JSON, nullable=False)
    min_lon = Column(Float, nullable=False, index=True)
    min_lat = Column(Float, nullable=False, index=True)
    max_lon = Column(Float, nullable=False, index=True)
    max_lat = Column(Float, nullable=False, index=True)
    area_sq_m = Column(Float, default=0.0, nullable=False)
    damage_class = Column(String(24), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    probabilities_json = Column(JSON, nullable=False)
    review_status = Column(String(24), default="pending", nullable=False, index=True)
    source_tile = Column(String(64), nullable=True)
    pre_crop_key = Column(String(500), nullable=True)
    post_crop_key = Column(String(500), nullable=True)
    model_version = Column(String(60), nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    reviews = relationship("AnalystReview", back_populates="feature", cascade="all, delete-orphan")


Index("ix_building_features_event_class", BuildingFeature.event_id, BuildingFeature.damage_class)


class AnalystReview(Base):
    __tablename__ = "analyst_reviews"

    id = Column(String(36), primary_key=True, default=_uuid)
    feature_id = Column(Integer, ForeignKey("building_features.id"), nullable=False, index=True)
    reviewer_id = Column(String(36), ForeignKey("users.id"), nullable=True)
    original_class = Column(String(24), nullable=False)
    reviewed_class = Column(String(24), nullable=False)
    notes = Column(Text, default="", nullable=False)
    reviewed_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    feature = relationship("BuildingFeature", back_populates="reviews")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(String(36), primary_key=True, default=_uuid)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=True)
    action = Column(String(80), nullable=False)
    entity_type = Column(String(50), nullable=False)
    entity_id = Column(String(64), nullable=False)
    timestamp = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    metadata_json = Column(JSON, nullable=True)
