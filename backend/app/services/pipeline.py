"""Service executing assessment jobs and persisting geospatial building features."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from shapely.geometry import mapping

from backend.app.core.config import get_settings
from backend.app.models.db import SessionLocal, is_postgres
from backend.app.models.entities import AssessmentJob, BuildingFeature, Event, ImageryAsset
from backend.app.services.audit import record_audit_log
from backend.app.services.storage import get_storage_path
from ml.src.inference import DamageAssessmentPredictor, run_assessment_pipeline

logger = logging.getLogger(__name__)


@lru_cache
def get_predictor() -> DamageAssessmentPredictor:
    """Load ML models and preprocessing config once per worker process."""
    settings = get_settings()
    return DamageAssessmentPredictor(
        config_path=settings.ML_CONFIG_PATH,
        seg_checkpoint=settings.SEG_CHECKPOINT_PATH,
        damage_checkpoint=settings.DAMAGE_CHECKPOINT_PATH,
    )


def execute_assessment_job(job_id: str) -> None:
    """Run an AssessmentJob end-to-end and update database state at every lifecycle step."""
    settings = get_settings()
    db = SessionLocal()
    try:
        job = db.query(AssessmentJob).filter(AssessmentJob.id == job_id).first()
        if job is None:
            logger.error("Job %s not found.", job_id)
            return

        pre_asset = db.query(ImageryAsset).filter(ImageryAsset.id == job.pre_image_id).first()
        post_asset = db.query(ImageryAsset).filter(ImageryAsset.id == job.post_image_id).first()
        event = db.query(Event).filter(Event.id == job.event_id).first()
        if not pre_asset or not post_asset or not event:
            job.status = "FAILED"
            job.error = "Referenced event or imagery assets do not exist."
            db.commit()
            return

        job.status = "VALIDATING"
        job.started_at = datetime.now(timezone.utc)
        job.error = None
        db.commit()

        pre_path = get_storage_path(pre_asset.object_key)
        post_path = get_storage_path(post_asset.object_key)
        work_dir = Path(settings.STORAGE_ROOT) / "events" / event.id / "jobs" / job.id

        def _on_progress(stage: str, pct: int, tiles_total: int, tiles_done: int) -> None:
            j = db.query(AssessmentJob).filter(AssessmentJob.id == job_id).first()
            if j:
                j.status = stage
                j.progress_percent = pct
                j.tiles_total = tiles_total
                j.tiles_completed = tiles_done
                db.commit()

        predictor = get_predictor()
        result = run_assessment_pipeline(
            pre_raster_path=pre_path,
            post_raster_path=post_path,
            work_dir=work_dir,
            predictor=predictor,
            pre_source_id=pre_asset.id,
            post_source_id=post_asset.id,
            progress_cb=_on_progress,
            save_crops=True,
        )

        # Clear any previous features for this job if retried
        db.query(BuildingFeature).filter(BuildingFeature.job_id == job.id).delete()

        use_postgis = is_postgres()
        storage_root = Path(settings.STORAGE_ROOT).resolve()

        for pred in result["predictions"]:
            geom = pred["geometry"]
            minx, miny, maxx, maxy = geom.bounds
            pre_crop_rel = None
            post_crop_rel = None
            if pred.get("pre_crop_path"):
                pre_crop_rel = str(
                    Path(pred["pre_crop_path"]).resolve().relative_to(storage_root)
                ).replace("\\", "/")
            if pred.get("post_crop_path"):
                post_crop_rel = str(
                    Path(pred["post_crop_path"]).resolve().relative_to(storage_root)
                ).replace("\\", "/")

            geom_val = f"SRID=4326;{geom.wkt}" if use_postgis else geom.wkt
            feat = BuildingFeature(
                event_id=event.id,
                job_id=job.id,
                geom=geom_val,
                geom_geojson=mapping(geom),
                min_lon=float(minx),
                min_lat=float(miny),
                max_lon=float(maxx),
                max_lat=float(maxy),
                area_sq_m=float(pred["area_sq_m"]),
                damage_class=pred["damage_class"],
                confidence=float(pred["confidence"]),
                probabilities_json=pred["probabilities"],
                review_status="pending",
                source_tile=pred["source_tile"],
                pre_crop_key=pre_crop_rel,
                post_crop_key=post_crop_rel,
                model_version=result["model_version"],
            )
            db.add(feat)

        align = result["alignment"]
        job.alignment_info_json = {
            "alignment_method": align.alignment_method,
            "residual_error_px": align.residual_error_px,
            "shift_x_px": align.shift_x_px,
            "shift_y_px": align.shift_y_px,
            "overlap_ratio": align.overlap_ratio,
            "duplicates_removed": result["duplicates_removed"],
            "geometry_quality": result["geometry_quality"],
            "duration_sec": result["duration_sec"],
        }
        job.warnings_json = result["warnings"]
        job.tiles_total = result["tiles_total"]
        job.tiles_completed = result["tiles_completed"]
        job.progress_percent = 100
        job.status = "COMPLETED"
        job.completed_at = datetime.now(timezone.utc)
        event.status = "assessed"
        db.commit()

        record_audit_log(
            db,
            action="assessment_completed",
            entity_type="assessment_job",
            entity_id=job.id,
            metadata={
                "event_id": event.id,
                "buildings_detected": len(result["predictions"]),
                "duration_sec": result["duration_sec"],
                "model_version": result["model_version"],
            },
        )
    except Exception as exc:
        logger.exception("Assessment job %s failed", job_id)
        db.rollback()
        job = db.query(AssessmentJob).filter(AssessmentJob.id == job_id).first()
        if job:
            job.status = "FAILED"
            job.error = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()
