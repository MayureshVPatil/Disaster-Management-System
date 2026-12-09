"""API, security, worker, database persistence, review, and export integration tests."""

from __future__ import annotations

import importlib
import time
from pathlib import Path

from fastapi.testclient import TestClient


def _build_test_client(tmp_path: Path, monkeypatch) -> TestClient:
    db_file = tmp_path / "test_bda.db"
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("STORAGE_ROOT", str(storage_dir))
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setenv("WORKER_MODE", "local")

    from backend.app.core import config
    from backend.app.models import db
    from backend.app import main

    config.get_settings.cache_clear()
    db.reconfigure_engine(db_url)
    return TestClient(main.app)


def test_api_end_to_end_flow(tmp_path, monkeypatch):
    with _build_test_client(tmp_path, monkeypatch) as client:
        # 1. Health
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # 2. Seed demo event (creates event, AOI, and georeferenced pre/post GeoTIFFs)
        seed_res = client.post("/api/v1/demo/seed")
        assert seed_res.status_code == 201
        seeded = seed_res.json()
        event_id = seeded["event_id"]

        # 3. Reject invalid file upload (security / file-type validation)
        bad_upload = client.post(
            f"/api/v1/events/{event_id}/imagery",
            data={"asset_role": "pre", "acquisition_time": "2026-10-01T00:00:00Z"},
            files={"file": ("exploit.exe", b"not a tiff", "application/octet-stream")},
        )
        assert bad_upload.status_code == 400

        # 4. Queue assessment job
        job_res = client.post(
            f"/api/v1/events/{event_id}/assessments",
            json={
                "pre_image_id": seeded["pre_image_id"],
                "post_image_id": seeded["post_image_id"],
            },
        )
        assert job_res.status_code == 202
        job_id = job_res.json()["job_id"]

        # 5. Wait for background worker completion
        status = None
        for _ in range(60):
            poll = client.get(f"/api/v1/jobs/{job_id}")
            assert poll.status_code == 200
            status = poll.json()["status"]
            if status in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.5)
        assert status == "COMPLETED", f"Job did not complete: {poll.json()}"

        # 6. Query building features & crops
        bldgs = client.get(f"/api/v1/events/{event_id}/buildings")
        assert bldgs.status_code == 200
        fc = bldgs.json()
        assert fc["count"] >= 5
        first_feat = fc["features"][0]
        feat_id = first_feat["id"]

        crop_pre = client.get(f"/api/v1/buildings/{feat_id}/crops/pre")
        assert crop_pre.status_code == 200
        assert crop_pre.headers["content-type"] == "image/png"

        # 7. Analyst review & correction
        rev = client.patch(
            f"/api/v1/buildings/{feat_id}/review",
            json={
                "reviewed_class": "major_damage",
                "review_status": "corrected",
                "notes": "Verified roof collapse on post-event image.",
            },
        )
        assert rev.status_code == 200
        assert rev.json()["damage_class"] == "major_damage"
        assert rev.json()["review_status"] == "corrected"

        # 8. Summary & Hotspots match persisted features
        summary = client.get(f"/api/v1/events/{event_id}/summary").json()
        assert summary["total_buildings"] == fc["count"]
        assert sum(summary["counts_by_class"].values()) == fc["count"]

        spots = client.get(f"/api/v1/events/{event_id}/hotspots?cell_size_m=100")
        assert spots.status_code == 200
        assert len(spots.json()["features"]) >= 1

        # 9. Exports (GeoJSON, CSV, PDF)
        exp_geo = client.get(f"/api/v1/events/{event_id}/export?format=geojson")
        assert exp_geo.status_code == 200
        assert len(exp_geo.json()["features"]) == fc["count"]

        exp_csv = client.get(f"/api/v1/events/{event_id}/export?format=csv")
        assert exp_csv.status_code == 200
        assert "damage_class" in exp_csv.text

        exp_pdf = client.get(f"/api/v1/events/{event_id}/export?format=pdf")
        assert exp_pdf.status_code == 200
        assert exp_pdf.content.startswith(b"%PDF")

        # 10. Audit logs recorded
        logs = client.get(f"/api/v1/events/{event_id}/audit-logs")
        assert logs.status_code == 200
        assert len(logs.json()) >= 3


def test_auth_rbac_and_geotiff_upload(tmp_path, monkeypatch):
    db_file = tmp_path / "test_auth.db"
    storage_dir = tmp_path / "storage_auth"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("STORAGE_ROOT", str(storage_dir))
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("WORKER_MODE", "local")

    from backend.app import main
    from backend.app.api.routes.demo import create_georeferenced_demo_pair
    from backend.app.core import config
    from backend.app.models import db

    config.get_settings.cache_clear()
    db.reconfigure_engine(db_url)

    with TestClient(main.app) as client:
        # Unauthenticated write rejected when AUTH_REQUIRED=true
        unauth = client.post(
            "/api/v1/events",
            json={"title": "Blocked", "hazard_type": "flood", "event_date": "2026-11-01"},
        )
        assert unauth.status_code == 401

        # Register viewer and verify RBAC blocks write
        v_res = client.post(
            "/api/v1/auth/register",
            json={
                "name": "Read Viewer",
                "email": "viewer@example.com",
                "password": "password123",
                "role": "viewer",
            },
        )
        assert v_res.status_code == 201
        v_headers = {"Authorization": f"Bearer {v_res.json()['access_token']}"}
        assert client.get("/api/v1/events", headers=v_headers).status_code == 200
        assert (
            client.post(
                "/api/v1/events",
                json={"title": "Viewer Write", "hazard_type": "flood", "event_date": "2026-11-01"},
                headers=v_headers,
            ).status_code
            == 403
        )

        # Login seeded analyst and upload a real GeoTIFF
        a_res = client.post(
            "/api/v1/auth/login",
            json={"email": "analyst@local.dev", "password": "analyst123"},
        )
        assert a_res.status_code == 200
        a_headers = {"Authorization": f"Bearer {a_res.json()['access_token']}"}

        ev_res = client.post(
            "/api/v1/events",
            json={"title": "Flood Event", "hazard_type": "flood", "event_date": "2026-11-02"},
            headers=a_headers,
        )
        assert ev_res.status_code == 201
        ev_id = ev_res.json()["id"]

        pre_tif, _, _ = create_georeferenced_demo_pair(tmp_path / "src_tifs", size=256)
        with open(pre_tif, "rb") as f:
            up = client.post(
                f"/api/v1/events/{ev_id}/imagery",
                data={
                    "asset_role": "pre",
                    "acquisition_time": "2026-10-25T10:00:00Z",
                    "source": "test_geotiff",
                    "license": "MIT",
                },
                files={"file": ("pre.tif", f, "image/tiff")},
                headers=a_headers,
            )
        assert up.status_code == 201
        asset_id = up.json()["id"]

        prev = client.get(f"/api/v1/events/{ev_id}/imagery/{asset_id}/preview")
        assert prev.status_code == 200
        assert prev.headers["content-type"] == "image/png"
