"""Unit and integration tests for GAIAVOX core modules."""

from __future__ import annotations

import csv
import io
import json

import numpy as np
import pytest
from PIL import Image

from src.detect import (
    UploadValidationError,
    run_detection_pipeline,
    validate_uploaded_image,
)
from src.export import (
    records_to_csv_bytes,
    records_to_geojson,
    records_to_geojson_bytes,
)
from src.flood import FLOOD_DISCLAIMER, estimate_flood_region
from src.map_view import generate_simulated_flood_scene
from src.priority import (
    DEFAULT_WEIGHTS,
    classify_tier,
    compute_weighted_score,
    compute_zone_priorities,
)
from src.records import RECORD_COLUMNS, build_detection_records


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    arr = np.full((height, width, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _sample_records():
    raw = [
        {"class": "person", "confidence": 0.91, "bbox": [100, 60, 150, 140]},
        {"class": "boat", "confidence": 0.87, "bbox": [400, 220, 520, 290]},
        {"class": "car", "confidence": 0.78, "bbox": [700, 420, 810, 490]},
    ]
    return build_detection_records(
        raw_detections=raw,
        session_id="test123456",
        frame_id="frame_01",
        model_id="simulated-sample-v1",
        data_provenance="simulated",
        image_width=960,
        image_height=540,
        centre_lat=13.0827,
        centre_lon=80.2707,
        gnss_source="simulated",
        geolocation_method="approximate",
    )


def test_priority_score_and_tiers() -> None:
    """Verify weighted score computation, normalisation, and tier thresholds."""
    assert pytest.approx(sum(DEFAULT_WEIGHTS.values()), rel=1e-6) == 1.0

    full_score, _ = compute_weighted_score(
        {k: 1.0 for k in DEFAULT_WEIGHTS},
        DEFAULT_WEIGHTS,
    )
    assert full_score == 100.0
    assert classify_tier(100.0) == "Critical"
    assert classify_tier(80.0) == "Critical"
    assert classify_tier(79.9) == "High"
    assert classify_tier(60.0) == "High"
    assert classify_tier(59.9) == "Medium"
    assert classify_tier(40.0) == "Medium"
    assert classify_tier(39.9) == "Low"
    assert classify_tier(0.0) == "Low"

    records = _sample_records()
    priorities = compute_zone_priorities(
        records=records,
        flood_severity_overall=0.5,
        flood_mask=None,
        centre_lat=13.0827,
        centre_lon=80.2707,
    )
    assert len(priorities) == 3
    assert all(0.0 <= z.score <= 100.0 for z in priorities)
    assert all("SIMULATED" in z.zone_id for z in priorities)


def test_geojson_validity_and_lon_lat_order() -> None:
    """Verify exported GeoJSON is RFC 7946 FeatureCollection with [lon, lat] Point coordinates."""
    records = _sample_records()
    geojson_dict = records_to_geojson(records, centre_lat=13.0827, centre_lon=80.2707)
    raw_bytes = records_to_geojson_bytes(records, centre_lat=13.0827, centre_lon=80.2707)
    parsed = json.loads(raw_bytes.decode("utf-8"))

    assert geojson_dict["type"] == "FeatureCollection"
    assert parsed["type"] == "FeatureCollection"
    assert len(parsed["features"]) == len(records)

    for rec, feat in zip(records, parsed["features"], strict=True):
        assert feat["type"] == "Feature"
        assert feat["geometry"]["type"] == "Point"
        coords = feat["geometry"]["coordinates"]
        assert coords == [rec.lon, rec.lat]
        # Chennai sanity: lon ~ 80.27, lat ~ 13.08
        assert coords[0] > coords[1]
        assert feat["properties"]["geolocation_method"] == "approximate"
        assert "SIMULATED PLACEMENT" in feat["properties"]["placement_notice"]


def test_csv_schema_and_provenance() -> None:
    """Verify CSV export contains every required schema column and provenance field."""
    records = _sample_records()
    csv_bytes = records_to_csv_bytes(records)
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")))

    assert reader.fieldnames == RECORD_COLUMNS
    rows = list(reader)
    assert len(rows) == len(records)
    for row in rows:
        assert row["geolocation_method"] in {"approximate", "manual"}
        assert row["gnss_source"] in {"unknown", "simulated"}
        assert row["data_provenance"] in {"real", "simulated", "approximate"}
        assert float(row["location_uncertainty_m"]) >= 100.0


def test_upload_validation_rules() -> None:
    """Verify upload validation accepts valid PNGs and rejects bad extensions, sizes, and payloads."""
    valid_png = _make_png_bytes(64, 48)
    arr = validate_uploaded_image(valid_png, "drone_frame.png")
    assert arr.shape == (48, 64, 3)

    with pytest.raises(UploadValidationError):
        validate_uploaded_image(valid_png, "not_an_image.txt")

    with pytest.raises(UploadValidationError):
        validate_uploaded_image(b"", "empty.png")

    with pytest.raises(UploadValidationError):
        validate_uploaded_image(valid_png, "too_big.png", max_bytes=10)

    with pytest.raises(UploadValidationError):
        validate_uploaded_image(b"corrupted-bytes-not-a-jpg", "bad.jpg")


def test_flood_heuristic_and_fallback_pipeline() -> None:
    """Verify flood mask returns heuristic disclaimer and detection pipeline falls back cleanly."""
    scene = generate_simulated_flood_scene()
    flood_est = estimate_flood_region(scene)
    assert flood_est.label == FLOOD_DISCLAIMER
    assert 0.0 <= flood_est.water_coverage_pct <= 100.0
    assert 0.0 <= flood_est.severity_score <= 1.0

    result = run_detection_pipeline(
        image_rgb=scene,
        yolo_session=None,
        yolo_status="offline test",
        is_sample_image=True,
        force_simulated_fallback=True,
    )
    assert result.fallback_tier == "simulated_sample"
    assert result.data_provenance == "simulated"
    assert len(result.detections) > 0
