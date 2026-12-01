"""Tests 16-18: End-to-end API endpoints, corrupt upload handling, and benign repeat suppression."""

import io
from pathlib import Path

import cv2
import pytest

from app import create_app
from dataset.generator import apply_transformation, generate_realistic_crop_photo


@pytest.fixture
def client(tmp_path: Path):
    db_path = tmp_path / "test_api.db"
    app = create_app(db_path=db_path, rebuild_on_startup=True)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _encode_jpg_bytes(img_bgr) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return buf.tobytes()


def test_api_end_to_end_and_error_handling(client):
    # Health check
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.get_json()["embedding_dim"] == 512

    # Reject corrupt upload
    r_bad = client.post(
        "/api/images",
        data={"file": (io.BytesIO(b"corrupt-bytes"), "bad.jpg"), "claim_id": "C_BAD"},
        content_type="multipart/form-data",
    )
    assert r_bad.status_code == 400

    # Upload original image
    orig = generate_realistic_crop_photo(seed=555, crop_type="wheat")
    r1 = client.post(
        "/api/images",
        data={
            "file": (io.BytesIO(_encode_jpg_bytes(orig)), "wheat_orig.jpg"),
            "claim_id": "CLM_A",
            "farmer_id": "FRM_1",
            "plot_id": "PLT_1",
            "season": "Kharif-2026",
            "crop_type": "wheat",
        },
        content_type="multipart/form-data",
    )
    assert r1.status_code == 201
    img1_id = r1.get_json()["image"]["image_id"]

    # Search with benign repeat (same farmer, plot, season -> suppressed from fraud cluster)
    benign_bgr, _ = apply_transformation(orig, "jpeg_recompress", seed=556)
    r_ben = client.post(
        "/api/search",
        data={
            "file": (io.BytesIO(_encode_jpg_bytes(benign_bgr)), "wheat_benign.jpg"),
            "claim_id": "CLM_BENIGN",
            "farmer_id": "FRM_1",
            "plot_id": "PLT_1",
            "season": "Kharif-2026",
            "ann_backend": "exact",
            "policy": "P1",
            "candidate_k": "5",
        },
        content_type="multipart/form-data",
    )
    assert r_ben.status_code == 200
    ben_data = r_ben.get_json()
    assert len(ben_data["results"]) >= 1
    assert ben_data["results"][0]["candidate_image_id"] == img1_id
    assert ben_data["results"][0]["is_benign_repeat_suppressed"] is True

    # Clusters should remain empty because benign repeat was suppressed!
    cl_empty = client.get("/api/clusters").get_json()
    assert len(cl_empty["edges"]) == 0

    # Now search with cropped duplicate from a DIFFERENT farmer/claim -> creates verified edge & cluster!
    crop_bgr, _ = apply_transformation(orig, "crop_50", seed=557)
    r_dup = client.post(
        "/api/search",
        data={
            "file": (io.BytesIO(_encode_jpg_bytes(crop_bgr)), "wheat_crop50.jpg"),
            "claim_id": "CLM_SUSPECT",
            "farmer_id": "FRM_99",
            "plot_id": "PLT_99",
            "season": "Kharif-2026",
            "ann_backend": "hnsw",
            "policy": "P1",
            "candidate_k": "5",
        },
        content_type="multipart/form-data",
    )
    assert r_dup.status_code == 200
    dup_data = r_dup.get_json()
    assert any(m["status"] == "VERIFIED REUSE" for m in dup_data["results"])

    match_id = dup_data["results"][0]["match_id"]
    r_match = client.get(f"/api/matches/{match_id}")
    assert r_match.status_code == 200
    m_json = r_match.get_json()
    assert m_json["ransac_inliers"] >= 15
    assert len(m_json["feature_contributions"]) == 14

    r_exp_csv = client.get("/api/matches/export")
    assert r_exp_csv.status_code == 200
    assert b"match_id" in r_exp_csv.data

    r_exp_json = client.get(f"/api/matches/{match_id}/export")
    assert r_exp_json.status_code == 200
    assert r_exp_json.get_json()["match_id"] == match_id

    r_cl = client.get("/api/clusters")
    assert r_cl.status_code == 200
    assert len(r_cl.get_json()["edges"]) >= 1

    r_dash = client.get("/api/dashboard")
    assert r_dash.status_code == 200
    assert r_dash.get_json()["metrics"]["total_indexed_images"] == 3


def test_batch_upload_and_sha256_embedding_cache(client):
    img_a = generate_realistic_crop_photo(seed=777, crop_type="maize")
    bytes_a = _encode_jpg_bytes(img_a)

    # Batch upload: 2 valid (second is byte-identical -> tests SHA-256 embedding cache) + 1 corrupt
    r_batch = client.post(
        "/api/images/batch",
        data={
            "files": [
                (io.BytesIO(bytes_a), "maize_1.jpg"),
                (io.BytesIO(bytes_a), "maize_1_dup.jpg"),
                (io.BytesIO(b"corrupt-img"), "bad.jpg"),
            ],
            "claim_prefix": "CLM_B",
            "run_search": "false",
        },
        content_type="multipart/form-data",
    )
    assert r_batch.status_code == 200
    b_data = r_batch.get_json()
    assert b_data["total"] == 3
    assert b_data["succeeded"] == 2
    assert b_data["failed"] == 1
    assert b_data["items"][0]["image"]["embedding_cached"] is False
    assert b_data["items"][1]["image"]["embedding_cached"] is True
