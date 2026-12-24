from __future__ import annotations

from datetime import datetime, timedelta, timezone

from backend.app.db.models import Job
from backend.app.services.cleanup import cleanup_expired_jobs


def _auth_header(client, email: str = "owner@example.com") -> dict[str, str]:
    client.post("/v1/auth/register", json={"email": email, "password": "Password123!"})
    tok = client.post("/v1/auth/login", json={"email": email, "password": "Password123!"}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def test_requires_consent_and_deletes_upload_derived_and_result(test_env) -> None:
    client, Session, storage, _enqueued, _settings = test_env
    headers = _auth_header(client)

    bad = client.post(
        "/v1/jobs",
        headers=headers,
        json={"filename": "clip.mp4", "content_type": "video/mp4", "consent": False},
    )
    assert bad.status_code == 400

    res = client.post(
        "/v1/jobs",
        headers=headers,
        json={"filename": "clip.mp4", "content_type": "video/mp4", "consent": True},
    )
    assert res.status_code == 201
    data = res.json()
    job_id = data["job"]["id"]
    key = data["job"]["storage_key"]
    assert "fields" in data["upload"]

    storage.put_bytes(key, b"0000ftypisomxxxx")
    derived_key = f"derived/{data['job']['owner_id']}/{job_id}/frame_0.jpg"
    storage.put_bytes(derived_key, b"frame-bytes")

    db = Session()
    row = db.query(Job).filter(Job.id == job_id).first()
    row.result_json = {"status": "ok", "verdict": "likely_authentic", "probability": 0.1}
    db.commit()
    db.close()

    del_resp = client.delete(f"/v1/jobs/{job_id}", headers=headers)
    assert del_resp.status_code == 204
    assert not storage.object_exists(key)
    assert not storage.object_exists(derived_key)
    assert client.get(f"/v1/jobs/{job_id}", headers=headers).status_code == 404


def test_scheduled_24h_expiry_cleanup(test_env) -> None:
    client, Session, storage, _enqueued, _settings = test_env
    headers = _auth_header(client, "expire@example.com")

    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        json={"filename": "old.mp4", "content_type": "video/mp4", "consent": True},
    ).json()["job"]
    r2 = client.post(
        "/v1/jobs",
        headers=headers,
        json={"filename": "fresh.mp4", "content_type": "video/mp4", "consent": True},
    ).json()["job"]

    storage.put_bytes(r1["storage_key"], b"old")
    storage.put_bytes(r2["storage_key"], b"fresh")

    db = Session()
    old_job = db.query(Job).filter(Job.id == r1["id"]).first()
    old_job.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    db.commit()

    removed = cleanup_expired_jobs(db, storage)
    db.close()

    assert removed == 1
    assert not storage.object_exists(r1["storage_key"])
    assert storage.object_exists(r2["storage_key"])
