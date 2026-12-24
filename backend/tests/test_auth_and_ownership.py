from __future__ import annotations


def _register_and_login(client, email: str, password: str = "StrongPass123!") -> str:
    r = client.post("/v1/auth/register", json={"email": email, "password": password})
    assert r.status_code == 201
    login = client.post("/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    return login.json()["access_token"]


def test_user_a_cannot_read_start_explain_or_delete_user_b_job(test_env) -> None:
    client, _Session, storage, _enqueued, _settings = test_env
    tok_a = _register_and_login(client, "alice@example.com")
    tok_b = _register_and_login(client, "bob@example.com")

    headers_a = {"Authorization": f"Bearer {tok_a}"}
    headers_b = {"Authorization": f"Bearer {tok_b}"}

    create_resp = client.post(
        "/v1/jobs",
        headers=headers_b,
        json={"filename": "clip.mp4", "content_type": "video/mp4", "consent": True},
    )
    assert create_resp.status_code == 201
    job_b = create_resp.json()["job"]
    storage.put_bytes(job_b["storage_key"], b"0000ftypisomxxxx")

    # User A cannot read, start, get video-url, explain, or delete User B's job
    assert client.get(f"/v1/jobs/{job_b['id']}", headers=headers_a).status_code == 404
    assert client.post(f"/v1/jobs/{job_b['id']}/start", headers=headers_a).status_code == 404
    assert client.get(f"/v1/jobs/{job_b['id']}/video-url", headers=headers_a).status_code == 404
    assert client.post(f"/v1/jobs/{job_b['id']}/explain", headers=headers_a).status_code == 404
    assert client.delete(f"/v1/jobs/{job_b['id']}", headers=headers_a).status_code == 404

    # User A's job list must not include User B's job
    assert client.get("/v1/jobs", headers=headers_a).json()["jobs"] == []

    # User B still owns and can read their job
    assert client.get(f"/v1/jobs/{job_b['id']}", headers=headers_b).status_code == 200


def test_register_rejects_password_over_72_utf8_bytes_cleanly(test_env) -> None:
    client, _Session, _storage, _enqueued, _settings = test_env
    resp = client.post(
        "/v1/auth/register",
        json={"email": "longpw@example.com", "password": "x" * 80},
    )
    assert resp.status_code == 400
    assert "72" in resp.json()["detail"]
