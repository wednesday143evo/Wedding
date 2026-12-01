from __future__ import annotations

import hashlib
import io
import sqlite3
import uuid
import zipfile
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import drive, guest, vision
from backend.app.main import app
from backend.app.middleware import MAX_SELFIE_REQUEST_BODY_BYTES


USER_A = "d98e3e32-e9cc-447c-9028-c1ab27c6f5e1"
USER_B = "ad6551e4-e703-4e1b-8b12-7b6f6329af31"


def _jpeg_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (40, 40), color=(150, 100, 80)).save(output, format="JPEG")
    return output.getvalue()


def _setup_guest(monkeypatch, tmp_path, user_id: str = USER_A) -> TestClient:
    monkeypatch.setattr(guest, "DATA_DIR", tmp_path)
    monkeypatch.setattr(guest, "PRIVACY_DATABASE_PATH", tmp_path / "guest-privacy.sqlite3")
    monkeypatch.setitem(
        app.dependency_overrides,
        guest.authenticate_guest,
        lambda: guest.GuestIdentity(user_id=user_id),
    )
    return TestClient(app)

def _upload(client: TestClient, *, consent: str = "true", token: str = "guest-token"):
    return client.post(
        "/api/matches",
        headers={"Authorization": f"Bearer {token}"},
        data={"consent": consent, "consent_version": guest.CONSENT_VERSION},
        files={"selfie": ("selfie.jpg", _jpeg_bytes(), "image/jpeg")},
    )


def test_anonymous_guest_key_is_required_and_keeps_galleries_private(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(guest, "DATA_DIR", tmp_path)
    monkeypatch.setattr(guest, "PRIVACY_DATABASE_PATH", tmp_path / "guest-privacy.sqlite3")
    client = TestClient(app)
    search_key = "a" * 64
    other_key = "b" * 64
    search_owner = guest.authenticate_guest(f"Bearer {search_key}").user_id
    search_id = guest.create_guest_search(search_owner, guest.CONSENT_VERSION)
    path = f"/api/matches/{search_id}"

    missing_key = client.get(path)
    malformed_key = client.get(path, headers={"Authorization": "Bearer short-key"})
    owner_access = client.get(path, headers={"Authorization": f"Bearer {search_key}"})
    other_guest_access = client.get(path, headers={"Authorization": f"Bearer {other_key}"})

    assert missing_key.status_code == 401
    assert malformed_key.status_code == 401
    assert owner_access.status_code == 200
    assert owner_access.json()["status"] == "queued"
    assert other_guest_access.status_code == 404
    expected_owner = hashlib.sha256(f"wpf-guest-access-v1:{search_key}".encode()).hexdigest()
    assert search_owner == expected_owner

def test_anonymous_guest_can_submit_and_retrieve_public_drive_links(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.setattr(guest, "DATA_DIR", tmp_path)
    monkeypatch.setattr(guest, "PRIVACY_DATABASE_PATH", tmp_path / "guest-privacy.sqlite3")
    monkeypatch.setattr(guest, "_ensure_matching_ready", lambda: None)
    monkeypatch.setattr(vision, "query_embedding", lambda _path: np.asarray([1.0, 0.0]))
    monkeypatch.setattr(
        vision,
        "match_embedding",
        lambda _embedding, threshold: [
            {
                "drive_file_id": "matched-photo",
                "face_number": 0,
                "name": "moment.jpg",
                "relative_path": "Wedding/moment.jpg",
                "similarity": 0.91,
                "content_sha256": "verified-photo-hash",
            }
        ],
    )
    client = TestClient(app)
    access_key = "d" * 64

    submitted = client.post(
        "/api/matches",
        headers={"Authorization": f"Bearer {access_key}"},
        data={"consent": "true", "consent_version": guest.CONSENT_VERSION},
        files={"selfie": ("selfie.jpg", _jpeg_bytes(), "image/jpeg")},
    )

    assert submitted.status_code == 202
    result = client.get(
        f"/api/matches/{submitted.json()['search_id']}",
        headers={"Authorization": f"Bearer {access_key}"},
    )
    assert result.status_code == 200
    assert result.json()["status"] == "completed"
    assert [photo["file_id"] for photo in result.json()["photos"]] == ["matched-photo"]
    photo = result.json()["photos"][0]
    assert photo["view_url"] == (
        "https://drive.google.com/thumbnail?id=matched-photo&sz=w1200"
    )
    assert photo["download_url"] == (
        "https://drive.google.com/uc?export=download&id=matched-photo"
    )
    assert result.json()["download_all_url"] == (
        f"/api/matches/{submitted.json()['search_id']}/photos.zip"
    )
    search_id = submitted.json()["search_id"]
    other_guest = client.get(
        f"/api/matches/{search_id}",
        headers={"Authorization": f"Bearer {'e' * 64}"},
    )
    assert other_guest.status_code == 404
    assert not list(tmp_path.glob("wpf-selfie-*"))


def test_consent_is_required_before_selfie_is_accepted(monkeypatch, tmp_path) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    response = _upload(client, consent="false")

    assert response.status_code == 400
    assert "Consent is required" in response.json()["detail"]
    assert not list(tmp_path.glob("wpf-selfie-*"))


def test_stale_consent_notice_is_rejected(monkeypatch, tmp_path) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    response = client.post(
        "/api/matches",
        headers={"Authorization": "Bearer guest-token"},
        data={"consent": "true", "consent_version": "old-notice"},
        files={"selfie": ("selfie.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 400
    assert "privacy notice changed" in response.json()["detail"].lower()


def test_http_request_body_limit_rejects_oversized_selfies_early() -> None:
    response = TestClient(app).post(
        "/api/matches",
        content=b"x" * (MAX_SELFIE_REQUEST_BODY_BYTES + 1),
        headers={"Content-Type": "multipart/form-data; boundary=not-needed"},
    )
    assert response.status_code == 413


def test_streaming_request_body_limit_rejects_large_body_without_content_length() -> None:
    import asyncio

    body = b"x" * (MAX_SELFIE_REQUEST_BODY_BYTES + 1)
    messages = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/matches",
        "raw_path": b"/api/matches",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"multipart/form-data; boundary=test")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    asyncio.run(app(scope, receive, send))

    response_start = next(message for message in sent if message["type"] == "http.response.start")
    response_body = b"".join(
        message.get("body", b"")
        for message in sent
        if message["type"] == "http.response.body"
    )
    assert response_start["status"] == 413
    assert b"10 MB or smaller" in response_body


def test_selfie_file_size_limit_rejects_upload_and_removes_temporary_file(
    monkeypatch, tmp_path
) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    monkeypatch.setattr(guest, "_ensure_matching_ready", lambda: None)
    response = client.post(
        "/api/matches",
        headers={"Authorization": "Bearer guest-token"},
        data={"consent": "true", "consent_version": guest.CONSENT_VERSION},
        files={
            "selfie": (
                "oversized.jpg",
                b"x" * (guest.MAX_SELFIE_BYTES + 1),
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 413
    assert "10 MB or smaller" in response.json()["detail"]
    assert not list(tmp_path.glob("wpf-selfie-*"))


def test_bad_selfie_is_rejected_and_temporary_file_removed(monkeypatch, tmp_path) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    monkeypatch.setattr(guest, "_ensure_matching_ready", lambda: None)
    response = client.post(
        "/api/matches",
        headers={"Authorization": "Bearer guest-token"},
        data={"consent": "true", "consent_version": guest.CONSENT_VERSION},
        files={"selfie": ("not-image.jpg", b"not an image", "image/jpeg")},
    )

    assert response.status_code == 422
    assert "valid, decodable" in response.json()["detail"]
    assert not list(tmp_path.glob("wpf-selfie-*"))


def test_guest_search_rate_limit_returns_retry_after(monkeypatch, tmp_path) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    monkeypatch.setattr(guest, "_ensure_matching_ready", lambda: None)
    monkeypatch.setattr(vision, "query_embedding", lambda _path: np.asarray([1.0, 0.0]))
    monkeypatch.setattr(vision, "match_embedding", lambda _embedding, threshold: [])

    responses = [_upload(client) for _ in range(guest.MAX_SEARCHES_PER_MINUTE)]
    limited = _upload(client)

    assert all(response.status_code == 202 for response in responses)
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "60"
    assert "wait a minute" in limited.json()["detail"].lower()
    assert not list(tmp_path.glob("wpf-selfie-*"))


def test_matching_search_is_private_to_the_verified_guest_and_selfie_is_deleted(
    monkeypatch, tmp_path
) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    monkeypatch.setattr(guest, "_ensure_matching_ready", lambda: None)
    monkeypatch.setattr(vision, "query_embedding", lambda _path: np.asarray([1.0, 0.0]))
    monkeypatch.setattr(
        vision,
        "match_embedding",
        lambda _embedding, threshold: [
            {
                "drive_file_id": "matched-photo",
                "face_number": 2,
                "name": "dance.jpg",
                "relative_path": "Wedding/Reception/dance.jpg",
                "similarity": 0.83,
            }
        ],
    )

    submitted = _upload(client)
    assert submitted.status_code == 202
    queued = submitted.json()
    assert queued["status"] == "queued"
    assert not list(tmp_path.glob("wpf-selfie-*"))

    completed = client.get(
        f"/api/matches/{queued['search_id']}",
        headers={"Authorization": "Bearer guest-token"},
    )
    payload = completed.json()
    assert completed.status_code == 200
    assert payload["status"] == "completed"
    assert payload["threshold"] == pytest.approx(0.50)
    assert [photo["file_id"] for photo in payload["photos"]] == ["matched-photo"]
    assert payload["photos"][0]["similarity_score"] == pytest.approx(0.83)
    assert payload["photos"][0]["view_url"] == (
        "https://drive.google.com/thumbnail?id=matched-photo&sz=w1200"
    )
    assert payload["photos"][0]["preview_url"] == payload["photos"][0]["view_url"]
    assert payload["photos"][0]["download_url"] == (
        "https://drive.google.com/uc?export=download&id=matched-photo"
    )
    assert payload["download_all_url"] == (
        f"/api/matches/{queued['search_id']}/photos.zip"
    )

    monkeypatch.setitem(app.dependency_overrides, guest.authenticate_guest, lambda: guest.GuestIdentity(user_id=USER_B))
    other_guest = client.get(
        f"/api/matches/{queued['search_id']}",
        headers={"Authorization": "Bearer other-guest-token"},
    )
    assert other_guest.status_code == 404


def test_completed_search_with_no_face_above_threshold_returns_empty_photos(
    monkeypatch, tmp_path
) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    monkeypatch.setattr(guest, "_ensure_matching_ready", lambda: None)
    monkeypatch.setattr(vision, "query_embedding", lambda _path: np.asarray([1.0, 0.0]))
    monkeypatch.setattr(vision, "match_embedding", lambda _embedding, threshold: [])

    submitted = _upload(client)
    search_id = submitted.json()["search_id"]
    completed = client.get(
        f"/api/matches/{search_id}",
        headers={"Authorization": "Bearer guest-token"},
    )

    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"
    assert completed.json()["photos"] == []


def test_guest_can_download_only_their_matched_photos_as_a_zip(
    monkeypatch, tmp_path
) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    search_id = guest.create_guest_search(USER_A, guest.CONSENT_VERSION)
    matches = [
        {
            "drive_file_id": "photo-one",
            "face_number": 0,
            "name": "one.jpg",
            "relative_path": "Wedding/one.jpg",
            "content_sha256": "sha-photo-one",
            "similarity": 0.9,
        },
        {
            "drive_file_id": "photo-two",
            "face_number": 1,
            "name": "two.png",
            "relative_path": "Wedding/two.png",
            "content_sha256": "sha-photo-two",
            "similarity": 0.8,
        },
    ]
    guest.store_search_matches(search_id, USER_A, matches, 0.45)

    class Request:
        def __init__(self, file_id):
            self.file_id = file_id

        def execute(self, **_kwargs):
            return {
                "id": self.file_id,
                "name": f"{self.file_id}.jpg",
                "mimeType": "image/jpeg",
                "size": str(len(self.file_id)),
            }

    class Files:
        def get(self, fileId, **_kwargs):
            return Request(fileId)

    class Service:
        def files(self):
            return Files()

    def fake_download(_service, metadata, destination, *, max_bytes):
        contents = metadata["id"].encode()
        assert len(contents) <= max_bytes
        destination.write_bytes(contents)
        return f"sha-{metadata['id']}"

    monkeypatch.setattr(drive, "_drive_service", lambda: Service())
    monkeypatch.setattr(vision, "_download_drive_image", fake_download)

    response = client.get(
        f"/api/matches/{search_id}/photos.zip",
        headers={"Authorization": "Bearer guest-token"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert response.headers["cache-control"].startswith("private, no-store")
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.namelist() == ["0001-photo-one.jpg", "0002-photo-two.jpg"]
        assert archive.read("0001-photo-one.jpg") == b"photo-one"
        assert archive.read("0002-photo-two.jpg") == b"photo-two"
    assert not list(tmp_path.glob("wpf-public-gallery-*"))

    monkeypatch.setitem(
        app.dependency_overrides,
        guest.authenticate_guest,
        lambda: guest.GuestIdentity(user_id=USER_B),
    )
    unauthorized = client.get(
        f"/api/matches/{search_id}/photos.zip",
        headers={"Authorization": "Bearer other-guest-token"},
    )
    assert unauthorized.status_code == 404


def test_gallery_zip_limit_is_checked_before_drive_access(monkeypatch, tmp_path) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    search_id = guest.create_guest_search(USER_A, guest.CONSENT_VERSION)
    matches = [
        {
            "drive_file_id": f"photo-{index}",
            "face_number": 0,
            "name": f"photo-{index}.jpg",
            "relative_path": f"Wedding/photo-{index}.jpg",
            "content_sha256": f"sha-{index}",
            "similarity": 0.9,
        }
        for index in range(guest.MAX_GALLERY_ZIP_PHOTOS + 1)
    ]
    guest.store_search_matches(search_id, USER_A, matches, 0.45)
    monkeypatch.setattr(
        drive,
        "_drive_service",
        lambda: pytest.fail("Photo-count limit must be checked before accessing Drive"),
    )

    response = client.get(
        f"/api/matches/{search_id}/photos.zip",
        headers={"Authorization": "Bearer guest-token"},
    )

    assert response.status_code == 413
    assert "individually" in response.json()["detail"]
    assert not list(tmp_path.glob("wpf-public-gallery-*"))


def test_guest_can_delete_search_and_consent_records(monkeypatch, tmp_path) -> None:
    client = _setup_guest(monkeypatch, tmp_path)
    guest.create_guest_search(USER_A, guest.CONSENT_VERSION)

    response = client.delete(
        "/api/privacy/my-data",
        headers={"Authorization": "Bearer guest-token"},
    )
    assert response.status_code == 200
    assert response.json()["deleted_searches"] == 1
    assert response.json()["deleted_consent_records"] == 1
    with sqlite3.connect(guest.PRIVACY_DATABASE_PATH) as connection:
        assert connection.execute("SELECT COUNT(*) FROM guest_searches").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM guest_consents").fetchone()[0] == 0


def test_embedding_retention_expires_face_vectors(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(vision, "DATA_DIR", tmp_path)
    monkeypatch.setattr(vision, "DATABASE_PATH", tmp_path / "face-index.sqlite3")
    monkeypatch.setenv("WPF_FACE_EMBEDDING_RETENTION_DAYS", "1")
    embedding = np.zeros(512, dtype=np.float32)
    embedding[0] = 1.0
    face = vision.DetectedFace((0, 0, 40, 40), 0.98, embedding, "usable")
    photo = {
        "id": "old-photo",
        "name": "old.jpg",
        "relative_path": "Wedding/old.jpg",
        "size": "12",
    }
    vision._store_result(photo, "sha", "processed", [face])
    old_date = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    with sqlite3.connect(vision.DATABASE_PATH) as connection:
        connection.execute(
            "UPDATE face_embeddings SET created_at=? WHERE drive_file_id='old-photo'",
            (old_date,),
        )

    assert vision.expire_face_embeddings() == 1
    with sqlite3.connect(vision.DATABASE_PATH) as connection:
        status = connection.execute(
            "SELECT status,face_count FROM indexed_photos WHERE drive_file_id='old-photo'"
        ).fetchone()
        count = connection.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE drive_file_id='old-photo'"
        ).fetchone()[0]
    assert status == ("expired", 0)
    assert count == 0
