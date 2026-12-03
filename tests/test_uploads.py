from __future__ import annotations

import base64
import io
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import uploads
from backend.app.main import app
from backend.app.middleware import MAX_GALLERY_UPLOAD_REQUEST_BODY_BYTES


client = TestClient(app)


def _payload() -> dict[str, str]:
    image = io.BytesIO()
    Image.new("RGB", (4, 4), color=(150, 100, 80)).save(image, format="JPEG")
    return {
        "filename": r"C:\photos\wedding.jpg",
        "mimeType": "image/jpeg",
        "base64": base64.b64encode(image.getvalue()).decode("ascii"),
    }


def test_gallery_upload_forwards_a_validated_photo(monkeypatch) -> None:
    forwarded: list[dict[str, str]] = []
    monkeypatch.setattr(
        uploads,
        "_forward_upload",
        lambda payload: forwarded.append(payload) or {"status": "success"},
    )

    response = client.post("/api/gallery/upload", json=_payload())

    assert response.status_code == 200
    assert response.json() == {"status": "success"}
    assert forwarded == [
        {
            "filename": "wedding.jpg",
            "mimeType": "image/jpeg",
            "base64": _payload()["base64"],
        }
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mimeType", "image/svg+xml"),
        ("base64", "not-base64"),
    ],
)
def test_gallery_upload_rejects_unsupported_or_invalid_data(
    monkeypatch, field: str, value: str
) -> None:
    monkeypatch.setattr(
        uploads,
        "_forward_upload",
        lambda _payload: pytest.fail("Invalid uploads must not be forwarded"),
    )
    payload = _payload()
    payload[field] = value

    response = client.post("/api/gallery/upload", json=payload)

    assert response.status_code == 422


def test_gallery_upload_rejects_mime_and_extension_mismatches(monkeypatch) -> None:
    monkeypatch.setattr(
        uploads,
        "_forward_upload",
        lambda _payload: pytest.fail("Invalid uploads must not be forwarded"),
    )
    payload = _payload()
    payload["mimeType"] = "image/png"

    response = client.post("/api/gallery/upload", json=payload)

    assert response.status_code == 422


def test_gallery_upload_rejects_non_image_payloads_even_with_image_mime(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        uploads,
        "_forward_upload",
        lambda _payload: pytest.fail("Invalid uploads must not be forwarded"),
    )
    payload = _payload()
    payload["filename"] = "malware.jpg"
    payload["base64"] = base64.b64encode(b"MZ executable").decode("ascii")

    response = client.post("/api/gallery/upload", json=payload)

    assert response.status_code == 422


def test_gallery_upload_enforces_request_body_limit() -> None:
    response = client.post(
        "/api/gallery/upload",
        content=b"x" * (MAX_GALLERY_UPLOAD_REQUEST_BODY_BYTES + 1),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413


def test_forward_upload_posts_json_to_apps_script(monkeypatch) -> None:
    payload = {
        "filename": "wedding.jpg",
        "mimeType": "image/jpeg",
        "base64": base64.b64encode(b"test photo").decode("ascii"),
    }

    def fake_urlopen(request, timeout):
        assert request.full_url == uploads.DEFAULT_APPS_SCRIPT_URL
        assert request.get_method() == "POST"
        assert request.get_header("Content-type") == "application/json"
        assert json.loads(request.data) == payload
        assert timeout == 30
        return io.BytesIO(b'{"status":"success"}')

    monkeypatch.setattr(uploads, "urlopen", fake_urlopen)

    assert uploads._forward_upload(payload) == {"status": "success"}


def test_forward_upload_rejects_non_google_script_override(monkeypatch) -> None:
    monkeypatch.setenv("WPF_APPS_SCRIPT_WEB_APP_URL", "https://example.com/upload")

    with pytest.raises(HTTPException) as error:
        uploads._configured_script_url()

    assert error.value.status_code == 500
