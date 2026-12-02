from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_endpoint_returns_service_status() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "wedding-photo-finder-api",
    }


def test_root_serves_frontend_shell() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "Your moments" in response.text
    assert 'href="/favicon.svg"' in response.text


def test_guest_frontend_opens_on_selfie_upload_without_phone_or_otp() -> None:
    page = client.get("/")
    script = client.get("/app.js")

    assert page.status_code == 200
    assert '<form class="flow-panel" id="selfie-form">' in page.text
    assert 'id="phone-number"' not in page.text
    assert 'id="otp-code"' not in page.text
    assert "Send verification code" not in page.text
    assert "createGuestAccessKey" in script.text
    assert "supabaseAuth" not in script.text
    assert "/auth/v1/" not in script.text


def test_guest_frontend_supports_camera_capture_and_single_face_selfies() -> None:
    page = client.get("/")

    assert page.status_code == 200
    assert 'id="open-selfie-camera"' in page.text
    assert 'id="capture-selfie"' in page.text
    assert 'id="selfie-camera"' in page.text
    assert 'id="selfie-file"' in page.text
    assert "group selfies cannot be matched" in " ".join(page.text.split())


def test_guest_gallery_has_explicit_photo_download_controls() -> None:
    page = client.get("/")
    script = client.get("/app.js")

    assert page.status_code == 200
    assert 'id="gallery-download-all"' in page.text
    assert "Download photo ↓" in script.text
    assert "photo.download_url" in script.text
    assert "downloadGalleryZip" in script.text
    assert "photo-preview-image" in page.text
    assert "publicly on Google Drive" in page.text


def test_gallery_upload_uses_same_origin_backend_proxy() -> None:
    script = client.get("/app.js")

    assert script.status_code == 200
    assert 'new URL("/api/gallery/upload", apiBaseUrl)' in script.text
    assert "script.google.com/macros/" not in script.text


def test_favicon_is_served() -> None:
    response = client.get("/favicon.svg")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert "<svg" in response.text


def test_frontend_images_are_served() -> None:
    response = client.get("/images/haldi.jpg")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/jpeg")


def test_public_configuration_does_not_enable_unavailable_matching() -> None:
    response = client.get("/config")

    assert response.status_code == 200
    assert response.json()["matching_enabled"] is False


def test_public_configuration_reports_missing_ai_dependencies(monkeypatch) -> None:
    from backend.app import vision

    monkeypatch.setattr(
        vision,
        "model_status",
        lambda: {
            "ready": False,
            "detector": {"available": True},
            "recognizer": {"available": True},
            "dependencies_available": False,
        },
    )
    monkeypatch.setattr(
        vision,
        "database_status",
        lambda: {"embedding_count": 0},
    )
    response = client.get("/config")

    assert response.status_code == 200
    assert response.json()["matching_enabled"] is False
    assert "AI dependencies are missing" in response.json()["matching_reason"]
    assert "backend/requirements-ai.txt" in response.json()["matching_reason"]


def test_public_configuration_reports_empty_face_index(monkeypatch) -> None:
    from backend.app import vision

    monkeypatch.setenv("GOOGLE_API_KEY", "local-test-key")
    monkeypatch.setenv("GOOGLE_DRIVE_FOLDER_ID", "public-folder")
    monkeypatch.setattr(
        vision,
        "model_status",
        lambda: {
            "ready": True,
            "detector": {"available": True},
            "recognizer": {"available": True},
            "dependencies_available": True,
        },
    )
    monkeypatch.setattr(
        vision,
        "database_status",
        lambda: {"embedding_count": 0},
    )

    response = client.get("/config")

    assert response.status_code == 200
    assert response.json()["matching_enabled"] is False
    assert response.json()["matching_reason"] == (
        "Wedding photographs have not been indexed yet."
    )


def test_public_configuration_does_not_expose_obsolete_auth_settings(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co/")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "public-anon-key")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "must-not-be-exposed")
    monkeypatch.setenv("GOOGLE_API_KEY", "must-not-be-exposed-api-key")
    monkeypatch.setenv("GOOGLE_DRIVE_FOLDER_ID", "public-folder")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "obsolete-secret")
    monkeypatch.setenv("WEDDING_BRIDE_NAME", "Asha")

    response = client.get("/config")
    payload = response.json()

    assert "otp_configured" not in payload
    assert "supabase_url" not in payload
    assert "supabase_anon_key" not in payload
    assert "public-anon-key" not in response.text
    assert "must-not-be-exposed" not in response.text
    assert "obsolete-secret" not in response.text
    assert payload["wedding"]["bride_name"] == "Asha"
    assert payload["wedding"]["groom_name"] is None


def test_admin_and_oauth_routes_and_ui_are_removed() -> None:
    for path in (
        "/admin",
        "/admin.css",
        "/admin.js",
        "/api/admin/session",
        "/api/admin/drive/status",
        "/api/admin/drive/oauth/start",
        "/api/admin/drive/oauth/callback",
    ):
        response = client.get(path)
        assert response.status_code == 404, path
    assert client.post("/api/admin/drive/oauth/start").status_code == 404
