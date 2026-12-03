from typing import Any, cast

import pytest

from backend.app import drive, vision


class FakeRequest:
    def __init__(self, value):
        self.value = value

    def execute(self, **_kwargs):
        return self.value


class FakeDriveFiles:
    def get(self, fileId, **_kwargs):
        return FakeRequest(
            {
                "id": fileId,
                "name": "Wedding",
                "mimeType": drive.FOLDER_MIME_TYPE,
            }
        )

    def list(self, q, pageToken=None, **_kwargs):
        parent_id = q.split("'", 2)[1]
        entries = {
            ("public-folder", None): {
                "files": [
                    {
                        "id": "ceremony",
                        "name": "Ceremony",
                        "mimeType": drive.FOLDER_MIME_TYPE,
                    },
                    {
                        "id": "photo-one",
                        "name": "family.jpg",
                        "mimeType": "image/jpeg",
                        "size": "123",
                        "md5Checksum": "abc",
                        "imageMediaMetadata": {"width": 1200, "height": 800},
                    },
                ],
                "nextPageToken": "root-page-2",
            },
            ("public-folder", "root-page-2"): {
                "files": [
                    {
                        "id": "photo-two",
                        "name": "dance.png",
                        "mimeType": "image/png",
                        "size": "456",
                    },
                    {
                        "id": "photo-four",
                        "name": "iphone.heic",
                        "mimeType": "image/heic",
                        "size": "321",
                    },
                    {
                        "id": "unsafe-svg",
                        "name": "unsafe.svg",
                        "mimeType": "image/svg+xml",
                        "size": "100",
                    },
                    {
                        "id": "not-an-image",
                        "name": "notes.txt",
                        "mimeType": "text/plain",
                    },
                ]
            },
            ("ceremony", None): {
                "files": [
                    {
                        "id": "photo-three",
                        "name": "couple.webp",
                        "mimeType": "image/webp",
                        "size": "789",
                    }
                ]
            },
        }
        return FakeRequest(entries.get((parent_id, pageToken), {"files": []}))


class FakeDriveService:
    def files(self):
        return FakeDriveFiles()


def test_public_drive_configuration_requires_key_and_folder(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_DRIVE_FOLDER_ID", raising=False)
    assert drive.public_drive_configured() is False

    monkeypatch.setenv("GOOGLE_API_KEY", "local-api-key")
    monkeypatch.setenv("GOOGLE_DRIVE_FOLDER_ID", "public-folder")
    assert drive.public_drive_configured() is True
    assert drive._configured_folder_id() == "public-folder"


def test_drive_service_uses_api_key_only(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "local-api-key")
    observed = {}

    def fake_build(*args, **kwargs):
        observed["args"] = args
        observed["kwargs"] = kwargs
        return "service"

    monkeypatch.setattr(drive, "build", fake_build)

    assert drive._drive_service() == "service"
    assert observed["args"] == ("drive", "v3")
    assert observed["kwargs"] == {
        "developerKey": "local-api-key",
        "cache_discovery": False,
    }


def test_recursive_drive_scan_handles_nested_folders_and_pages() -> None:
    images = list(
        drive._iter_images(cast(Any, FakeDriveService()), "public-folder")
    )
    by_id = {image["id"]: image for image in images}

    assert set(by_id) == {"photo-one", "photo-two", "photo-three", "photo-four"}
    assert by_id["photo-three"]["relative_path"] == "Wedding/Ceremony/couple.webp"
    assert by_id["photo-two"]["relative_path"] == "Wedding/dance.png"
    assert by_id["photo-four"]["relative_path"] == "Wedding/iphone.heic"
    assert by_id["photo-one"]["imageMediaMetadata"] == {"width": 1200, "height": 800}


def test_index_public_folder_indexes_every_discovered_photo(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "local-api-key")
    monkeypatch.setenv("GOOGLE_DRIVE_FOLDER_ID", "public-folder")
    monkeypatch.setattr(drive, "_drive_service", lambda: cast(Any, FakeDriveService()))
    monkeypatch.setattr(vision, "expire_face_embeddings", lambda: 0)
    monkeypatch.setattr(vision, "get_engine", lambda: object())
    processed_ids = []

    def process(_service, item, *, force_reindex):
        processed_ids.append(item["id"])
        assert force_reindex is False
        return {"status": "processed", "faces": 2}

    monkeypatch.setattr(vision, "process_drive_photo", process)

    totals = drive.index_public_folder()

    assert set(processed_ids) == {"photo-one", "photo-two", "photo-three", "photo-four"}
    assert totals == {
        "discovered": 4,
        "processed": 4,
        "unchanged": 0,
        "duplicates": 0,
        "faces": 8,
        "errors": 0,
    }


def test_index_public_folder_rebuilds_after_listing_and_forces_reprocessing(
    monkeypatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "local-api-key")
    monkeypatch.setenv("GOOGLE_DRIVE_FOLDER_ID", "public-folder")
    monkeypatch.setattr(drive, "_drive_service", lambda: cast(Any, FakeDriveService()))
    monkeypatch.setattr(vision, "expire_face_embeddings", lambda: 0)
    monkeypatch.setattr(vision, "get_engine", lambda: object())
    events = []
    monkeypatch.setattr(vision, "clear_face_index", lambda: events.append("clear") or 3)

    def process(_service, item, *, force_reindex):
        assert force_reindex is True
        events.append(item["id"])
        return {"status": "processed", "faces": 1}

    monkeypatch.setattr(vision, "process_drive_photo", process)

    totals = drive.index_public_folder(rebuild=True)

    assert events[0] == "clear"
    assert set(events[1:]) == {"photo-one", "photo-two", "photo-three", "photo-four"}
    assert totals["processed"] == 4


def test_index_rebuild_does_not_clear_until_drive_listing_succeeds(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "local-api-key")
    monkeypatch.setenv("GOOGLE_DRIVE_FOLDER_ID", "public-folder")
    monkeypatch.setattr(drive, "_drive_service", lambda: cast(Any, FakeDriveService()))
    monkeypatch.setattr(vision, "expire_face_embeddings", lambda: 0)
    monkeypatch.setattr(vision, "get_engine", lambda: object())
    cleared = []

    def failed_listing(*_args):
        yield {"id": "photo-one"}
        raise RuntimeError("Drive listing failed")

    monkeypatch.setattr(drive, "_iter_images", failed_listing)
    monkeypatch.setattr(vision, "clear_face_index", lambda: cleared.append(True))

    with pytest.raises(RuntimeError, match="Drive listing failed"):
        drive.index_public_folder(rebuild=True)

    assert cleared == []


def test_indexing_counts_errors_and_returns_failure_summary(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "local-api-key")
    monkeypatch.setenv("GOOGLE_DRIVE_FOLDER_ID", "public-folder")
    monkeypatch.setattr(drive, "_drive_service", lambda: cast(Any, FakeDriveService()))
    monkeypatch.setattr(vision, "expire_face_embeddings", lambda: 0)
    monkeypatch.setattr(vision, "get_engine", lambda: object())
    monkeypatch.setattr(
        vision,
        "process_drive_photo",
        lambda *_args, **_kwargs: {"status": "error", "faces": 0, "error": "failed"},
    )

    totals = drive.index_public_folder()

    assert totals["discovered"] == 4
    assert totals["errors"] == 4


def test_public_drive_links_encode_file_ids() -> None:
    file_id = "folder/id with space"

    assert drive.photo_preview_url(file_id) == (
        "https://drive.google.com/thumbnail?id=folder%2Fid%20with%20space&sz=w1200"
    )
    assert drive.photo_download_url(file_id) == (
        "https://drive.google.com/uc?export=download&id=folder%2Fid%20with%20space"
    )


def test_folder_id_rejects_unsupported_characters(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_DRIVE_FOLDER_ID", "folder?id=bad")

    with pytest.raises(RuntimeError, match="unsupported characters"):
        drive._configured_folder_id()
