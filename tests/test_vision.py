import io
import hashlib
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from googleapiclient.errors import HttpError
from PIL import Image

from backend.app import vision
from backend.app.validation import PairScore, evaluate_pairs


def _photo(file_id: str = "photo-1") -> dict[str, str]:
    return {
        "id": file_id,
        "name": f"{file_id}.jpg",
        "relative_path": f"Wedding/{file_id}.jpg",
        "mimeType": "image/jpeg",
        "size": "120",
        "modifiedTime": "2026-01-01T10:00:00Z",
        "md5Checksum": f"checksum-{file_id}",
    }


def _vector(first: float, second: float = 0.0) -> np.ndarray:
    vector = np.zeros(512, dtype=np.float32)
    vector[:2] = [first, second]
    return vector


def _isolated_database(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(vision, "DATA_DIR", tmp_path)
    monkeypatch.setattr(vision, "DATABASE_PATH", tmp_path / "face-index.sqlite3")


def test_face_database_stores_normalized_embedding_and_photo_relationship(
    monkeypatch, tmp_path
) -> None:
    _isolated_database(monkeypatch, tmp_path)
    vector = _vector(3.0, 4.0)
    face = vision.DetectedFace(
        (1.0, 2.0, 31.0, 42.0),
        0.97,
        vector / 5,
        "usable",
    )

    vision._store_result(_photo(), "sha256-photo", "processed", [face])

    with sqlite3.connect(vision.DATABASE_PATH) as connection:
        photo = connection.execute(
            "SELECT status, face_count FROM indexed_photos WHERE drive_file_id='photo-1'"
        ).fetchone()
        stored = connection.execute(
            "SELECT drive_file_id, face_number, embedding, bbox_json "
            "FROM face_embeddings WHERE drive_file_id='photo-1'"
        ).fetchone()
    assert photo == ("processed", 1)
    assert stored[:2] == ("photo-1", 0)
    stored_vector = np.frombuffer(stored[2], dtype="<f4")
    assert stored_vector[:2] == pytest.approx([0.6, 0.8])
    assert np.linalg.norm(stored_vector) == pytest.approx(1.0)
    assert stored[3] == "[1.0, 2.0, 31.0, 42.0]"


def test_low_quality_detections_keep_photo_face_count_without_storing_embeddings(
    monkeypatch, tmp_path
) -> None:
    _isolated_database(monkeypatch, tmp_path)
    low_quality = vision.DetectedFace((1, 2, 12, 14), 0.81, None, "low_quality")

    vision._store_result(_photo(), "sha256-photo", "low_quality", [low_quality])

    with sqlite3.connect(vision.DATABASE_PATH) as connection:
        photo = connection.execute(
            "SELECT face_count FROM indexed_photos WHERE drive_file_id='photo-1'"
        ).fetchone()
        face = connection.execute(
            "SELECT embedding, quality FROM face_embeddings WHERE drive_file_id='photo-1'"
        ).fetchone()
    assert photo == (1,)
    assert face == (None, "low_quality")


def test_guest_selfie_embedding_rejects_multiple_detected_faces(monkeypatch, tmp_path) -> None:
    image_path = tmp_path / "selfie.jpg"
    image_path.write_bytes(b"test")
    detections = [
        vision.DetectedFace((1, 2, 31, 42), 0.97, _vector(1.0), "usable"),
        vision.DetectedFace((40, 2, 70, 42), 0.95, _vector(0.0, 1.0), "usable"),
    ]

    class FakeEngine:
        def embed_image(self, _path):
            return detections

    monkeypatch.setattr(vision, "get_engine", lambda: FakeEngine())

    with pytest.raises(vision.NoUsableFaces, match="found 2"):
        vision.query_embedding(image_path)


def test_query_embedding_is_l2_normalized(monkeypatch, tmp_path) -> None:
    image_path = tmp_path / "selfie.jpg"
    image_path.write_bytes(b"test")
    face = vision.DetectedFace(
        (1, 2, 31, 42),
        0.97,
        _vector(3.0, 4.0),
        "usable",
    )

    class FakeEngine:
        def embed_image(self, _path):
            return [face]

    monkeypatch.setattr(vision, "get_engine", lambda: FakeEngine())

    embedding = vision.query_embedding(image_path)
    assert embedding[:2] == pytest.approx([0.6, 0.8])
    assert np.linalg.norm(embedding) == pytest.approx(1.0)


def test_unchanged_photo_skips_and_force_reindex_bypasses_skip(monkeypatch, tmp_path) -> None:
    _isolated_database(monkeypatch, tmp_path)
    image = io.BytesIO()
    Image.new("RGB", (4, 4), color=(120, 80, 40)).save(image, format="JPEG")
    image_bytes = image.getvalue()
    photo = _photo()
    photo["size"] = str(len(image_bytes))
    photo["md5Checksum"] = hashlib.md5(image_bytes, usedforsecurity=False).hexdigest()
    vision._store_result(photo, "sha256-photo", "no_faces", [])
    fake_faces = [vision.DetectedFace((1, 2, 31, 42), 0.95, _vector(1, 0), "usable")]

    class FakeEngine:
        def embed_image(self, _path):
            return fake_faces

    class FakeFiles:
        def get_media(self, **_kwargs):
            return object()

    class FakeService:
        def files(self):
            return FakeFiles()

    class FakeDownloader:
        def __init__(self, output, _request, **_kwargs):
            self.output = output

        def next_chunk(self, **_kwargs):
            self.output.write(image_bytes)
            return None, True

    monkeypatch.setattr(vision, "get_engine", lambda: FakeEngine())
    monkeypatch.setattr(vision, "MediaIoBaseDownload", FakeDownloader)

    skipped = vision.process_drive_photo(FakeService(), photo)
    forced = vision.process_drive_photo(FakeService(), photo, force_reindex=True)

    assert skipped["status"] == "unchanged"
    assert forced["status"] == "processed"
    assert forced["faces"] == 1


def test_drive_api_key_is_not_written_to_http_error_logs(monkeypatch, tmp_path, caplog) -> None:
    _isolated_database(monkeypatch, tmp_path)
    monkeypatch.setattr(vision, "get_engine", lambda: object())
    drive_error = HttpError(
        SimpleNamespace(status=403, reason="Forbidden"),
        b"access denied",
        uri="https://www.googleapis.com/drive/v3/files/photo?key=private-api-key",
    )

    def fail_download(*_args, **_kwargs):
        raise drive_error

    monkeypatch.setattr(vision, "_download_drive_image", fail_download)
    result = vision.process_drive_photo(object(), _photo())

    assert result["status"] == "error"
    assert "private-api-key" not in result["error"]
    assert "private-api-key" not in caplog.text
    assert "HTTP 403" in caplog.text


def test_duplicate_content_is_stored_as_alias_without_duplicate_faces(
    monkeypatch, tmp_path
) -> None:
    _isolated_database(monkeypatch, tmp_path)
    original = _photo("photo-1")
    duplicate = _photo("photo-2")
    duplicate["md5Checksum"] = original["md5Checksum"]
    face = vision.DetectedFace((1, 2, 30, 40), 0.9, _vector(1, 0), "usable")
    vision._store_result(original, "original-sha", "processed", [face])

    alias = vision._duplicate_photo(duplicate["id"], duplicate)
    vision._store_result(duplicate, None, "duplicate", [], duplicate_of=alias)

    with sqlite3.connect(vision.DATABASE_PATH) as connection:
        photo = connection.execute(
            "SELECT duplicate_of, face_count FROM indexed_photos WHERE drive_file_id='photo-2'"
        ).fetchone()
        face_count = connection.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE drive_file_id='photo-2'"
        ).fetchone()[0]
    assert alias == "photo-1"
    assert photo == ("photo-1", 0)
    assert face_count == 0


def test_similarity_threshold_filters_and_sorts_face_matches(monkeypatch, tmp_path) -> None:
    _isolated_database(monkeypatch, tmp_path)
    candidates = [
        ("photo-high", _vector(1.0, 0.0)),
        ("photo-low", _vector(0.6, 0.8)),
    ]
    for file_id, vector in candidates:
        face = vision.DetectedFace((0, 0, 30, 30), 0.99, vector, "usable")
        vision._store_result(_photo(file_id), f"sha-{file_id}", "processed", [face])

    results = vision.match_embedding(_vector(1.0, 0.0), threshold=0.8)

    assert len(results) == 1
    assert results[0]["drive_file_id"] == "photo-high"
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_matching_normalizes_stored_embeddings_before_dot_product(
    monkeypatch, tmp_path
) -> None:
    _isolated_database(monkeypatch, tmp_path)
    face = vision.DetectedFace(
        (0, 0, 30, 30),
        0.99,
        _vector(1.0, 0.0),
        "usable",
    )
    vision._store_result(_photo(), "sha-photo", "processed", [face])
    with sqlite3.connect(vision.DATABASE_PATH) as connection:
        connection.execute(
            "UPDATE face_embeddings SET embedding=? WHERE drive_file_id='photo-1'",
            (_vector(3.0, 0.0).astype("<f4").tobytes(),),
        )

    results = vision.match_embedding(_vector(4.0, 0.0), threshold=0.99)

    assert results[0]["similarity"] == pytest.approx(1.0)


def test_matching_excludes_embeddings_from_previous_engine_versions(
    monkeypatch, tmp_path
) -> None:
    _isolated_database(monkeypatch, tmp_path)
    face = vision.DetectedFace(
        (0, 0, 30, 30),
        0.99,
        _vector(1.0, 0.0),
        "usable",
    )
    vision._store_result(_photo(), "sha-photo", "processed", [face])
    with sqlite3.connect(vision.DATABASE_PATH) as connection:
        connection.execute(
            "UPDATE indexed_photos SET engine_version='old-engine' "
            "WHERE drive_file_id='photo-1'"
        )
        connection.execute(
            "UPDATE face_embeddings SET engine_version='old-engine' "
            "WHERE drive_file_id='photo-1'"
        )

    assert vision.match_embedding(_vector(1.0, 0.0), threshold=0.5) == []


def test_configured_similarity_threshold_defaults_to_point_five(monkeypatch) -> None:
    monkeypatch.delenv("WPF_FACE_SIMILARITY_THRESHOLD", raising=False)

    assert vision._threshold() == pytest.approx(0.50)


def test_group_photo_matches_when_any_face_matches_and_returns_photo_once(
    monkeypatch, tmp_path
) -> None:
    _isolated_database(monkeypatch, tmp_path)
    group_photo = _photo("group-wedding-photo")
    faces = [
        vision.DetectedFace((0, 0, 30, 30), 0.99, _vector(0.0, 1.0), "usable"),
        vision.DetectedFace((40, 0, 30, 30), 0.99, _vector(1.0, 0.0), "usable"),
    ]
    vision._store_result(group_photo, "group-sha", "processed", faces)

    results = vision.match_embedding(_vector(1.0, 0.0), threshold=0.9)

    assert len(results) == 1
    assert results[0]["drive_file_id"] == "group-wedding-photo"
    assert results[0]["face_number"] == 1
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_invalid_configured_similarity_threshold_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("WPF_FACE_SIMILARITY_THRESHOLD", "1.5")

    with pytest.raises(vision.VisionUnavailable, match="from 0 to 1"):
        vision._threshold()


def test_arcface_inference_uses_rgb_pixels_and_returns_normalized_embeddings(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("cv2")
    import cv2

    image = np.full((240, 240, 3), (10, 20, 30), dtype=np.uint8)
    detections = np.asarray(
        [[50, 50, 100, 100, 60, 110, 150, 110, 105, 135, 75, 160, 135, 160, 0.99]],
        dtype=np.float32,
    )
    observed = {}

    class FakeDetector:
        def setInputSize(self, _size):
            pass

        def detect(self, _image):
            return None, detections

    class FakeSession:
        def run(self, _outputs, inputs):
            observed["blob"] = inputs["input"]
            return [np.full((1, 512), 2.0, dtype=np.float32)]

    engine = vision.FaceEngine(FakeDetector(), FakeSession(), "input")
    engine.np = np
    engine.cv2 = cv2
    monkeypatch.setattr(engine, "read_image", lambda _path: image)

    faces = engine.embed_image(tmp_path / "photo.jpg")

    assert len(faces) == 1
    assert faces[0].embedding.shape == (512,)
    assert np.linalg.norm(faces[0].embedding) == pytest.approx(1.0)
    assert observed["blob"].shape == (1, 3, 112, 112)
    assert observed["blob"][0, :, 56, 56] == pytest.approx([30.0, 20.0, 10.0])


def test_five_point_alignment_uses_the_arcface_112_template() -> None:
    cv2 = pytest.importorskip("cv2")
    image = np.zeros((240, 240, 3), dtype=np.uint8)
    targets = np.asarray(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )
    landmarks = targets * 2.0 + np.asarray([20.0, 10.0], dtype=np.float32)
    for x, y in landmarks:
        cv2.circle(image, (int(x), int(y)), 2, (255, 255, 255), -1)

    crop = vision.FaceEngine.norm_crop(image, landmarks)
    marked_points = np.argwhere(crop[:, :, 0] > 128)

    for target_x, target_y in targets:
        distances = np.linalg.norm(
            marked_points[:, ::-1] - np.asarray([target_x, target_y]),
            axis=1,
        )
        assert float(distances.min()) < 4.0


def test_missing_arcface_model_fails_without_fallback(monkeypatch, tmp_path) -> None:
    yunet_path = tmp_path / "yunet.onnx"
    yunet_path.write_bytes(b"detector")
    arcface_path = tmp_path / "arcface.onnx"
    monkeypatch.setenv("WPF_YUNET_MODEL_PATH", str(yunet_path))
    monkeypatch.setenv("WPF_ARCFACE_MODEL_PATH", str(arcface_path))

    with pytest.raises(vision.VisionUnavailable, match="Face model not found"):
        vision.FaceEngine.load()


def test_clear_face_index_removes_photo_records_and_embeddings(
    monkeypatch, tmp_path
) -> None:
    _isolated_database(monkeypatch, tmp_path)
    original = _photo("photo-1")
    duplicate = _photo("photo-2")
    duplicate["md5Checksum"] = original["md5Checksum"]
    face = vision.DetectedFace((1, 2, 30, 40), 0.9, _vector(1, 0), "usable")
    vision._store_result(original, "original-sha", "processed", [face])
    alias = vision._duplicate_photo(duplicate["id"], duplicate)
    vision._store_result(duplicate, None, "duplicate", [], duplicate_of=alias)

    assert vision.clear_face_index() == 2
    with sqlite3.connect(vision.DATABASE_PATH) as connection:
        assert connection.execute("SELECT COUNT(*) FROM indexed_photos").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM face_embeddings").fetchone()[0] == 0


def test_validation_reports_false_accept_and_false_reject_rates() -> None:
    pairs = [
        PairScore(0.90, True),
        PairScore(0.75, True),
        PairScore(0.80, False),
        PairScore(0.20, False),
    ]

    report = evaluate_pairs(pairs, configured_threshold=0.85)

    configured = report["configured_threshold"]
    assert configured["true_positive"] == 1
    assert configured["false_negative"] == 1
    assert configured["false_positive"] == 0
    assert configured["false_accept_rate"] == 0
    assert configured["false_reject_rate"] == pytest.approx(0.5)
    assert "do not guarantee" in report["warning"]
