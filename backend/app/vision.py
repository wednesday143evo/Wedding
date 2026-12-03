import hashlib
import hmac
import importlib.util
import json
import logging
import os
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

from backend.app.image_formats import (
    ImageValidationError,
    SUPPORTED_PIL_FORMATS,
    register_heif_support,
    validate_image_file,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "face"
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "face-index.sqlite3"
DATABASE_SCHEMA_VERSION = 1
ENGINE_VERSION = "yunet-arcface-resnet100-onnx-v3"
ARCFACE_EMBEDDING_SIZE = 512
MAX_IMAGE_DOWNLOAD_BYTES = 80 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
DETECTION_MAX_SIDE = int(os.getenv("WPF_FACE_DETECTION_MAX_SIDE", "1920"))
MIN_FACE_PIXELS = int(os.getenv("WPF_FACE_MIN_SIZE", "40"))
DETECTION_SCORE_THRESHOLD = float(os.getenv("WPF_FACE_DETECTION_SCORE", "0.7"))
_engine_lock = threading.Lock()
_engine: "FaceEngine | None" = None


class VisionUnavailable(RuntimeError):
    """The local recognition runtime or approved model assets are unavailable."""


class ImageProcessingError(ValueError):
    """An image could not be decoded or was outside safe processing limits."""


class NoUsableFaces(ValueError):
    """The image contained no faces suitable for reliable embedding."""


@dataclass(frozen=True)
class DetectedFace:
    bbox: tuple[float, float, float, float]
    score: float
    embedding: Any
    quality: str


def _threshold() -> float:
    try:
        value = float(os.getenv("WPF_FACE_SIMILARITY_THRESHOLD", "0.50"))
    except ValueError as error:
        raise VisionUnavailable(
            "WPF_FACE_SIMILARITY_THRESHOLD must be a number from 0 to 1."
        ) from error
    if not 0.0 <= value <= 1.0:
        raise VisionUnavailable("WPF_FACE_SIMILARITY_THRESHOLD must be from 0 to 1.")
    return value


class FaceEngine:
    def __init__(
        self,
        detector: Any,
        session: Any,
        input_name: str,
        max_detection_side: int = DETECTION_MAX_SIDE,
        min_face_pixels: int = MIN_FACE_PIXELS,
    ) -> None:
        self.detector = detector
        self.session = session
        self.input_name = input_name
        self.max_detection_side = max_detection_side
        self.min_face_pixels = min_face_pixels
        self._inference_lock = threading.Lock()
        self.np: Any = None
        self.cv2: Any = None

    @staticmethod
    def norm_crop(image: Any, landmarks: Any, image_size: int = 112) -> Any:
        """Align YuNet's five landmark points to the ArcFace template."""
        import cv2
        import numpy as np

        scale = float(image_size) / 112.0
        destination = np.asarray(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        ) * scale
        matrix, _ = cv2.estimateAffinePartial2D(
            np.asarray(landmarks, dtype=np.float32),
            destination,
            method=cv2.LMEDS,
        )
        if matrix is None:
            raise ValueError("Could not estimate face alignment transform.")
        return cv2.warpAffine(
            image,
            matrix,
            (image_size, image_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    @classmethod
    def load(cls) -> "FaceEngine":
        yunet_path = Path(
            os.getenv(
                "WPF_YUNET_MODEL_PATH",
                str(MODEL_DIR / "face_detection_yunet_2023mar.onnx"),
            )
        )
        arcface_path = Path(
            os.getenv(
                "WPF_ARCFACE_MODEL_PATH",
                str(MODEL_DIR / "arcfaceresnet100-8.onnx"),
            )
        )
        for path in (yunet_path, arcface_path):
            if not path.is_file():
                raise VisionUnavailable(
                    f"Face model not found: {path}. "
                    "Run `py -3.12 tools/download_face_models.py`."
                )
        try:
            import cv2
            import numpy as np
            import onnxruntime as ort
        except ImportError as error:
            raise VisionUnavailable(
                "AI dependencies are missing. Install `backend/requirements-ai.txt` in the active environment."
            ) from error

        try:
            detector = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (320, 320),
                DETECTION_SCORE_THRESHOLD,
                0.3,
                5000,
                cv2.dnn.DNN_BACKEND_OPENCV,
                cv2.dnn.DNN_TARGET_CPU,
            )
            session = ort.InferenceSession(
                str(arcface_path),
                providers=["CPUExecutionProvider"],
                sess_options=cls._session_options(ort),
            )
            inputs = session.get_inputs()
            if len(inputs) != 1:
                raise VisionUnavailable("ArcFace ONNX model must have exactly one input.")
            if (
                len(inputs[0].shape) != 4
                or tuple(inputs[0].shape[1:]) != (3, 112, 112)
            ):
                raise VisionUnavailable(
                    f"Unsupported ArcFace input shape {inputs[0].shape}; expected NCHW 1x3x112x112."
                )
            outputs = session.get_outputs()
            if (
                len(outputs) != 1
                or len(outputs[0].shape) != 2
                or outputs[0].shape[-1] != ARCFACE_EMBEDDING_SIZE
            ):
                raise VisionUnavailable(
                    "ArcFace ONNX model must return one 512-dimensional face embedding."
                )
            engine = cls(detector, session, inputs[0].name)
            engine.np = np
            engine.cv2 = cv2
            engine._verify_model_outputs()
            return engine
        except VisionUnavailable:
            raise
        except Exception as error:
            logger.exception("Could not load the local face-recognition models")
            raise VisionUnavailable(f"Could not load the face models: {error}") from error

    @staticmethod
    def _session_options(ort: Any) -> Any:
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = max(
            1, int(os.getenv("WPF_FACE_CPU_THREADS", str(max(1, (os.cpu_count() or 2) // 2))))
        )
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = True
        return options

    def _verify_model_outputs(self) -> None:
        np = self.np
        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        outputs = self.session.run(None, {self.input_name: dummy})
        if (
            len(outputs) != 1
            or outputs[0].size != ARCFACE_EMBEDDING_SIZE
            or not np.isfinite(outputs[0]).all()
        ):
            raise VisionUnavailable("ArcFace model returned an invalid 512-dimensional embedding.")

    def read_image(self, image_path: Path) -> Any:
        try:
            from PIL import Image, ImageOps, UnidentifiedImageError
        except ImportError as error:
            raise VisionUnavailable(
                "Pillow is missing. Install `backend/requirements-ai.txt`."
            ) from error

        try:
            register_heif_support()
        except ImageValidationError as error:
            raise VisionUnavailable(str(error)) from error

        try:
            with Image.open(image_path) as source:
                if (source.format or "").upper() not in SUPPORTED_PIL_FORMATS:
                    raise ImageProcessingError("Drive file is not a supported image format.")
                width, height = source.size
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    raise ImageProcessingError(
                        f"Image dimensions {width}x{height} exceed the safe 50-megapixel limit."
                    )
                oriented = ImageOps.exif_transpose(source)
                oriented.load()
                rgb = oriented.convert("RGB")
            image = self.cv2.cvtColor(self.np.asarray(rgb), self.cv2.COLOR_RGB2BGR)
            max_side = max(image.shape[:2])
            if max_side > self.max_detection_side:
                scale = self.max_detection_side / max_side
                target = (
                    max(1, round(image.shape[1] * scale)),
                    max(1, round(image.shape[0] * scale)),
                )
                image = self.cv2.resize(image, target, interpolation=self.cv2.INTER_AREA)
            return image
        except ImageProcessingError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as error:
            raise ImageProcessingError("Drive file is not a valid, decodable image.") from error

    def embed_image(self, image_path: Path) -> list[DetectedFace]:
        with self._inference_lock:
            return self._embed_image(image_path)

    def _embed_image(self, image_path: Path) -> list[DetectedFace]:
        image = self.read_image(image_path)
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, detections = self.detector.detect(image)
        if detections is None or len(detections) == 0:
            return []

        found: list[DetectedFace] = []
        np = self.np
        cv2 = self.cv2
        for detection in detections:
            x, y, box_width, box_height = map(float, detection[:4])
            confidence = float(detection[14])
            if box_width < self.min_face_pixels or box_height < self.min_face_pixels:
                found.append(
                    DetectedFace(
                        (x, y, x + box_width, y + box_height),
                        confidence,
                        None,
                        "low_quality",
                    )
                )
                continue
            landmarks = np.asarray(detection[4:14], dtype=np.float32).reshape(5, 2)
            try:
                aligned = self.norm_crop(image, landmarks, image_size=112)
            except Exception:
                logger.exception("Could not align a detected face")
                found.append(
                    DetectedFace(
                        (x, y, x + box_width, y + box_height),
                        confidence,
                        None,
                        "low_quality",
                    )
                )
                continue
            if aligned.shape != (112, 112, 3) or not np.isfinite(aligned).all():
                found.append(
                    DetectedFace(
                        (x, y, x + box_width, y + box_height),
                        confidence,
                        None,
                        "low_quality",
                    )
                )
                continue
            # The pinned original MXNet ONNX embeds normalization and expects RGB pixels.
            blob = cv2.dnn.blobFromImage(
                aligned,
                scalefactor=1.0,
                size=(112, 112),
                mean=(0.0, 0.0, 0.0),
                swapRB=True,
            )
            try:
                outputs = self.session.run(None, {self.input_name: blob})
            except Exception as error:
                raise VisionUnavailable(f"ArcFace ONNX inference failed: {error}") from error
            if len(outputs) != 1 or outputs[0].size != ARCFACE_EMBEDDING_SIZE:
                raise VisionUnavailable(
                    "ArcFace ONNX model returned no valid 512-dimensional face embedding."
                )
            vector = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vector))
            if not np.isfinite(vector).all() or norm <= 1e-12:
                raise VisionUnavailable("ArcFace produced an invalid face embedding.")
            vector /= norm
            found.append(
                DetectedFace(
                    (x, y, x + box_width, y + box_height),
                    confidence,
                    vector,
                    "usable",
                )
            )
        return found


def get_engine() -> FaceEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = FaceEngine.load()
    return _engine


def model_status() -> dict[str, Any]:
    threshold = _threshold()
    yunet_path = Path(
        os.getenv(
            "WPF_YUNET_MODEL_PATH",
            str(MODEL_DIR / "face_detection_yunet_2023mar.onnx"),
        )
    )
    arcface_path = Path(
        os.getenv(
            "WPF_ARCFACE_MODEL_PATH",
            str(MODEL_DIR / "arcfaceresnet100-8.onnx"),
        )
    )
    dependencies_available = all(
        importlib.util.find_spec(module) is not None
        for module in ("cv2", "numpy", "onnxruntime", "PIL")
    )
    return {
        "engine_version": ENGINE_VERSION,
        "configured_threshold": threshold,
        "detector": {
            "name": "OpenCV Zoo YuNet",
            "license": "MIT",
            "path": str(yunet_path),
            "available": yunet_path.is_file(),
        },
        "recognizer": {
            "name": "ONNX Model Zoo ArcFace ResNet100",
            "license": "Apache-2.0",
            "runtime": "ONNX Runtime CPUExecutionProvider",
            "path": str(arcface_path),
            "available": arcface_path.is_file(),
        },
        "face_alignment": "OpenCV affine five-point YuNet landmark alignment",
        "dependencies_available": dependencies_available,
        "ready": yunet_path.is_file() and arcface_path.is_file() and dependencies_available,
    }


def initialize_database() -> None:
    DATA_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(DATA_DIR, 0o700)
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        connection.execute("PRAGMA secure_delete=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS indexed_photos (
                drive_file_id TEXT PRIMARY KEY,
                drive_md5 TEXT,
                content_sha256 TEXT,
                modified_time TEXT,
                size_bytes INTEGER,
                name TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                status TEXT NOT NULL,
                face_count INTEGER NOT NULL DEFAULT 0,
                duplicate_of TEXT REFERENCES indexed_photos(drive_file_id),
                error TEXT,
                engine_version TEXT,
                indexed_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS indexed_photos_md5_idx
                ON indexed_photos(drive_md5);
            CREATE INDEX IF NOT EXISTS indexed_photos_status_idx
                ON indexed_photos(status);
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                drive_file_id TEXT NOT NULL REFERENCES indexed_photos(drive_file_id)
                    ON DELETE CASCADE,
                face_number INTEGER NOT NULL,
                embedding BLOB,
                bbox_json TEXT NOT NULL,
                detector_score REAL NOT NULL,
                quality TEXT NOT NULL,
                engine_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(drive_file_id, face_number)
            );
            CREATE INDEX IF NOT EXISTS face_embeddings_photo_idx
                ON face_embeddings(drive_file_id);
            CREATE TABLE IF NOT EXISTS validation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                threshold REAL NOT NULL,
                pair_count INTEGER NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            PRAGMA user_version=1;
            """
        )
        connection.commit()
    finally:
        connection.close()
    try:
        os.chmod(DATABASE_PATH, 0o600)
        wal_path = Path(str(DATABASE_PATH) + "-wal")
        if wal_path.exists():
            os.chmod(wal_path, 0o600)
    except OSError:
        logger.warning("Could not set private database permissions on this platform")


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    initialize_database()
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA secure_delete=ON")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=30000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def clear_face_index() -> int:
    initialize_database()
    with _connect() as connection:
        photo_count = int(
            connection.execute("SELECT COUNT(*) FROM indexed_photos").fetchone()[0]
        )
        connection.execute("DELETE FROM face_embeddings")
        connection.execute("DELETE FROM indexed_photos WHERE duplicate_of IS NOT NULL")
        connection.execute("DELETE FROM indexed_photos")
    return photo_count


def _fingerprint(item: dict[str, Any]) -> str:
    return str(item.get("md5Checksum") or f"{item.get('size', '')}:{item.get('modifiedTime', '')}")


def _existing_fingerprint(
    drive_file_id: str,
) -> tuple[str | None, str | None, str | None]:
    with _connect() as connection:
        row = connection.execute(
            "SELECT drive_md5, size_bytes, modified_time, status, engine_version "
            "FROM indexed_photos WHERE drive_file_id=?",
            (drive_file_id,),
        ).fetchone()
    if not row:
        return None, None, None
    checksum = row["drive_md5"]
    fallback = f"{row['size_bytes'] or ''}:{row['modified_time'] or ''}"
    return str(checksum or fallback), str(row["status"]), str(row["engine_version"])


def _duplicate_photo(drive_file_id: str, item: dict[str, Any]) -> str | None:
    checksum = item.get("md5Checksum")
    if not checksum:
        return None
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT drive_file_id FROM indexed_photos
            WHERE drive_md5=?
              AND status IN ('processed','partial_quality','no_faces','low_quality')
              AND duplicate_of IS NULL AND drive_file_id<>?
            LIMIT 1
            """,
            (checksum, drive_file_id),
        ).fetchone()
    return str(row["drive_file_id"]) if row else None


def _store_result(
    item: dict[str, Any],
    content_sha256: str | None,
    status: str,
    faces: list[DetectedFace],
    duplicate_of: str | None = None,
    error: str | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO indexed_photos (
                drive_file_id, drive_md5, content_sha256, modified_time, size_bytes,
                name, relative_path, status, face_count, duplicate_of, error,
                engine_version, indexed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(drive_file_id) DO UPDATE SET
                drive_md5=excluded.drive_md5,
                content_sha256=excluded.content_sha256,
                modified_time=excluded.modified_time,
                size_bytes=excluded.size_bytes,
                name=excluded.name,
                relative_path=excluded.relative_path,
                status=excluded.status,
                face_count=excluded.face_count,
                duplicate_of=excluded.duplicate_of,
                error=excluded.error,
                engine_version=excluded.engine_version,
                indexed_at=excluded.indexed_at
            """,
            (
                item["id"],
                item.get("md5Checksum"),
                content_sha256,
                item.get("modifiedTime"),
                int(item["size"]) if item.get("size") else None,
                item["name"],
                item.get("relative_path", item["name"]),
                status,
                len(faces),
                duplicate_of,
                error,
                ENGINE_VERSION,
                now,
            ),
        )
        connection.execute(
            "DELETE FROM face_embeddings WHERE drive_file_id=?", (item["id"],)
        )
        if duplicate_of is None:
            for number, face in enumerate(faces):
                connection.execute(
                    """
                    INSERT INTO face_embeddings (
                        drive_file_id, face_number, embedding, bbox_json,
                        detector_score, quality, engine_version, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["id"],
                        number,
                        _embedding_bytes(face.embedding) if face.embedding is not None else None,
                        json.dumps(face.bbox),
                        face.score,
                        face.quality,
                        ENGINE_VERSION,
                        now,
                    ),
                )


def _download_drive_image(
    service: Any,
    item: dict[str, Any],
    destination: Path,
    *,
    max_bytes: int = MAX_IMAGE_DOWNLOAD_BYTES,
) -> str:
    allowed_bytes = min(max_bytes, MAX_IMAGE_DOWNLOAD_BYTES)
    if allowed_bytes <= 0:
        raise ImageProcessingError("Image exceeds the configured download limit.")
    expected_size = int(item["size"]) if item.get("size") else None
    if expected_size is not None and expected_size > allowed_bytes:
        raise ImageProcessingError("Image exceeds the configured download limit.")
    digest = hashlib.sha256()
    drive_md5 = hashlib.md5(usedforsecurity=False)
    request = service.files().get_media(fileId=item["id"], supportsAllDrives=True)
    total = 0
    with destination.open("wb") as output:
        downloader = MediaIoBaseDownload(output, request, chunksize=1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=3)
            total = output.tell()
            if total > allowed_bytes:
                raise ImageProcessingError("Image exceeded the configured download limit.")
            output.flush()
            output.seek(0, os.SEEK_CUR)
        output.flush()
    with destination.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            drive_md5.update(chunk)
    if expected_size is not None and total != expected_size:
        raise ImageProcessingError(
            f"Downloaded byte count ({total}) did not match Drive metadata ({expected_size})."
        )
    expected_md5 = item.get("md5Checksum")
    if expected_md5 and not hmac.compare_digest(drive_md5.hexdigest(), expected_md5):
        raise ImageProcessingError("Downloaded file checksum did not match Google Drive.")
    return digest.hexdigest()


def process_drive_photo(
    service: Any,
    item: dict[str, Any],
    force_reindex: bool = False,
) -> dict[str, Any]:
    initialize_database()
    fingerprint = _fingerprint(item)
    previous_fingerprint, previous_status, previous_engine = _existing_fingerprint(item["id"])
    successful_statuses = {
        "processed",
        "partial_quality",
        "no_faces",
        "low_quality",
        "duplicate",
    }
    if (
        not force_reindex
        and previous_fingerprint == fingerprint
        and previous_status in successful_statuses
        and previous_engine == ENGINE_VERSION
    ):
        return {"status": "unchanged", "faces": 0}

    duplicate_of = _duplicate_photo(item["id"], item)
    if duplicate_of:
        _store_result(item, None, "duplicate", [], duplicate_of=duplicate_of)
        return {"status": "duplicate", "faces": 0, "duplicate_of": duplicate_of}

    engine = get_engine()
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="wpf-drive-image-", suffix=".image", delete=False
        ) as temporary:
            temp_path = temporary.name
        sha256 = _download_drive_image(service, item, Path(temp_path))
        try:
            validate_image_file(
                Path(temp_path),
                str(item.get("name", "")),
                str(item.get("mimeType", "")),
            )
        except ImageValidationError as error:
            raise ImageProcessingError(str(error)) from error
        faces = engine.embed_image(Path(temp_path))
        usable_faces = sum(face.embedding is not None for face in faces)
        low_quality_faces = sum(face.quality == "low_quality" for face in faces)
        if not faces:
            status = "no_faces"
        elif usable_faces == 0:
            status = "low_quality"
        elif low_quality_faces:
            status = "partial_quality"
        else:
            status = "processed"
        _store_result(item, sha256, status, faces)
        return {
            "status": status,
            "faces": usable_faces,
            "low_quality_faces": low_quality_faces,
        }
    except HttpError as error:
        status = getattr(error, "status_code", None)
        if status is None:
            status = getattr(getattr(error, "resp", None), "status", "unknown")
        safe_error = f"Google Drive API returned HTTP {status} while downloading this photo."
        logger.warning("Could not index Drive photo %s: %s", item["id"], safe_error)
        _store_result(item, None, "error", [], error=safe_error)
        return {"status": "error", "faces": 0, "error": safe_error}
    except (ImageProcessingError, NoUsableFaces) as error:
        logger.warning("Could not index Drive photo %s: %s", item["id"], error)
        _store_result(item, None, "error", [], error=str(error))
        return {"status": "error", "faces": 0, "error": str(error)}
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def process_sample_image(image_path: Path) -> dict[str, Any]:
    engine = get_engine()
    faces = engine.embed_image(image_path)
    return {
        "faces_detected": len(faces),
        "faces_embedded": sum(face.embedding is not None for face in faces),
        "low_quality_faces": sum(face.quality == "low_quality" for face in faces),
        "status": "no_faces" if not faces else (
            "low_quality" if all(face.embedding is None for face in faces) else "ready"
        ),
    }


def _embedding_bytes(vector: Any) -> bytes:
    return _normalize_embedding(vector).astype("<f4", copy=False).tobytes()


def _normalize_embedding(vector: Any) -> Any:
    import numpy as np

    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.size != ARCFACE_EMBEDDING_SIZE:
        raise ValueError(
            f"Face embedding must contain {ARCFACE_EMBEDDING_SIZE} values."
        )
    norm = float(np.linalg.norm(array))
    if not np.isfinite(array).all() or norm <= 1e-12:
        raise ValueError("Face embedding is invalid.")
    return (array / norm).astype(np.float32, copy=False)


def query_embedding(image_path: Path) -> Any:
    engine = get_engine()
    faces = engine.embed_image(image_path)
    if len(faces) != 1 or faces[0].embedding is None:
        raise NoUsableFaces(
            f"Expected exactly one clear face in the selfie; found {len(faces)}."
        )
    return _normalize_embedding(faces[0].embedding)


def match_embedding(query: Any, threshold: float | None = None) -> list[dict[str, Any]]:
    import numpy as np

    minimum_score = _threshold() if threshold is None else float(threshold)
    if not 0.0 <= minimum_score <= 1.0:
        raise ValueError("Similarity threshold must be from 0 to 1.")
    query_vector = _normalize_embedding(query)

    matches_by_photo: dict[str, dict[str, Any]] = {}
    with _connect() as connection:
        cursor = connection.execute(
            """
            SELECT e.drive_file_id, e.face_number, e.embedding,
                   p.name, p.relative_path, p.content_sha256, p.duplicate_of
            FROM face_embeddings e
            JOIN indexed_photos p ON p.drive_file_id=e.drive_file_id
            WHERE e.embedding IS NOT NULL AND p.duplicate_of IS NULL
              AND p.status IN ('processed','partial_quality')
              AND e.engine_version=? AND p.engine_version=?
            """,
            (ENGINE_VERSION, ENGINE_VERSION),
        )
        while rows := cursor.fetchmany(512):
            for row in rows:
                candidate = np.frombuffer(row["embedding"], dtype="<f4")
                if candidate.shape != query_vector.shape:
                    continue
                candidate_norm = float(np.linalg.norm(candidate))
                if not np.isfinite(candidate).all() or candidate_norm <= 1e-12:
                    continue
                candidate = candidate / candidate_norm
                score = float(np.dot(query_vector, candidate))
                if score >= minimum_score:
                    photo_id = str(row["drive_file_id"])
                    current = matches_by_photo.get(photo_id)
                    if current is None or score > current["similarity"]:
                        matches_by_photo[photo_id] = {
                            "drive_file_id": photo_id,
                            "face_number": row["face_number"],
                            "name": row["name"],
                            "relative_path": row["relative_path"],
                            "content_sha256": row["content_sha256"],
                            "similarity": score,
                        }
    matches = list(matches_by_photo.values())
    matches.sort(key=lambda result: result["similarity"], reverse=True)
    return matches


def embedding_retention_days() -> int:
    value = os.getenv("WPF_FACE_EMBEDDING_RETENTION_DAYS", "90")
    try:
        days = int(value)
    except ValueError as error:
        raise VisionUnavailable(
            "WPF_FACE_EMBEDDING_RETENTION_DAYS must be a whole number from 1 to 3650."
        ) from error
    if not 1 <= days <= 3650:
        raise VisionUnavailable(
            "WPF_FACE_EMBEDDING_RETENTION_DAYS must be a whole number from 1 to 3650."
        )
    return days


def expire_face_embeddings() -> int:
    initialize_database()
    retention_days = embedding_retention_days()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    with _connect() as connection:
        expired_photos = connection.execute(
            "SELECT DISTINCT drive_file_id FROM face_embeddings WHERE created_at<=?",
            (cutoff,),
        ).fetchall()
        if not expired_photos:
            return 0
        photo_ids = [str(row["drive_file_id"]) for row in expired_photos]
        connection.executemany(
            "DELETE FROM face_embeddings WHERE drive_file_id=?",
            ((photo_id,) for photo_id in photo_ids),
        )
        connection.executemany(
            """
            UPDATE indexed_photos
            SET status='expired', face_count=0, engine_version=NULL, error=NULL
            WHERE drive_file_id=?
            """,
            ((photo_id,) for photo_id in photo_ids),
        )
    checkpoint = sqlite3.connect(DATABASE_PATH, timeout=30)
    try:
        result = checkpoint.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if result and result[0]:
            logger.warning("Face database WAL checkpoint is busy after retention cleanup")
    except sqlite3.Error:
        logger.exception("Could not checkpoint the face database after retention cleanup")
    finally:
        checkpoint.close()
    logger.info(
        "Expired face embeddings for %s indexed photos at %s-day retention",
        len(photo_ids),
        retention_days,
    )
    return len(photo_ids)


def database_status() -> dict[str, Any]:
    initialize_database()
    expire_face_embeddings()
    with _connect() as connection:
        photos = connection.execute(
            "SELECT status, COUNT(*) AS count FROM indexed_photos GROUP BY status"
        ).fetchall()
        faces = connection.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE embedding IS NOT NULL"
        ).fetchone()[0]
        detected_faces = connection.execute(
            "SELECT COALESCE(SUM(face_count), 0) FROM indexed_photos"
        ).fetchone()[0]
        low_quality = connection.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE quality='low_quality'"
        ).fetchone()[0]
        failed_records = connection.execute(
            """
            SELECT drive_file_id,name,relative_path,error,indexed_at
            FROM indexed_photos WHERE status='error'
            ORDER BY indexed_at DESC LIMIT 100
            """
        ).fetchall()
    return {
        "database": str(DATABASE_PATH),
        "photos_by_status": {row["status"]: row["count"] for row in photos},
        "photo_count": int(sum(row["count"] for row in photos)),
        "detected_face_count": int(detected_faces),
        "embedding_count": int(faces),
        "low_quality_detections": int(low_quality),
        "failed_records": [dict(row) for row in failed_records],
        "embedding_retention_days": embedding_retention_days(),
        "configured_threshold": _threshold(),
    }
