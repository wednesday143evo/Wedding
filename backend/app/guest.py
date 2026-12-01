from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import sqlite3
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from contextlib import contextmanager

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from googleapiclient.errors import HttpError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from backend.app import vision

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["guest-matching"])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PRIVACY_DATABASE_PATH = DATA_DIR / "guest-privacy.sqlite3"
MAX_SELFIE_BYTES = 10 * 1024 * 1024
MAX_DRIVE_PHOTO_BYTES = vision.MAX_IMAGE_DOWNLOAD_BYTES
MAX_GALLERY_ZIP_PHOTOS = 100
MAX_GALLERY_ZIP_BYTES = 100 * 1024 * 1024
CONSENT_VERSION = "2026-11-28-public-drive-v1"
MAX_SEARCHES_PER_MINUTE = 5
STALE_UPLOAD_SECONDS = 24 * 60 * 60
_database_lock = threading.Lock()


@dataclass(frozen=True)
class GuestIdentity:
    user_id: str


class GuestRateLimitExceeded(RuntimeError):
    pass


def _positive_int_setting(name: str, default: int, maximum: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as error:
        raise HTTPException(
            status_code=500,
            detail=f"{name} must be a whole number from 1 to {maximum}.",
        ) from error
    if not 1 <= value <= maximum:
        raise HTTPException(
            status_code=500,
            detail=f"{name} must be a whole number from 1 to {maximum}.",
        )
    return value


def search_retention_minutes() -> int:
    return _positive_int_setting("WPF_GUEST_SEARCH_RETENTION_MINUTES", 30, 1440)


def consent_log_retention_days() -> int:
    return _positive_int_setting("WPF_CONSENT_LOG_RETENTION_DAYS", 365, 3650)


def public_consent_policy() -> dict[str, Any]:
    return {
        "version": active_consent_version(),
        "selfie_retention": "deleted after matching",
        "search_retention_minutes": search_retention_minutes(),
        "embedding_retention_days": vision.embedding_retention_days(),
    }


def authenticate_guest(
    authorization: str | None = Header(default=None),
) -> GuestIdentity:
    scheme, separator, access_key = (authorization or "").partition(" ")
    if (
        not separator
        or scheme.lower() != "bearer"
        or re.fullmatch(r"[0-9a-f]{64}", access_key) is None
    ):
        raise HTTPException(status_code=401, detail="A private guest access key is required.")

    user_id = hashlib.sha256(
        f"wpf-guest-access-v1:{access_key}".encode("ascii")
    ).hexdigest()
    return GuestIdentity(user_id=user_id)


def initialize_privacy_database() -> None:
    DATA_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(DATA_DIR, 0o700)
    except OSError:
        logger.warning("Could not set private data-directory permissions on this platform")
    with _database_lock:
        connection = sqlite3.connect(PRIVACY_DATABASE_PATH, timeout=30)
        try:
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS guest_searches (
                    search_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('queued','processing','completed','failed')
                    ),
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    threshold REAL,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS guest_searches_user_idx
                    ON guest_searches(user_id, created_at);
                CREATE INDEX IF NOT EXISTS guest_searches_expiry_idx
                    ON guest_searches(expires_at);
                CREATE TABLE IF NOT EXISTS guest_search_matches (
                    search_id TEXT NOT NULL REFERENCES guest_searches(search_id)
                        ON DELETE CASCADE,
                    drive_file_id TEXT NOT NULL,
                    face_number INTEGER NOT NULL,
                    similarity REAL NOT NULL,
                    name TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    PRIMARY KEY(search_id, drive_file_id)
                );
                CREATE TABLE IF NOT EXISTS guest_consents (
                    consent_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    consent_version TEXT NOT NULL,
                    consented_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS guest_consents_expiry_idx
                    ON guest_consents(expires_at);
                CREATE INDEX IF NOT EXISTS guest_consents_user_idx
                    ON guest_consents(user_id);
                """
            )
            connection.commit()
        finally:
            connection.close()
        try:
            os.chmod(PRIVACY_DATABASE_PATH, 0o600)
            wal_path = Path(str(PRIVACY_DATABASE_PATH) + "-wal")
            if wal_path.exists():
                os.chmod(wal_path, 0o600)
        except OSError:
            logger.warning("Could not set private guest database permissions on this platform")


@contextmanager
def _connect():
    initialize_privacy_database()
    connection = sqlite3.connect(PRIVACY_DATABASE_PATH, timeout=30)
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


def active_consent_version() -> str:
    return CONSENT_VERSION


def cleanup_expired_guest_data() -> dict[str, int]:
    initialize_privacy_database()
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    consent_cutoff = (now - timedelta(days=consent_log_retention_days())).isoformat()
    with _connect() as connection:
        expired_searches = connection.execute(
            "DELETE FROM guest_searches WHERE expires_at<=?", (now_iso,)
        ).rowcount
        expired_consents = connection.execute(
            "DELETE FROM guest_consents WHERE expires_at<=?", (now_iso,)
        ).rowcount
        stale = connection.execute(
            """
            UPDATE guest_searches
            SET status='failed', error='Matching timed out. Please try again.'
            WHERE status IN ('queued','processing') AND created_at<=?
            """,
            ((now - timedelta(minutes=10)).isoformat(),),
        ).rowcount
        if consent_cutoff:
            connection.execute(
                "DELETE FROM guest_consents WHERE consented_at<=?", (consent_cutoff,)
            )
    if expired_searches or expired_consents or stale:
        _checkpoint_privacy_database()
    cleanup_stale_private_files()
    return {
        "expired_searches": int(expired_searches),
        "expired_consents": int(expired_consents),
        "timed_out_searches": int(stale),
    }


def _checkpoint_privacy_database() -> None:
    connection = sqlite3.connect(PRIVACY_DATABASE_PATH, timeout=30)
    try:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.Error:
        logger.exception("Could not checkpoint the guest privacy database after cleanup")
    finally:
        connection.close()


def cleanup_stale_private_files() -> int:
    if not DATA_DIR.is_dir():
        return 0
    cutoff = time.time() - STALE_UPLOAD_SECONDS
    removed = 0
    try:
        for entry in DATA_DIR.iterdir():
            if entry.name.startswith("wpf-private-gallery-") and entry.is_dir():
                if entry.stat().st_mtime <= cutoff:
                    shutil.rmtree(entry)
                    removed += 1
                continue
            is_private_temp = entry.name.startswith(
                ("wpf-selfie-", "wpf-private-photo-", "wpf-private-thumbnail-")
            )
            if not entry.is_file() or not is_private_temp:
                continue
            if entry.suffix not in {".image", ".jpg"} or entry.stat().st_mtime > cutoff:
                continue
            entry.unlink()
            removed += 1
    except OSError:
        logger.exception("Could not clean stale guest selfie uploads")
    return removed


def create_guest_search(user_id: str, consent_version: str) -> str:
    now = datetime.now(timezone.utc)
    search_id = str(uuid.uuid4())
    expires_at = now + timedelta(minutes=search_retention_minutes())
    consent_expires_at = now + timedelta(days=consent_log_retention_days())
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "DELETE FROM guest_searches WHERE expires_at<=?", (now.isoformat(),)
        )
        recent_count = connection.execute(
            "SELECT COUNT(*) FROM guest_searches WHERE user_id=? AND created_at>=?",
            (user_id, (now - timedelta(minutes=1)).isoformat()),
        ).fetchone()[0]
        if recent_count >= MAX_SEARCHES_PER_MINUTE:
            raise GuestRateLimitExceeded
        connection.execute(
            """
            INSERT INTO guest_searches (
                search_id,user_id,status,created_at,expires_at
            ) VALUES (?,?,?,?,?)
            """,
            (search_id, user_id, "queued", now.isoformat(), expires_at.isoformat()),
        )
        connection.execute(
            """
            INSERT INTO guest_consents (
                user_id,consent_version,consented_at,expires_at
            ) VALUES (?,?,?,?)
            """,
            (user_id, consent_version, now.isoformat(), consent_expires_at.isoformat()),
        )
        return search_id


def set_search_status(
    search_id: str,
    status: str,
    *,
    threshold: float | None = None,
    error: str | None = None,
) -> None:
    with _connect() as connection:
        connection.execute(
            """
            UPDATE guest_searches SET status=?, threshold=?, error=?
            WHERE search_id=?
            """,
            (status, threshold, error, search_id),
        )


def store_search_matches(
    search_id: str,
    user_id: str,
    matches: list[dict[str, Any]],
    threshold: float,
) -> None:
    with _connect() as connection:
        row = connection.execute(
            "SELECT user_id,expires_at FROM guest_searches WHERE search_id=?",
            (search_id,),
        ).fetchone()
        if (
            row is None
            or row["user_id"] != user_id
            or row["expires_at"] <= datetime.now(timezone.utc).isoformat()
        ):
            raise LookupError("Guest search expired before processing completed.")
        connection.execute("DELETE FROM guest_search_matches WHERE search_id=?", (search_id,))
        connection.executemany(
            """
            INSERT INTO guest_search_matches (
                search_id,drive_file_id,face_number,similarity,name,relative_path
                ,content_sha256
            ) VALUES (?,?,?,?,?,?,?)
            """,
            (
                (
                    search_id,
                    match["drive_file_id"],
                    int(match["face_number"]),
                    float(match["similarity"]),
                    str(match["name"]),
                    str(match["relative_path"]),
                    str(match.get("content_sha256") or ""),
                )
                for match in matches
            ),
        )
        connection.execute(
            """
            UPDATE guest_searches SET status='completed',threshold=?,error=NULL
            WHERE search_id=?
            """,
            (threshold, search_id),
        )


def get_owned_search(search_id: str, user_id: str) -> dict[str, Any] | None:
    cleanup_expired_guest_data()
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM guest_searches WHERE search_id=? AND user_id=?",
            (search_id, user_id),
        ).fetchone()
        if row is None:
            return None
        search = dict(row)
        matches = connection.execute(
            """
            SELECT drive_file_id,face_number,similarity,name,relative_path,content_sha256
            FROM guest_search_matches WHERE search_id=?
            ORDER BY similarity DESC
            """,
            (search_id,),
        ).fetchall()
    search["matches"] = [dict(match) for match in matches]
    return search


def delete_guest_data(user_id: str) -> dict[str, int]:
    with _connect() as connection:
        searches = connection.execute(
            "SELECT COUNT(*) FROM guest_searches WHERE user_id=?", (user_id,)
        ).fetchone()[0]
        consents = connection.execute(
            "SELECT COUNT(*) FROM guest_consents WHERE user_id=?", (user_id,)
        ).fetchone()[0]
        connection.execute("DELETE FROM guest_searches WHERE user_id=?", (user_id,))
        connection.execute("DELETE FROM guest_consents WHERE user_id=?", (user_id,))
    if searches or consents:
        _checkpoint_privacy_database()
    return {"deleted_searches": int(searches), "deleted_consent_records": int(consents)}


def _validate_selfie(path: Path) -> None:
    try:
        from PIL import Image, UnidentifiedImageError

        with Image.open(path) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise vision.ImageProcessingError("Upload a JPEG, PNG or WebP selfie.")
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > vision.MAX_IMAGE_PIXELS:
                raise vision.ImageProcessingError(
                    "Selfie dimensions exceed the safe 50-megapixel limit."
                )
            image.verify()
    except vision.ImageProcessingError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise vision.ImageProcessingError(
            "The selfie is not a valid, decodable JPEG, PNG or WebP image."
        ) from error


def _process_guest_search(search_id: str, user_id: str, selfie_path: str) -> None:
    set_search_status(search_id, "processing")
    try:
        embedding = vision.query_embedding(Path(selfie_path))
        threshold = vision._threshold()
        matches = vision.match_embedding(embedding, threshold=threshold)
        store_search_matches(search_id, user_id, matches, threshold)
    except (vision.ImageProcessingError, vision.NoUsableFaces) as error:
        set_search_status(search_id, "failed", error=str(error))
    except vision.VisionUnavailable as error:
        logger.error("Guest face matching is unavailable: %s", error)
        set_search_status(
            search_id,
            "failed",
            error="Face matching is temporarily unavailable. Please contact the wedding host.",
        )
    except Exception:
        logger.exception("Guest selfie matching failed for search %s", search_id)
        try:
            set_search_status(
                search_id,
                "failed",
                error="We could not complete this search. Please try again later.",
            )
        except Exception:
            logger.exception("Could not record failure for guest search %s", search_id)
    finally:
        try:
            os.unlink(selfie_path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.exception("Could not delete the temporary selfie for search %s", search_id)


@router.post("/matches", status_code=202)
async def submit_guest_selfie(
    background_tasks: BackgroundTasks,
    response: Response,
    selfie: UploadFile = File(...),
    consent: bool = Form(...),
    consent_version: str = Form(...),
    guest: GuestIdentity = Depends(authenticate_guest),
) -> dict[str, str]:
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Consent is required before processing a face for photo matching.",
        )
    if consent_version != active_consent_version():
        raise HTTPException(
            status_code=400,
            detail="The privacy notice changed. Review it and give consent again.",
        )

    try:
        _ensure_matching_ready()
    except HTTPException:
        raise

    DATA_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(DATA_DIR, 0o700)
    temp_path: str | None = None
    queued = False
    total = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix="wpf-selfie-", suffix=".image", dir=DATA_DIR, delete=False
        ) as temporary:
            temp_path = temporary.name
            os.chmod(temp_path, 0o600)
            while chunk := await selfie.read(64 * 1024):
                total += len(chunk)
                if total > MAX_SELFIE_BYTES:
                    raise HTTPException(
                        status_code=413, detail="Selfies must be 10 MB or smaller."
                    )
                temporary.write(chunk)
            temporary.flush()
            os.fsync(temporary.fileno())
        if total == 0:
            raise HTTPException(status_code=422, detail="Choose a selfie image to continue.")
        await run_in_threadpool(_validate_selfie, Path(temp_path))
        try:
            search_id = await run_in_threadpool(
                create_guest_search, guest.user_id, consent_version
            )
        except GuestRateLimitExceeded as error:
            raise HTTPException(
                status_code=429,
                detail="Too many searches were requested. Please wait a minute and try again.",
                headers={"Retry-After": "60"},
            ) from error
        background_tasks.add_task(_process_guest_search, search_id, guest.user_id, temp_path)
        queued = True
        response.headers["Cache-Control"] = "private, no-store, max-age=0"
        return {"search_id": search_id, "status": "queued"}
    except vision.ImageProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        await selfie.close()
        if temp_path and not queued and os.path.exists(temp_path):
            os.unlink(temp_path)


def _ensure_matching_ready() -> None:
    from backend.app import drive

    settings = vision.model_status()
    if not settings["ready"]:
        raise HTTPException(
            status_code=503,
            detail="Local face models are not ready. Contact the wedding host.",
        )
    if vision.database_status()["embedding_count"] == 0:
        raise HTTPException(
            status_code=503,
            detail="Wedding photos have not been indexed yet. Contact the wedding host.",
        )
    if not drive.public_drive_configured():
        raise HTTPException(
            status_code=503,
            detail="Public Google Drive is not configured. Contact the wedding host.",
        )


@router.get("/matches/{search_id}")
def guest_search_status(
    search_id: str,
    response: Response,
    guest: GuestIdentity = Depends(authenticate_guest),
) -> dict[str, Any]:
    try:
        normalized_id = str(uuid.UUID(search_id))
    except ValueError as error:
        raise HTTPException(status_code=404, detail="Search was not found.") from error
    search = get_owned_search(normalized_id, guest.user_id)
    if search is None:
        raise HTTPException(status_code=404, detail="Search was not found or has expired.")
    response.headers["Cache-Control"] = "private, no-store, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response: dict[str, Any] = {
        "search_id": search["search_id"],
        "status": search["status"],
        "expires_at": search["expires_at"],
        "threshold": search["threshold"],
    }
    if search["status"] == "failed":
        response["error"] = search["error"] or "This search could not be completed."
    if search["status"] == "completed":
        from backend.app import drive

        response["photos"] = [
            {
                "file_id": match["drive_file_id"],
                "name": match["name"],
                "similarity_score": match["similarity"],
                "view_url": drive.photo_preview_url(match["drive_file_id"]),
                "preview_url": drive.photo_preview_url(match["drive_file_id"]),
                "download_url": drive.photo_download_url(match["drive_file_id"]),
            }
            for match in search["matches"]
        ]
        response["download_all_url"] = f"/api/matches/{normalized_id}/photos.zip"
    return response


def _download_verified_match(
    service: Any,
    match: dict[str, Any],
    destination: Path,
    max_bytes: int = MAX_DRIVE_PHOTO_BYTES,
) -> dict[str, Any]:
    if not match["content_sha256"]:
        raise HTTPException(
            status_code=409,
            detail="This search has no verified photo fingerprint. Run a new search.",
        )
    allowed_bytes = min(max_bytes, MAX_DRIVE_PHOTO_BYTES)
    if allowed_bytes <= 0:
        raise HTTPException(status_code=413, detail="This gallery exceeds the ZIP size limit.")

    from backend.app import drive

    try:
        metadata = drive._execute(
            service.files().get(
                fileId=match["drive_file_id"],
                fields="id,name,mimeType,size,md5Checksum",
                supportsAllDrives=True,
            )
        )
    except RuntimeError:
        raise HTTPException(
            status_code=502,
            detail="Google Drive could not verify a matched photo.",
        ) from None
    if metadata.get("id") != match["drive_file_id"]:
        raise HTTPException(status_code=502, detail="Could not verify a matched Drive photo.")
    if not str(metadata.get("mimeType", "")).startswith("image/"):
        raise HTTPException(status_code=404, detail="A matched Drive item is no longer an image.")
    try:
        size = int(metadata["size"]) if metadata.get("size") is not None else None
    except (TypeError, ValueError):
        raise HTTPException(status_code=502, detail="Drive returned invalid photo metadata.") from None
    if size is not None and size > allowed_bytes:
        raise HTTPException(status_code=413, detail="This photo exceeds the ZIP size limit.")

    try:
        actual_sha256 = vision._download_drive_image(
            service,
            metadata,
            destination,
            max_bytes=allowed_bytes,
        )
    except vision.ImageProcessingError as error:
        if "download limit" in str(error).lower():
            raise HTTPException(
                status_code=413,
                detail="This photo exceeds the secure download limit.",
            ) from None
        raise HTTPException(
            status_code=502,
            detail="Google Drive could not download a matched photo.",
        ) from None
    except HttpError as error:
        status = getattr(error, "status_code", None)
        if status is None:
            status = getattr(getattr(error, "resp", None), "status", "unknown")
        raise HTTPException(
            status_code=502,
            detail=f"Google Drive could not download a matched photo (HTTP {status}).",
        ) from None
    if destination.stat().st_size > allowed_bytes:
        raise HTTPException(status_code=413, detail="This photo exceeds the ZIP size limit.")
    if not hmac.compare_digest(actual_sha256, str(match["content_sha256"])):
        raise HTTPException(
            status_code=409,
            detail="A matched photo changed after indexing. Ask the host to re-index it.",
        )
    return metadata


@router.get("/matches/{search_id}/photos.zip")
def download_guest_gallery_zip(
    search_id: str,
    response: Response,
    guest: GuestIdentity = Depends(authenticate_guest),
) -> FileResponse:
    try:
        normalized_id = str(uuid.UUID(search_id))
    except ValueError as error:
        raise HTTPException(status_code=404, detail="Gallery was not found.") from error
    search = get_owned_search(normalized_id, guest.user_id)
    if search is None or search["status"] != "completed":
        raise HTTPException(status_code=404, detail="Gallery was not found.")
    matches = search["matches"]
    if not matches:
        raise HTTPException(status_code=404, detail="This gallery has no matching photos.")
    if len(matches) > MAX_GALLERY_ZIP_PHOTOS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"This gallery has more than {MAX_GALLERY_ZIP_PHOTOS} photos. "
                "Download photos individually instead."
            ),
        )

    from backend.app import drive

    DATA_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_directory = tempfile.TemporaryDirectory(
        prefix="wpf-public-gallery-", dir=DATA_DIR
    )
    directory = Path(temporary_directory.name)
    try:
        os.chmod(directory, 0o700)
        archive_path = directory / "wedding-gallery.zip"
        total_bytes = 0
        service = drive._drive_service()
        with zipfile.ZipFile(
            archive_path, "w", compression=zipfile.ZIP_STORED
        ) as archive:
            for index, match in enumerate(matches, start=1):
                photo_path = directory / f"{index:04d}.image"
                try:
                    remaining_bytes = MAX_GALLERY_ZIP_BYTES - total_bytes
                    metadata = _download_verified_match(
                        service,
                        match,
                        photo_path,
                        max_bytes=remaining_bytes,
                    )
                    total_bytes += photo_path.stat().st_size
                    safe_name = Path(
                        str(metadata.get("name") or match["name"]).replace("\\", "/")
                    ).name
                    archive.write(photo_path, arcname=f"{index:04d}-{safe_name}")
                finally:
                    if photo_path.exists():
                        photo_path.unlink()
        os.chmod(archive_path, 0o600)
        response.headers["Cache-Control"] = "private, no-store, max-age=0"
        response.headers["Pragma"] = "no-cache"
        return FileResponse(
            archive_path,
            media_type="application/zip",
            filename="wedding-gallery.zip",
            content_disposition_type="attachment",
            headers={
                "Cache-Control": "private, no-store, max-age=0",
                "Pragma": "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
            background=BackgroundTask(temporary_directory.cleanup),
        )
    except Exception:
        temporary_directory.cleanup()
        raise


@router.delete("/privacy/my-data")
def delete_my_guest_data(
    response: Response,
    guest: GuestIdentity = Depends(authenticate_guest),
) -> dict[str, Any]:
    deleted = delete_guest_data(guest.user_id)
    response.headers["Cache-Control"] = "private, no-store, max-age=0"
    return {
        "status": "deleted",
        **deleted,
        "note": (
            "Temporary selfie files are removed after processing. Wedding face "
            "embeddings are not linked to guest accounts and expire by the configured retention policy."
        ),
    }
