import os
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app import drive, guest, vision
from backend.app.guest import router as guest_router
from backend.app.middleware import RequestBodyLimitMiddleware
from backend.app.uploads import router as gallery_upload_router

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


def _run_retention_maintenance(stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            vision.expire_face_embeddings()
            guest.cleanup_expired_guest_data()
        except Exception:
            logger.exception("Privacy retention maintenance failed")
        if stop.wait(3600):
            return


@asynccontextmanager
async def lifespan(_app: FastAPI):
    stop = threading.Event()
    worker = threading.Thread(
        target=_run_retention_maintenance,
        args=(stop,),
        name="privacy-retention",
        daemon=True,
    )
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=5)


app = FastAPI(
    title="AI Wedding Photo Finder",
    description="Local development API for the wedding photo finder.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(RequestBodyLimitMiddleware)

configured_origins = os.getenv(
    "WPF_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
)
allowed_origins = [
    origin.strip() for origin in configured_origins.split(",") if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)
app.include_router(guest_router)
app.include_router(gallery_upload_router)
app.mount("/images", StaticFiles(directory=FRONTEND_DIR / "images"), name="images")


@app.get("/", include_in_schema=False)
def serve_homepage() -> FileResponse:
    """Serve the Stage 1 frontend shell from the local development API."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/styles.css", include_in_schema=False)
def serve_stylesheet() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def serve_javascript() -> FileResponse:
    return FileResponse(
        FRONTEND_DIR / "app.js",
        media_type="text/javascript",
    )


@app.get("/favicon.svg", include_in_schema=False)
def serve_favicon() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon_legacy() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "wedding-photo-finder-api"}


@app.get("/config", tags=["system"])
def public_configuration() -> dict[str, object]:
    """Expose browser-safe wedding settings and matching readiness."""
    model_status = vision.model_status()
    face_index = vision.database_status()
    matching_reason = None
    if not model_status["detector"]["available"] or not model_status["recognizer"]["available"]:
        matching_reason = "Local face model files are missing on the matching server."
    elif not model_status["dependencies_available"]:
        matching_reason = (
            "AI dependencies are missing on the matching server. "
            "Install backend/requirements-ai.txt."
        )
    elif not drive.public_drive_configured():
        matching_reason = (
            "Public Google Drive is not configured. Set GOOGLE_API_KEY and "
            "GOOGLE_DRIVE_FOLDER_ID, then index the folder."
        )
    elif face_index["embedding_count"] == 0:
        matching_reason = "Wedding photographs have not been indexed yet."
    return {
        "matching_enabled": matching_reason is None,
        "matching_reason": matching_reason,
        "consent_policy": guest.public_consent_policy(),
        "wedding": {
            "bride_name": os.getenv("WEDDING_BRIDE_NAME", "").strip() or None,
            "groom_name": os.getenv("WEDDING_GROOM_NAME", "").strip() or None,
        },
    }
