# Wedding Photo Finder

A local FastAPI app that lets a guest take or upload a **single-face selfie**
(JPEG, PNG, WebP, HEIC or HEIF),
then searches indexed wedding photos with OpenCV YuNet face detection and
ArcFace ResNet100 ONNX embeddings. A wedding photo is returned if **any face in it** matches, so group
photos are supported. Selfies are temporary and are deleted after matching.

## Important: Drive photos are public

This version uses a public Google Drive folder, not Google OAuth. Share the
folder and its contents as **Anyone with the link — Viewer**. Matched photos
open and download directly from Google Drive; anyone who has a photo link can
view or download that photo. The guest search list is tied to the browser
session, but that does not make the photos themselves private. The consent
notice explains this before a selfie can be submitted.

The Google API key stays in the backend `.env` file and is used only by the
local indexing script. Restrict the key to the Google Drive API. Do not put the
key in frontend files or share it in chat.

## Guest photo uploads

The "Upload Photos to Wedding Gallery" section sends selected JPEG, PNG, WebP,
HEIC or HEIF images sequentially through the backend (one request at a time, up
to 30 images per batch and 10 MB per image). The backend verifies the decoded
image format and rejects unsupported or mismatched file types before forwarding
them to a Google Apps Script
web app, avoiding browser CORS restrictions. The script should accept JSON
containing `filename`, `mimeType`, and `base64`, then return JSON with
`{ "status": "success" }` when an upload succeeds. The endpoint controls where
uploaded photos are stored and who can view them. Set
`WPF_APPS_SCRIPT_WEB_APP_URL` to override the default endpoint.

## Setup (Windows)

Run commands from the project root. Copy `.env.example` to `.env`, then set:

```dotenv
GOOGLE_API_KEY=your-restricted-google-drive-api-key
GOOGLE_DRIVE_FOLDER_ID=your-public-folder-id
```

Install the backend and CPU face-recognition dependencies, then download the
pinned YuNet detector and ArcFace ONNX recognizer:

```powershell
py -3.12 -m pip install -r backend/requirements-ai.txt
py -3.12 tools/download_face_models.py
```

The model download saves the model files and their upstream license texts under
`models/face/`. The ArcFace model is about 261 MB and is distributed under
Apache-2.0. The ONNX model expects RGB pixels at 112x112 and returns 512
embedding values; its original graph performs input normalization. The default
local face index and guest search data are stored in ignored files under `data/`.

### Index the public Drive folder

From the project root, run:

```powershell
py -3.12 tools/index_public_drive.py
```

The script recursively lists JPEG, PNG, WebP, HEIC and HEIF files in the
configured folder and its subfolders, downloads each image for local indexing,
and saves embeddings in SQLite. Re-running it skips unchanged photos. To force
reprocessing of the current
Drive files without clearing removed-file records:

```powershell
py -3.12 tools/index_public_drive.py --force
```

To completely rebuild the SQLite face index from the current Drive folder,
after first listing the folder successfully:

```powershell
py -3.12 tools/index_public_drive.py --rebuild
```

The rebuild clears prior photo embeddings, including embeddings created by the
previous SFace engine, before indexing the listed files. Searches only compare
embeddings created by the active engine version.

Photos over the configured safety limits or images that fail processing are
reported in the terminal. Indexing must finish successfully before guests can
search. It does not change Drive sharing permissions.

Guest galleries load previews from Drive's thumbnail URL and keep each
per-photo download link pointed directly at Google Drive. **Download all
matches (ZIP)** requests a guest-authorized archive containing only that
search's matched photos. The ZIP endpoint verifies photo fingerprints and is
limited to 100 photos and 100 MB total; temporary server files are removed
after the response. ZIP creation requires the Drive API key to have permission
to read the public folder.

### Start the backend

The exact command to start the backend server from the project root is:

```powershell
py -3.12 -m uvicorn backend.app.main:app --reload --env-file .env
```

Open `http://127.0.0.1:8000`. Health and readiness are available at
`/health` and `/config`. There is no Google login flow or Admin Panel; run the
indexing script locally whenever photos need to be added or refreshed.

### Deploy to Render

The root `render.yaml` defines a Python web service that installs the CPU face
recognition dependencies, binds Uvicorn to Render's `PORT`, and checks `/health`.
Create or update the Render service from this Blueprint. Set `GOOGLE_API_KEY`
and `GOOGLE_DRIVE_FOLDER_ID` in the Render environment; the API key must be
restricted to the Google Drive API and the folder must be public as described
above. `/config` reports which requirement is still missing if matching is
disabled.

The indexed face database must be available to the deployed service. A Render
filesystem without a persistent disk can be reset between deployments, so
re-index photos after deployment when `/config` reports that no photos are
indexed. The free Render plan does not provide persistent disks.

## Face matching and privacy

- The selfie must contain exactly one usable face; group selfies are rejected.
- A wedding image may contain multiple faces. If any indexed face matches the
  selfie, that wedding image appears once in the results.
- The uploaded selfie is removed after processing. Guest searches expire after
  the configured `WPF_GUEST_SEARCH_RETENTION_MINUTES` (default 30 minutes).
- Guest face embeddings are not retained. Indexed wedding-photo face embeddings
  expire after `WPF_FACE_EMBEDDING_RETENTION_DAYS` (default 90 days).
- Face matching is probabilistic. `WPF_FACE_SIMILARITY_THRESHOLD=0.50` is the
  default and can be changed in `.env`; it is not an accuracy guarantee.
  Validate and tune it with consented, representative, labelled photos before
  relying on results.

The app uses local CPU inference with OpenCV YuNet five-point face alignment,
the ONNX Model Zoo ArcFace ResNet100 model, and ONNX Runtime. Detection,
alignment, and embedding inference must all succeed; the app has no fallback
or whole-image embedding path. If either model is missing or invalid, face
matching reports that the model is unavailable.

## Useful configuration

`.env.example` lists all supported settings. Face engine limits can be adjusted
with `WPF_FACE_CPU_THREADS`, `WPF_FACE_DETECTION_MAX_SIDE`,
`WPF_FACE_MIN_SIZE`, and `WPF_FACE_DETECTION_SCORE`. Wedding display names are
optional (`WEDDING_BRIDE_NAME`, `WEDDING_GROOM_NAME`). Never commit `.env` or
the local `data/` directory.

## Tests

```powershell
py -3.12 -m pytest -q
node --check frontend/app.js
py -3.12 -m compileall -q backend tests tools
```

Tests use local fakes and do not require a Google API key, Drive folder, or
downloaded face models.
