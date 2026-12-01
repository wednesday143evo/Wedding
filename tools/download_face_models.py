import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "face"
MODELS = {
    "face_detection_yunet_2023mar.onnx": {
        "url": (
            "https://huggingface.co/opencv/face_detection_yunet/resolve/"
            "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/"
            "face_detection_yunet_2023mar.onnx"
        ),
        "license_file": "LICENSE-yunet-MIT.txt",
        "license_url": (
            "https://huggingface.co/opencv/face_detection_yunet/resolve/"
            "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/LICENSE"
        ),
        "license_source": "https://huggingface.co/opencv/face_detection_yunet/",
        "license": "MIT",
    },
    "arcfaceresnet100-8.onnx": {
        "url": (
            "https://storage.openvinotoolkit.org/repositories/open_model_zoo/"
            "public/2022.1/face-recognition-resnet100-arcface-onnx/"
            "arcfaceresnet100-8.onnx"
        ),
        "license_file": "LICENSE-arcface-apache-2.0.txt",
        "license_url": (
            "https://raw.githubusercontent.com/onnx/models/"
            "bb0d4cf3d4e2a5f7376c13a08d337e86296edbe8/LICENSE"
        ),
        "license_source": (
            "https://github.com/openvinotoolkit/open_model_zoo/blob/"
            "c46b2497349e59b86cbed4ea91da43787792ac13/"
            "models/public/face-recognition-resnet100-arcface-onnx/model.yml"
        ),
        "license": "Apache-2.0",
        "expected_size": 261036388,
        "expected_sha384": (
            "4bceb34ee96c7c0b544012be53870d757f332d9d2972962065618de6942cf60f63"
            "b94f702f85fcc31844b21de326ec72"
        ),
    },
}


def _download(
    url: str,
    destination: Path,
    *,
    expected_size: int | None = None,
    expected_sha384: str | None = None,
) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "WeddingPhotoFinder-local-model-setup/1.0"},
    )
    digest = hashlib.sha256()
    digest_sha384 = hashlib.sha384()
    temporary_path: str | None = None
    downloaded_size = 0
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 200:
                raise RuntimeError(f"Download failed with HTTP {response.status}: {url}")
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, prefix=".model-download-", delete=False
            ) as output:
                temporary_path = output.name
                os.chmod(temporary_path, 0o600)
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    digest_sha384.update(chunk)
                    output.write(chunk)
                    downloaded_size += len(chunk)
                output.flush()
                os.fsync(output.fileno())
        if not temporary_path or downloaded_size == 0:
            raise RuntimeError(f"Downloaded an empty model/license file: {url}")
        if expected_size is not None and downloaded_size != expected_size:
            raise RuntimeError(
                f"Downloaded {downloaded_size} bytes, expected {expected_size}: {url}"
            )
        if expected_sha384 and digest_sha384.hexdigest() != expected_sha384:
            raise RuntimeError(f"SHA-384 verification failed for downloaded model: {url}")
        os.replace(temporary_path, destination)
        temporary_path = None
        return digest.hexdigest()
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def main() -> None:
    MODEL_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(MODEL_DIR, 0o700)
    manifest: dict[str, dict[str, str]] = {}
    for filename, details in MODELS.items():
        weights_path = MODEL_DIR / filename
        license_path = MODEL_DIR / details["license_file"]
        weights_hash = _download(
            details["url"],
            weights_path,
            expected_size=details.get("expected_size"),
            expected_sha384=details.get("expected_sha384"),
        )
        license_hash = _download(details["license_url"], license_path)
        os.chmod(weights_path, 0o600)
        os.chmod(license_path, 0o600)
        manifest_entry = {
            "source": details["url"],
            "license": details["license"],
            "license_source": details["license_source"],
            "sha256": weights_hash,
            "license_sha256": license_hash,
        }
        if details.get("expected_size") is not None:
            manifest_entry["size_bytes"] = str(details["expected_size"])
        if details.get("expected_sha384") is not None:
            manifest_entry["sha384"] = details["expected_sha384"]
        manifest[filename] = manifest_entry
        print(f"Downloaded {filename} ({details['license']})")

    manifest_path = MODEL_DIR / "model-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.chmod(manifest_path, 0o600)
    print(f"Model hashes and license references recorded in {manifest_path}")
    print("Review both saved license files before using these models.")


if __name__ == "__main__":
    main()
