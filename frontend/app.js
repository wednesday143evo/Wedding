const apiBaseUrl = window.WEDDING_FINDER_API_URL || window.location.origin;
const menuToggle = document.querySelector("#menu-toggle");
const nav = document.querySelector("#primary-nav");
const selfieForm = document.querySelector("#selfie-form");
const processingPanel = document.querySelector("#processing-panel");
const galleryPanel = document.querySelector("#gallery-panel");
const serviceNote = document.querySelector("#service-note");
const selfieInput = document.querySelector("#selfie-file");
const consentInput = document.querySelector("#face-consent");
const findMatchesButton = document.querySelector("#find-matches");
const previewImage = document.querySelector("#selfie-preview");
const cameraPanel = document.querySelector("#selfie-camera-panel");
const cameraVideo = document.querySelector("#selfie-camera");
const openCameraButton = document.querySelector("#open-selfie-camera");
const captureCameraButton = document.querySelector("#capture-selfie");
const galleryLoadMore = document.querySelector("#gallery-load-more");
const galleryDownloadAll = document.querySelector("#gallery-download-all");
const photoPreviewDialog = document.querySelector("#photo-preview-dialog");
const photoPreviewStatus = document.querySelector("#photo-preview-status");
const photoPreviewFullImage = document.querySelector("#photo-preview-image");
const weddingPhotoInput = document.querySelector("#wedding-photo-files");
const weddingPhotoUploadButton = document.querySelector("#wedding-photo-upload");
const weddingPhotoSelection = document.querySelector("#wedding-photo-selection");
const weddingPhotoStatus = document.querySelector("#wedding-photo-status");
const weddingPhotoProgress = document.querySelector("#wedding-photo-progress");
const weddingPhotoProgressLabel = document.querySelector("#wedding-photo-progress-label");
const uploadSuccessDialog = document.querySelector("#upload-success-dialog");
const uploadSuccessOk = document.querySelector("#upload-success-ok");
const uploadSuccessCopy = document.querySelector("#upload-success-copy");

let publicConfig = null;
let accessToken = createGuestAccessKey();
let previewUrl = null;
let galleryPhotos = [];
let galleryOffset = 0;
let galleryThreshold = null;
let galleryZipUrl = null;
let cameraStream = null;
const GALLERY_PAGE_SIZE = 24;
const MAX_WEDDING_PHOTO_BATCH_SIZE = 30;
const MAX_WEDDING_PHOTO_SIZE_BYTES = 10 * 1024 * 1024;
const SUPPORTED_IMAGE_MIMES = new Map([
  ["image/jpeg", "jpeg"],
  ["image/png", "png"],
  ["image/webp", "webp"],
  ["image/heic", "heif"],
  ["image/heif", "heif"],
]);
const SUPPORTED_IMAGE_EXTENSIONS = new Map([
  ["jpg", ["image/jpeg", "jpeg"]],
  ["jpeg", ["image/jpeg", "jpeg"]],
  ["png", ["image/png", "png"]],
  ["webp", ["image/webp", "webp"]],
  ["heic", ["image/heic", "heif"]],
  ["heif", ["image/heif", "heif"]],
]);

function supportedImageMimeType(file) {
  const extension = file.name.split(".").pop()?.toLowerCase();
  const extensionInfo = SUPPORTED_IMAGE_EXTENSIONS.get(extension);
  if (!extensionInfo) return null;

  const fileType = file.type.trim().toLowerCase();
  if (!fileType || fileType === "application/octet-stream") return extensionInfo[0];
  return SUPPORTED_IMAGE_MIMES.get(fileType) === extensionInfo[1] ? fileType : null;
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => {
      if (typeof reader.result !== "string") {
        reject(new Error(`Could not read ${file.name} as an image.`));
        return;
      }
      resolve(reader.result);
    });
    reader.addEventListener("error", () => {
      reject(reader.error || new Error(`Could not read ${file.name}.`));
    });
    reader.readAsDataURL(file);
  });
}

async function uploadWeddingPhotos() {
  const files = Array.from(weddingPhotoInput.files || []);
  if (!files.length) {
    weddingPhotoStatus.textContent = "Choose at least one photo to upload.";
    weddingPhotoStatus.dataset.state = "error";
    return;
  }
  if (files.length > MAX_WEDDING_PHOTO_BATCH_SIZE) {
    weddingPhotoStatus.textContent = `Choose no more than ${MAX_WEDDING_PHOTO_BATCH_SIZE} photos per batch.`;
    weddingPhotoStatus.dataset.state = "error";
    return;
  }
  const fileMimeTypes = files.map(supportedImageMimeType);
  const invalidFileIndex = fileMimeTypes.findIndex((mimeType) => !mimeType);
  const invalidFile = invalidFileIndex === -1 ? null : files[invalidFileIndex];
  if (invalidFile) {
    weddingPhotoStatus.textContent = `Choose a supported image file for ${invalidFile.name}.`;
    weddingPhotoStatus.dataset.state = "error";
    return;
  }
  const oversizedFile = files.find((file) => file.size > MAX_WEDDING_PHOTO_SIZE_BYTES);
  if (oversizedFile) {
    weddingPhotoStatus.textContent = `${oversizedFile.name} is over 10 MB. Choose a smaller photo.`;
    weddingPhotoStatus.dataset.state = "error";
    return;
  }

  weddingPhotoUploadButton.disabled = true;
  weddingPhotoInput.disabled = true;
  weddingPhotoStatus.dataset.state = "";
  weddingPhotoProgress.max = files.length;
  weddingPhotoProgress.value = 0;
  weddingPhotoProgress.classList.remove("is-hidden");
  weddingPhotoProgressLabel.textContent = `0 of ${files.length} photos uploaded`;
  let uploadedCount = 0;
  try {
    for (let index = 0; index < files.length; index += 1) {
      const file = files[index];
      weddingPhotoStatus.textContent = `Uploading photo ${index + 1} of ${files.length}: ${file.name}`;
      const readerResult = await readFileAsDataUrl(file);
      const base64Data = readerResult.split(",")[1];
      if (!base64Data) throw new Error(`Could not encode ${file.name} as an image.`);

      const response = await fetch(new URL("/api/gallery/upload", apiBaseUrl), {
        method: "POST",
        headers: { Accept: "application/json", "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: file.name,
          mimeType: fileMimeTypes[index],
          base64: base64Data,
        }),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(result.detail || `Upload failed for ${file.name} (${response.status}).`);
      }
      if (result.status !== "success") {
        throw new Error(`Upload failed for ${file.name}.`);
      }
      uploadedCount += 1;
      weddingPhotoProgress.value = uploadedCount;
      weddingPhotoProgressLabel.textContent = `${uploadedCount} of ${files.length} photos uploaded`;
    }

    weddingPhotoInput.value = "";
    weddingPhotoSelection.textContent = "Choose wedding photos";
    weddingPhotoStatus.textContent = "Photos uploaded successfully!";
    weddingPhotoStatus.dataset.state = "ok";
    uploadSuccessCopy.textContent =
      `${uploadedCount} photo${uploadedCount === 1 ? " has" : "s have"} been added to the wedding gallery.`;
    if (typeof uploadSuccessDialog.showModal === "function") {
      uploadSuccessDialog.showModal();
    }
  } catch (error) {
    const message = error.message || "Photo upload failed. Please try again.";
    weddingPhotoStatus.textContent =
      `${message} ${uploadedCount} of ${files.length} photos uploaded; the remaining photos were not uploaded.`;
    weddingPhotoStatus.dataset.state = "error";
  } finally {
    weddingPhotoInput.disabled = false;
    weddingPhotoUploadButton.disabled = weddingPhotoInput.files.length === 0;
  }
}

function showMessage(element, message, state = "error") {
  element.textContent = message;
  element.dataset.state = state;
}

function setStep(step) {
  const panels = {
    selfie: selfieForm,
    processing: processingPanel,
    gallery: galleryPanel,
  };
  Object.entries(panels).forEach(([name, panel]) => {
    panel.classList.toggle("is-hidden", name !== step);
  });
  const order = ["selfie", "processing", "gallery"];
  document.querySelectorAll("[data-step-indicator]").forEach((indicator) => {
    const index = order.indexOf(indicator.dataset.stepIndicator);
    const currentIndex = order.indexOf(step);
    indicator.classList.toggle("is-current", index === currentIndex);
    indicator.classList.toggle("is-complete", index >= 0 && index < currentIndex);
  });
}

async function loadConfig() {
  try {
    const response = await fetch(new URL("/config", apiBaseUrl), {
      headers: { Accept: "application/json" },
    });
    if (!response.ok) throw new Error(`Configuration request failed (${response.status})`);
    publicConfig = await response.json();
    if (publicConfig.wedding?.bride_name) {
      document.querySelector("[data-bride-name]").textContent = publicConfig.wedding.bride_name;
    }
    if (publicConfig.wedding?.groom_name) {
      document.querySelector("[data-groom-name]").textContent = publicConfig.wedding.groom_name;
    }
    if (publicConfig.wedding?.bride_name || publicConfig.wedding?.groom_name) {
      document.querySelector("#names-note").textContent =
        "Celebrating " +
        [publicConfig.wedding.bride_name, publicConfig.wedding.groom_name]
          .filter(Boolean)
          .join(" & ") +
        " and the people they hold close.";
    }
    const unavailableFeatures = [];
    if (!accessToken) {
      unavailableFeatures.push("This browser cannot create a private guest access key. Use a secure browser and try again.");
    }
    if (!publicConfig.matching_enabled) {
      unavailableFeatures.push(publicConfig.matching_reason || "Photo matching is not connected, so selfies cannot be uploaded yet.");
    }
    if (publicConfig.consent_policy) {
      document.querySelector("#search-retention").textContent =
        `${publicConfig.consent_policy.search_retention_minutes} minutes`;
      document.querySelector("#embedding-retention").textContent =
        `${publicConfig.consent_policy.embedding_retention_days} days`;
    }
    serviceNote.textContent = unavailableFeatures.join(" ");
    updateUploadState();
  } catch (error) {
    publicConfig = { configured: false, matching_enabled: false };
    serviceNote.textContent =
      "We couldn’t check the photo service just now. Your selfie will not be sent until the connection is available.";
    console.error("Could not load public app configuration:", error);
    updateUploadState();
  }
}

function createGuestAccessKey() {
  try {
    const existing = window.sessionStorage.getItem("wpf_guest_access_key");
    if (/^[0-9a-f]{64}$/.test(existing || "")) return existing;
  } catch {
  }
  if (!window.crypto?.getRandomValues) return null;
  const bytes = new Uint8Array(32);
  window.crypto.getRandomValues(bytes);
  const key = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  try {
    window.sessionStorage.setItem("wpf_guest_access_key", key);
  } catch {
  }
  return key;
}

function updateUploadState() {
  findMatchesButton.disabled =
    !accessToken || !selfieInput.files?.[0] || !consentInput.checked || !publicConfig?.matching_enabled;
}

function stopSelfieCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }
  cameraVideo.srcObject = null;
  cameraPanel.classList.add("is-hidden");
  openCameraButton.classList.remove("is-hidden");
}

async function startSelfieCamera() {
  const message = document.querySelector("#file-message");
  if (!navigator.mediaDevices?.getUserMedia) {
    showMessage(message, "Camera access is not available in this browser. Choose a photo to upload instead.");
    return;
  }

  openCameraButton.disabled = true;
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "user" } },
      audio: false,
    });
    cameraVideo.srcObject = cameraStream;
    await cameraVideo.play();
    cameraPanel.classList.remove("is-hidden");
    openCameraButton.classList.add("is-hidden");
    message.textContent = "";
  } catch (error) {
    stopSelfieCamera();
    const cameraMessage = error.name === "NotAllowedError" || error.name === "SecurityError"
      ? "Camera permission was denied. Allow camera access or choose a photo to upload."
      : error.name === "NotFoundError"
        ? "No camera was found. Choose a photo to upload instead."
        : "Could not open the camera. Choose a photo to upload instead.";
    showMessage(message, cameraMessage);
  } finally {
    openCameraButton.disabled = false;
  }
}

async function captureSelfieFromCamera() {
  const message = document.querySelector("#file-message");
  if (!cameraStream || !cameraVideo.videoWidth || !cameraVideo.videoHeight) {
    showMessage(message, "The camera is not ready yet. Wait a moment or choose a photo to upload.");
    return;
  }

  captureCameraButton.disabled = true;
  try {
    const scale = Math.min(1, 2560 / Math.max(cameraVideo.videoWidth, cameraVideo.videoHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(cameraVideo.videoWidth * scale);
    canvas.height = Math.round(cameraVideo.videoHeight * scale);
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not capture an image from the camera.");
    context.drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.88));
    if (!blob) throw new Error("Could not create a selfie image. Please try again.");

    const transfer = new DataTransfer();
    transfer.items.add(new File([blob], "selfie-camera.jpg", {
      type: "image/jpeg",
      lastModified: Date.now(),
    }));
    selfieInput.files = transfer.files;
    handleSelfieSelection();
    stopSelfieCamera();
    if (selfieInput.files?.[0]) {
      showMessage(message, "Selfie captured. Check the preview, then confirm consent to continue.", "ok");
    }
  } catch (error) {
    showMessage(message, error.message || "Could not capture a selfie. Please try again.");
  } finally {
    captureCameraButton.disabled = false;
  }
}

function handleSelfieSelection() {
  stopSelfieCamera();
  const file = selfieInput.files?.[0];
  const message = document.querySelector("#file-message");
  message.textContent = "";
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  if (!file) {
    document.querySelector("#upload-preview-wrap").classList.add("is-hidden");
    document.querySelector("#upload-icon").classList.remove("is-hidden");
    document.querySelector("#upload-title").textContent = "Choose a selfie photo";
    document.querySelector("#upload-subtitle").textContent = "JPG, PNG, WebP or HEIC/HEIF · up to 10 MB";
    updateUploadState();
    return;
  }
  if (!supportedImageMimeType(file)) {
    showMessage(message, "Choose a JPEG, PNG, WebP or HEIC/HEIF image.");
    selfieInput.value = "";
    updateUploadState();
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showMessage(message, "This image is over 10 MB. Choose a smaller file.");
    selfieInput.value = "";
    updateUploadState();
    return;
  }
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  document.querySelector("#upload-preview-wrap").classList.remove("is-hidden");
  document.querySelector("#upload-icon").classList.add("is-hidden");
  document.querySelector("#upload-title").textContent = file.name;
  document.querySelector("#upload-subtitle").textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB · Ready to upload`;
  updateUploadState();
}

function clearGalleryPreview() {
  if (photoPreviewDialog.open) photoPreviewDialog.close();
  closePhotoPreview();
}

function closePhotoPreview() {
  photoPreviewFullImage.onload = null;
  photoPreviewFullImage.onerror = null;
  photoPreviewFullImage.removeAttribute("src");
}

function openPhotoPreview(photo) {
  photoPreviewFullImage.classList.add("is-hidden");
  photoPreviewStatus.textContent = "Loading public wedding photo...";
  photoPreviewStatus.classList.remove("is-hidden");
  photoPreviewFullImage.onload = () => {
    photoPreviewFullImage.classList.remove("is-hidden");
    photoPreviewStatus.classList.add("is-hidden");
  };
  photoPreviewFullImage.onerror = () => {
    photoPreviewStatus.textContent = "Could not load this public photo. The wedding host may need to check Drive sharing.";
  };
  photoPreviewFullImage.src = photo.preview_url;
  photoPreviewDialog.showModal();
}

async function downloadGalleryZip() {
  if (!galleryZipUrl || !accessToken) return;
  galleryDownloadAll.disabled = true;
  galleryDownloadAll.setAttribute("aria-busy", "true");
  const originalLabel = galleryDownloadAll.textContent;
  galleryDownloadAll.textContent = "Preparing ZIP...";
  try {
    const response = await fetch(new URL(galleryZipUrl, apiBaseUrl), {
      headers: { Authorization: `Bearer ${accessToken}` },
      cache: "no-store",
    });
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.detail || `Could not prepare the ZIP (${response.status}).`);
    }
    const objectUrl = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = "wedding-gallery.zip";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 60_000);
  } catch (error) {
    showMessage(serviceNote, error.message);
  } finally {
    galleryDownloadAll.disabled = false;
    galleryDownloadAll.removeAttribute("aria-busy");
    galleryDownloadAll.textContent = originalLabel;
  }
}

function makeGalleryCard(photo) {
  const item = document.createElement("article");
  item.className = "gallery-item";
  const image = document.createElement("img");
  image.src = photo.view_url;
  image.alt = `Matching public wedding photograph: ${photo.name || "wedding photo"}`;
  image.loading = "lazy";
  image.onerror = () => {
    const message = document.createElement("p");
    message.className = "gallery-card-error";
    message.textContent = "Could not load this photo. Check that the Google Drive folder is public.";
    image.replaceWith(message);
  };
  const preview = document.createElement("button");
  preview.className = "gallery-preview";
  preview.type = "button";
  preview.setAttribute("aria-label", `Open public photo ${photo.name || "matching wedding photo"}`);
  preview.addEventListener("click", () => openPhotoPreview(photo));
  preview.append(image);

  const download = document.createElement("a");
  download.className = "gallery-download";
  download.href = photo.download_url;
  download.target = "_blank";
  download.rel = "noopener noreferrer";
  download.textContent = "Download photo ↓";

  const score = document.createElement("p");
  score.className = "gallery-score";
  const similarity = Number(photo.similarity_score);
  score.textContent = Number.isFinite(similarity)
    ? `Cosine similarity: ${similarity.toFixed(3)}`
    : "Matching photo";
  if (Number.isFinite(similarity)) {
    score.setAttribute("aria-label", `Cosine similarity ${similarity.toFixed(3)}; this is not a probability.`);
  }
  item.append(preview, download, score);
  return item;
}

async function renderNextGalleryPage() {
  const grid = document.querySelector("#gallery-grid");
  const loading = document.querySelector("#gallery-loading");
  if (galleryPhotos.length === 0) {
    const empty = document.createElement("p");
    empty.className = "gallery-empty";
    empty.textContent = "No matching photographs were found for this selfie. You can try another clear photo or check back with the wedding host.";
    grid.append(empty);
    loading.textContent = "Your matching list is ready.";
  } else {
    const page = galleryPhotos.slice(galleryOffset, galleryOffset + GALLERY_PAGE_SIZE);
    page.forEach((photo) => grid.append(makeGalleryCard(photo)));
    galleryOffset += page.length;
    loading.textContent = galleryOffset < galleryPhotos.length
      ? `Showing ${galleryOffset} of ${galleryPhotos.length} photographs.`
      : "All matching photographs are loaded.";
  }
  const total = galleryPhotos.length;
  const countText = total === 1 ? "One matching moment found" : `${total} matching moments found`;
  const thresholdText = Number.isFinite(galleryThreshold)
    ? ` at the ${galleryThreshold.toFixed(2)} cosine-similarity threshold`
    : "";
  document.querySelector("#gallery-summary").textContent = `${countText}${thresholdText}.`;
  galleryLoadMore.classList.toggle("is-hidden", galleryOffset >= total);
}

async function renderGallery(payload) {
  clearGalleryPreview();
  const grid = document.querySelector("#gallery-grid");
  grid.replaceChildren();
  galleryPhotos = Array.isArray(payload?.photos) ? payload.photos : [];
  galleryThreshold = Number(payload?.threshold);
  galleryZipUrl = payload?.download_all_url || null;
  galleryOffset = 0;
  setStep("gallery");
  galleryDownloadAll.disabled = !galleryZipUrl || galleryPhotos.length === 0;
  galleryDownloadAll.classList.toggle(
    "is-hidden",
    !galleryZipUrl || galleryPhotos.length === 0,
  );
  await renderNextGalleryPage();
}

async function waitForSearch(searchId) {
  const statusElement = document.querySelector("#processing-copy");
  for (let attempt = 0; attempt < 180; attempt += 1) {
    const response = await fetch(new URL(`/api/matches/${encodeURIComponent(searchId)}`, apiBaseUrl), {
      headers: { Authorization: `Bearer ${accessToken}`, Accept: "application/json" },
      cache: "no-store",
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(result.detail || `Could not check photo search (${response.status}).`);
    }
    if (result.status === "completed") return result;
    if (result.status === "failed") {
      throw new Error(result.error || "Photo matching could not be completed.");
    }
    statusElement.textContent = result.status === "queued"
      ? "Your private search is queued securely."
      : "Checking the wedding photographs for a match.";
    await new Promise((resolve) => window.setTimeout(resolve, 1000));
  }
  throw new Error("This search is taking longer than expected. Please try again.");
}

async function submitSelfie(event) {
  event.preventDefault();
  stopSelfieCamera();
  const file = selfieInput.files?.[0];
  const message = document.querySelector("#file-message");
  if (!accessToken) {
    showMessage(message, "This browser cannot create a private access key. Use a secure browser and try again.");
    return;
  }
  if (!file || !consentInput.checked) {
    showMessage(message, "Choose a selfie and confirm your consent before continuing.");
    return;
  }
  if (!publicConfig?.matching_enabled) {
    showMessage(
      message,
      "Photo matching isn’t connected yet, so your selfie has not been uploaded or processed. Please contact the wedding host.",
    );
    return;
  }

  setStep("processing");
  const formData = new FormData();
  formData.append("selfie", file);
  formData.append("consent", "true");
  formData.append("consent_version", publicConfig.consent_policy.version);
  try {
    const response = await fetch(new URL("/api/matches", apiBaseUrl), {
      method: "POST",
      headers: { Authorization: `Bearer ${accessToken}`, Accept: "application/json" },
      body: formData,
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(result.detail || result.message || `Photo matching failed (${response.status}).`);
    }
    if (result.status !== "queued" || typeof result.search_id !== "string") {
      throw new Error("The matching service did not start a valid private search.");
    }
    const completed = await waitForSearch(result.search_id);
    await renderGallery(completed);
  } catch (error) {
    setStep("selfie");
    showMessage(message, error.message);
  }
}

async function deleteGuestData(button) {
  if (!accessToken) {
    showMessage(serviceNote, "This browser session has no private guest access key.");
    return;
  }
  if (!window.confirm("Delete your saved search results and biometric consent records? Wedding photo embeddings are not linked to your account and expire automatically.")) {
    return;
  }
  button.disabled = true;
  try {
    const response = await fetch(new URL("/api/privacy/my-data", apiBaseUrl), {
      method: "DELETE",
      headers: { Authorization: `Bearer ${accessToken}`, Accept: "application/json" },
      cache: "no-store",
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(result.detail || `Could not delete saved search data (${response.status}).`);
    }
    clearGalleryPreview();
    galleryPhotos = [];
    galleryThreshold = null;
    galleryZipUrl = null;
    selfieInput.value = "";
    consentInput.checked = false;
    handleSelfieSelection();
    setStep("selfie");
    showMessage(serviceNote, "Your saved search results and consent records were deleted.", "ok");
  } catch (error) {
    showMessage(serviceNote, error.message);
  } finally {
    button.disabled = false;
  }
}

if (menuToggle && nav) {
  menuToggle.addEventListener("click", () => {
    const expanded = menuToggle.getAttribute("aria-expanded") === "true";
    menuToggle.setAttribute("aria-expanded", String(!expanded));
    menuToggle.setAttribute("aria-label", expanded ? "Open navigation" : "Close navigation");
    nav.classList.toggle("is-open", !expanded);
  });

  nav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      nav.classList.remove("is-open");
      menuToggle.setAttribute("aria-expanded", "false");
      menuToggle.setAttribute("aria-label", "Open navigation");
    });
  });
}

selfieForm.addEventListener("submit", submitSelfie);
selfieInput.addEventListener("change", handleSelfieSelection);
consentInput.addEventListener("change", updateUploadState);
openCameraButton.addEventListener("click", startSelfieCamera);
captureCameraButton.addEventListener("click", captureSelfieFromCamera);
document.querySelector("#cancel-selfie-camera").addEventListener("click", stopSelfieCamera);
window.addEventListener("pagehide", stopSelfieCamera);

document.querySelector("#find-again").addEventListener("click", () => {
  stopSelfieCamera();
  clearGalleryPreview();
  galleryPhotos = [];
  galleryZipUrl = null;
  selfieInput.value = "";
  consentInput.checked = false;
  handleSelfieSelection();
  setStep("selfie");
});
galleryDownloadAll.addEventListener("click", downloadGalleryZip);
galleryLoadMore.addEventListener("click", async () => {
  galleryLoadMore.disabled = true;
  try {
    await renderNextGalleryPage();
  } catch (error) {
    showMessage(serviceNote, error.message);
  } finally {
    galleryLoadMore.disabled = false;
  }
});
document.querySelector("#photo-preview-close").addEventListener("click", () => {
  photoPreviewDialog.close();
});
photoPreviewDialog.addEventListener("click", (event) => {
  if (event.target === photoPreviewDialog) photoPreviewDialog.close();
});
photoPreviewDialog.addEventListener("close", closePhotoPreview);
document.querySelector("#delete-my-data").addEventListener("click", (event) => {
  deleteGuestData(event.currentTarget);
});
document.querySelector("#delete-gallery-data").addEventListener("click", (event) => {
  deleteGuestData(event.currentTarget);
});
weddingPhotoInput.addEventListener("change", () => {
  const count = weddingPhotoInput.files.length;
  const invalidFile = Array.from(weddingPhotoInput.files).find(
    (file) => !supportedImageMimeType(file),
  );
  const oversizedFile = Array.from(weddingPhotoInput.files).find(
    (file) => file.size > MAX_WEDDING_PHOTO_SIZE_BYTES,
  );
  weddingPhotoSelection.textContent = count
    ? `${count} photo${count === 1 ? "" : "s"} selected`
    : "Choose wedding photos";
  weddingPhotoUploadButton.disabled =
    count === 0 ||
    count > MAX_WEDDING_PHOTO_BATCH_SIZE ||
    Boolean(invalidFile) ||
    Boolean(oversizedFile);
  if (invalidFile) {
    weddingPhotoStatus.textContent = `Choose a supported image file for ${invalidFile.name}.`;
    weddingPhotoStatus.dataset.state = "error";
  } else if (oversizedFile) {
    weddingPhotoStatus.textContent = `${oversizedFile.name} is over 10 MB. Choose a smaller photo.`;
    weddingPhotoStatus.dataset.state = "error";
  } else {
    weddingPhotoStatus.textContent = "";
    weddingPhotoStatus.dataset.state = "";
  }
  weddingPhotoProgress.value = 0;
  weddingPhotoProgress.classList.add("is-hidden");
  weddingPhotoProgressLabel.textContent = "";
  weddingPhotoStatus.textContent = "";
  weddingPhotoStatus.dataset.state = "";
  if (count > MAX_WEDDING_PHOTO_BATCH_SIZE) {
    weddingPhotoStatus.textContent = `Choose no more than ${MAX_WEDDING_PHOTO_BATCH_SIZE} photos per batch.`;
    weddingPhotoStatus.dataset.state = "error";
  }
});
weddingPhotoUploadButton.addEventListener("click", uploadWeddingPhotos);
uploadSuccessOk.addEventListener("click", () => {
  uploadSuccessDialog.close();
  weddingPhotoSelection.scrollIntoView({ behavior: "smooth", block: "center" });
});
uploadSuccessDialog.addEventListener("click", (event) => {
  const bounds = uploadSuccessDialog.getBoundingClientRect();
  const clickedOutside =
    event.clientX < bounds.left ||
    event.clientX > bounds.right ||
    event.clientY < bounds.top ||
    event.clientY > bounds.bottom;
  if (clickedOutside) uploadSuccessDialog.close();
});
setStep("selfie");
loadConfig();
