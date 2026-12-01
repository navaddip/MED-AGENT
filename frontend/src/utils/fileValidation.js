export const ALLOWED_IMAGE_EXTENSIONS = [
  ".png",
  ".jpg",
  ".jpeg",
  ".bmp",
  ".webp",
  ".tif",
  ".tiff",
];

export const MAX_UPLOAD_MB = 15;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

export function getFileExtension(filename = "") {
  const idx = filename.lastIndexOf(".");
  return idx >= 0 ? filename.slice(idx).toLowerCase() : "";
}

export function formatBytes(bytes = 0) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Validate a user-selected File against backend extension, MIME, emptiness, and byte caps.
 */
export function validateImageFile(file, maxBytes = MAX_UPLOAD_BYTES) {
  if (!file) {
    return {
      valid: false,
      code: "MISSING_FILE",
      message: "Please choose a chest radiograph image file first.",
    };
  }

  const ext = getFileExtension(file.name);
  if (!ALLOWED_IMAGE_EXTENSIONS.includes(ext)) {
    return {
      valid: false,
      code: "UNSUPPORTED_TYPE",
      message: `Unsupported file extension "${ext || "none"}". Allowed image formats: ${ALLOWED_IMAGE_EXTENSIONS.join(", ")}.`,
    };
  }

  const mime = (file.type || "").split(";")[0].trim().toLowerCase();
  if (mime && !mime.startsWith("image/") && mime !== "application/octet-stream") {
    return {
      valid: false,
      code: "UNSUPPORTED_MIME",
      message: `Unsupported content type "${mime}". Expected an image file.`,
    };
  }

  if (file.size === 0) {
    return {
      valid: false,
      code: "EMPTY_FILE",
      message: "Selected image file is empty (0 bytes).",
    };
  }

  if (file.size > maxBytes) {
    const limitMb = (maxBytes / (1024 * 1024)).toFixed(0);
    return {
      valid: false,
      code: "FILE_TOO_LARGE",
      message: `Selected file (${formatBytes(file.size)}) exceeds the ${limitMb} MB upload limit.`,
    };
  }

  return { valid: true, code: "OK", message: "" };
}

async function readSliceAsBytes(blob) {
  if (typeof blob.arrayBuffer === "function") {
    const buf = await blob.arrayBuffer();
    return new Uint8Array(buf);
  }
  if (typeof FileReader !== "undefined") {
    const buf = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error || new Error("Failed reading file header bytes."));
      reader.readAsArrayBuffer(blob);
    });
    return new Uint8Array(buf);
  }
  return null;
}

/**
 * Inspect initial magic bytes to catch obvious corrupted or misnamed text files before upload.
 */
export async function checkImageSignature(file) {
  if (!file || typeof file.slice !== "function" || file.size < 4) {
    return { ok: false, reason: "File is too small to be a valid radiograph image." };
  }
  const bytes = await readSliceAsBytes(file.slice(0, 12));
  if (!bytes) {
    return { ok: true, reason: "" };
  }
  const isPng =
    bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47;
  const isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  const isBmp = bytes[0] === 0x42 && bytes[1] === 0x4d;
  const isTiff =
    (bytes[0] === 0x49 && bytes[1] === 0x49 && bytes[2] === 0x2a && bytes[3] === 0x00) ||
    (bytes[0] === 0x4d && bytes[1] === 0x4d && bytes[2] === 0x00 && bytes[3] === 0x2a);
  const isWebp =
    bytes.length >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50;

  if (isPng || isJpeg || isBmp || isTiff || isWebp) {
    return { ok: true, reason: "" };
  }
  return {
    ok: false,
    reason:
      "Invalid image file bytes detected (the file header does not match PNG, JPEG, BMP, TIFF, or WebP).",
  };
}
