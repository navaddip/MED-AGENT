export function getApiBaseUrl() {
  const raw = import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000";
  return String(raw).replace(/\/+$/, "");
}

export class ApiError extends Error {
  constructor(message, { status = 0, errorType = "ApiError", isOffline = false } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorType = errorType;
    this.isOffline = isOffline;
  }
}

async function parseErrorResponse(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (payload && typeof payload === "object") {
    const errorType = payload.error_type || `HTTP_${response.status}`;
    if (typeof payload.detail === "string") {
      return new ApiError(payload.detail, { status: response.status, errorType });
    }
    if (Array.isArray(payload.detail)) {
      const joined = payload.detail
        .map((item) => item?.msg || JSON.stringify(item))
        .join("; ");
      return new ApiError(joined || "Request validation failed.", {
        status: response.status,
        errorType: "ValidationError",
      });
    }
  }

  return new ApiError(`Request failed with HTTP ${response.status}.`, {
    status: response.status,
    errorType: `HTTP_${response.status}`,
  });
}

async function requestJson(path, options = {}, baseUrl = getApiBaseUrl()) {
  const url = `${baseUrl}${path}`;
  let response;
  try {
    response = await fetch(url, options);
  } catch (err) {
    throw new ApiError(
      `Backend API unreachable at ${baseUrl}. Ensure the FastAPI server is running locally (${err?.message || "network error"}).`,
      {
        status: 0,
        errorType: "BackendOfflineError",
        isOffline: true,
      },
    );
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  return response.json();
}

export function fetchHealth(baseUrl = getApiBaseUrl(), signal) {
  return requestJson("/health", { method: "GET", signal }, baseUrl);
}

export function fetchModelInfo(baseUrl = getApiBaseUrl(), signal) {
  return requestJson("/model-info", { method: "GET", signal }, baseUrl);
}

export function predictImage(file, baseUrl = getApiBaseUrl(), signal) {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson("/predict", { method: "POST", body: formData, signal }, baseUrl);
}

export function explainImage(
  file,
  targetClass = "",
  baseUrl = getApiBaseUrl(),
  signal,
  method = "gradcam",
) {
  const formData = new FormData();
  formData.append("file", file);
  if (targetClass && targetClass.trim()) {
    formData.append("target_class", targetClass.trim());
  }
  formData.append("method", method || "gradcam");
  return requestJson("/explain", { method: "POST", body: formData, signal }, baseUrl);
}

export function retrieveEvidence(query, topK = 5, baseUrl = getApiBaseUrl(), signal) {
  return requestJson(
    "/retrieve",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: topK }),
      signal,
    },
    baseUrl,
  );
}

export function askQuestion(
  question,
  topK = 5,
  temperature = 0.1,
  baseUrl = getApiBaseUrl(),
  signal,
) {
  return requestJson(
    "/ask",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK, temperature }),
      signal,
    },
    baseUrl,
  );
}

export function chatQuestion(
  question,
  topK = 5,
  temperature = 0.1,
  baseUrl = getApiBaseUrl(),
  signal,
) {
  return requestJson(
    "/chat",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK, temperature }),
      signal,
    },
    baseUrl,
  );
}

export function analyzeCase(
  {
    file,
    question = "",
    explainClass = "",
    includeGradcam = true,
    topK = 5,
    explainMethod = "gradcam",
  },
  baseUrl = getApiBaseUrl(),
  signal,
) {
  const formData = new FormData();
  formData.append("file", file);
  if (question && question.trim()) {
    formData.append("question", question.trim());
  }
  if (explainClass && explainClass.trim()) {
    formData.append("explain_class", explainClass.trim());
  }
  formData.append("include_gradcam", includeGradcam ? "true" : "false");
  formData.append("top_k", String(topK));
  formData.append("explain_method", explainMethod || "gradcam");
  return requestJson("/analyze", { method: "POST", body: formData, signal }, baseUrl);
}
