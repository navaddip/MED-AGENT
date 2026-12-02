import React, { useRef, useState } from "react";
import { ALLOWED_IMAGE_EXTENSIONS, MAX_UPLOAD_MB, formatBytes } from "../utils/fileValidation";

const CANONICAL_CLASSES = [
  "Atelectasis",
  "Cardiomegaly",
  "Effusion",
  "Infiltration",
  "Mass",
  "Nodule",
  "Pneumonia",
  "Pneumothorax",
  "Consolidation",
  "Edema",
  "Emphysema",
  "Fibrosis",
  "Pleural_Thickening",
  "Hernia",
  "No Finding",
];

export default function ChatComposer({
  selectedFile,
  previewUrl,
  imageDimensions,
  fileError,
  onDismissFileError,
  onFileSelected,
  onClearFile,
  onLoadSyntheticDemo,
  activeSessionFile,
  onReattachSessionFile,
  prompt,
  onPromptChange,
  imageMode,
  onImageModeChange,
  textMode,
  onTextModeChange,
  explainClass,
  onExplainClassChange,
  explainMethod,
  onExplainMethodChange,
  topK,
  onTopKChange,
  temperature,
  onTemperatureChange,
  diseaseClasses,
  loading,
  backendOffline,
  showGuardrailTools,
  onSend,
}) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const [showPreviewAdjust, setShowPreviewAdjust] = useState(false);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [invertGray, setInvertGray] = useState(false);

  const classes = diseaseClasses?.length ? diseaseClasses : CANONICAL_CLASSES;
  const hasValidImage = Boolean(selectedFile && !fileError);
  const canSubmit = !loading && !backendOffline && (hasValidImage || Boolean(prompt.trim()));

  const handleInputChange = (e) => {
    const file = e.target.files?.[0];
    if (file) onFileSelected(file);
    e.target.value = "";
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) onFileSelected(file);
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSubmit) {
        onSend();
      }
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (canSubmit) {
      onSend();
    }
  };

  const simulateInvalidFile = (kind) => {
    if (kind === "pdf") {
      onFileSelected(new File([new Uint8Array([37, 80, 68, 70])], "radiology_report.pdf", { type: "application/pdf" }));
    } else if (kind === "empty") {
      onFileSelected(new File([], "empty_scan.png", { type: "image/png" }));
    } else if (kind === "corrupt") {
      onFileSelected(new File(["not_a_real_png_stream"], "corrupt_header.png", { type: "image/png" }));
    } else if (kind === "oversize") {
      const f = new File([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])], "huge_scan.png", {
        type: "image/png",
      });
      Object.defineProperty(f, "size", { value: 20 * 1024 * 1024 });
      onFileSelected(f);
    }
  };

  const filterCss = `brightness(${brightness}%) contrast(${contrast}%) invert(${invertGray ? 100 : 0}%)`;

  const submitLabel = loading
    ? hasValidImage
      ? "Analyzing..."
      : "Thinking..."
    : hasValidImage
      ? imageMode === "predict"
        ? "Predict Scores"
        : imageMode === "explain"
          ? "Generate Heatmap"
          : "Analyze & Send"
      : textMode === "retrieve"
        ? "Retrieve"
        : "Send";

  return (
    <div
      className={`chat-composer-wrap ${isDragging ? "dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
    >
      <div className="chat-composer-inner">
        {showGuardrailTools && (
          <div className="callout callout-info guardrail-bar" role="region" aria-label="Simulate invalid upload inputs">
            <span>
              <strong>Upload Validation Simulator:</strong> Test client &amp; server upload rejections (max{" "}
              {MAX_UPLOAD_MB} MB):
            </span>
            <div className="chip-actions">
              <button type="button" className="mini-chip" onClick={() => simulateInvalidFile("pdf")}>
                Test .pdf
              </button>
              <button type="button" className="mini-chip" onClick={() => simulateInvalidFile("empty")}>
                Test 0-Byte
              </button>
              <button type="button" className="mini-chip" onClick={() => simulateInvalidFile("corrupt")}>
                Test Corrupt PNG
              </button>
              <button type="button" className="mini-chip" onClick={() => simulateInvalidFile("oversize")}>
                Test &gt;{MAX_UPLOAD_MB} MB
              </button>
            </div>
          </div>
        )}

        {fileError && (
          <div className="callout callout-error composer-alert" role="alert">
            <div>
              <strong>File Validation Error:</strong> {fileError}
            </div>
            <button type="button" className="btn btn-small btn-secondary" onClick={onDismissFileError}>
              Dismiss
            </button>
          </div>
        )}

        {hasValidImage && (
          <div className="staged-attachment">
            <div className="staged-main">
              {previewUrl && (
                <img
                  src={previewUrl}
                  alt={`Staged X-ray preview: ${selectedFile.name}`}
                  className="staged-thumb"
                  style={{ filter: filterCss }}
                />
              )}
              <div className="staged-meta">
                <strong>{selectedFile.name}</strong>
                <span className="muted-text">
                  {formatBytes(selectedFile.size)}
                  {imageDimensions ? ` · ${imageDimensions.width}×${imageDimensions.height} px` : ""}
                </span>
              </div>
            </div>
            <div className="staged-actions">
              <button
                type="button"
                className="btn btn-small btn-secondary"
                onClick={() => setShowPreviewAdjust((v) => !v)}
              >
                {showPreviewAdjust ? "Hide Windowing" : "Window / Invert"}
              </button>
              <button
                type="button"
                className="btn btn-small btn-danger-outline"
                onClick={onClearFile}
                disabled={loading}
              >
                Remove
              </button>
            </div>
          </div>
        )}

        {hasValidImage && showPreviewAdjust && (
          <div className="composer-window-bar" aria-label="Display-only radiograph windowing controls">
            <label>
              Brightness ({brightness}%)
              <input
                type="range"
                min="60"
                max="150"
                value={brightness}
                onChange={(e) => setBrightness(Number(e.target.value))}
              />
            </label>
            <label>
              Contrast ({contrast}%)
              <input
                type="range"
                min="60"
                max="180"
                value={contrast}
                onChange={(e) => setContrast(Number(e.target.value))}
              />
            </label>
            <button
              type="button"
              className={`btn btn-small ${invertGray ? "btn-primary" : "btn-secondary"}`}
              aria-pressed={invertGray}
              onClick={() => setInvertGray((v) => !v)}
            >
              {invertGray ? "Inverted: On" : "Invert Grayscale"}
            </button>
            <span className="muted-text">Display only — backend receives original bytes.</span>
          </div>
        )}

        {!hasValidImage && activeSessionFile && (
          <div className="reattach-bar">
            <span className="muted-text">
              Text follow-ups query <code>/chat</code> directly. Active thread scan:{" "}
              <strong>{activeSessionFile.name}</strong>
            </span>
            <button
              type="button"
              className="mini-chip"
              onClick={onReattachSessionFile}
              disabled={loading}
            >
              Re-attach {activeSessionFile.name}
            </button>
          </div>
        )}

        <form className="composer-box" onSubmit={handleSubmit}>
          <input
            ref={inputRef}
            id="xray-upload-input"
            type="file"
            accept={ALLOWED_IMAGE_EXTENSIONS.join(",")}
            onChange={handleInputChange}
            className="sr-only"
            aria-label="Attach chest X-ray image"
          />

          <textarea
            id="chat-prompt-input"
            rows={2}
            value={prompt}
            onChange={(e) => onPromptChange(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading}
            placeholder={
              hasValidImage
                ? "Ask about this X-ray or leave blank to auto-query top predicted labels (Enter to send)..."
                : "Message MedAgent — ask about Atelectasis, Pleural Effusion, or attach a chest X-ray below (Enter to send)..."
            }
          />

          <div className="composer-toolbar">
            <div className="composer-pills">
              <label htmlFor="xray-upload-input" className="btn btn-small btn-secondary" role="button" tabIndex={0}>
                + Attach X-Ray
              </label>
              <button
                type="button"
                className="btn btn-small btn-accent"
                onClick={onLoadSyntheticDemo}
                disabled={loading}
              >
                Demo Phantom
              </button>

              {hasValidImage ? (
                <>
                  <select
                    id="image-mode-select"
                    aria-label="Image workflow mode"
                    value={imageMode}
                    onChange={(e) => onImageModeChange(e.target.value)}
                    disabled={loading}
                  >
                    <option value="analyze">Integrated Analysis</option>
                    <option value="predict">Predict Only</option>
                    <option value="explain">Grad-CAM Only</option>
                  </select>
                  <select
                    id="explain-method-select"
                    aria-label="Attribution Method"
                    value={explainMethod}
                    onChange={(e) => onExplainMethodChange(e.target.value)}
                    disabled={loading}
                  >
                    <option value="gradcam">Grad-CAM</option>
                    <option value="gradcam++">Grad-CAM++</option>
                  </select>
                  <select
                    id="explain-class-select"
                    aria-label="Grad-CAM Target Class"
                    value={explainClass}
                    onChange={(e) => onExplainClassChange(e.target.value)}
                    disabled={loading}
                  >
                    <option value="">Auto Class</option>
                    {classes.map((cls) => (
                      <option key={cls} value={cls}>
                        {cls}
                      </option>
                    ))}
                  </select>
                </>
              ) : (
                <>
                  <select
                    id="text-mode-select"
                    aria-label="Knowledge query mode"
                    value={textMode}
                    onChange={(e) => onTextModeChange(e.target.value)}
                    disabled={loading}
                  >
                    <option value="chat">Cited QA (/chat)</option>
                    <option value="retrieve">Retrieve Only (/retrieve)</option>
                  </select>
                  <select
                    id="rag-temperature-select"
                    aria-label="Ollama Temperature"
                    value={temperature}
                    onChange={(e) => onTemperatureChange(Number(e.target.value))}
                    disabled={loading || textMode === "retrieve"}
                  >
                    <option value={0.1}>Temp 0.1</option>
                    <option value={0.0}>Temp 0.0</option>
                    <option value={0.3}>Temp 0.3</option>
                  </select>
                </>
              )}

              <select
                id="top-k-select"
                aria-label="Retrieved Chunks"
                value={topK}
                onChange={(e) => onTopKChange(Number(e.target.value))}
                disabled={loading}
              >
                <option value={3}>Top-3 KB</option>
                <option value={5}>Top-5 KB</option>
                <option value={8}>Top-8 KB</option>
              </select>
            </div>

            <button type="submit" className="btn btn-primary composer-send-btn" disabled={!canSubmit}>
              {submitLabel}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
