import React, { useRef, useState } from "react";
import { ALLOWED_IMAGE_EXTENSIONS, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, formatBytes } from "../utils/fileValidation";

const SAMPLE_QUESTIONS = [
  { label: "Pleural Effusion", text: "What is pleural effusion and what are common symptoms?" },
  { label: "Atelectasis", text: "What causes atelectasis and how does it affect the lungs?" },
  { label: "OOS Metformin (Abstention Check)", text: "What is the dosage of metformin for type 2 diabetes?" },
];

const DISEASE_CLASSES = [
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

export default function UploadPanel({
  selectedFile,
  previewUrl,
  imageDimensions,
  onImageLoad,
  fileError,
  onFileSelected,
  onClearFile,
  onLoadSyntheticDemo,
  question,
  onQuestionChange,
  explainClass,
  onExplainClassChange,
  explainMethod,
  onExplainMethodChange,
  includeGradcam,
  onIncludeGradcamChange,
  topK,
  onTopKChange,
  diseaseClasses,
  loadingState,
  onRunAnalyze,
  onRunPredict,
  onRunExplain,
  backendOffline,
}) {
  const inputRef = useRef(null);
  const classes = diseaseClasses?.length ? diseaseClasses : DISEASE_CLASSES;

  // Interactive visual window/level display state (strictly CSS preview — never alters uploaded bytes)
  const [zoom, setZoom] = useState(1);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [inverted, setInverted] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [showSandboxTools, setShowSandboxTools] = useState(false);

  const handleInputChange = (e) => {
    const file = e.target.files?.[0] || null;
    if (file) {
      onFileSelected(file);
    }
    e.target.value = "";
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0] || null;
    if (file) {
      onFileSelected(file);
    }
  };

  const resetViewport = () => {
    setZoom(1);
    setBrightness(100);
    setContrast(100);
    setInverted(false);
  };

  const triggerSimulatedBadFile = (kind) => {
    if (kind === "pdf") {
      onFileSelected(new File(["%PDF-1.4\n%simulated report"], "clinical_note.pdf", { type: "application/pdf" }));
    } else if (kind === "empty") {
      onFileSelected(new File([], "empty_radiograph.png", { type: "image/png" }));
    } else if (kind === "corrupt") {
      onFileSelected(new File(["plain ascii not an image"], "corrupt_header.png", { type: "image/png" }));
    } else if (kind === "oversized") {
      const f = new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 1])], "oversized_scan.png", {
        type: "image/png",
      });
      Object.defineProperty(f, "size", { value: MAX_UPLOAD_BYTES + 1024 * 1024 });
      onFileSelected(f);
    }
  };

  const busy = Boolean(loadingState.active);
  const filterStyle = `brightness(${brightness}%) contrast(${contrast}%) ${inverted ? "invert(1)" : ""}`.trim();

  return (
    <section aria-labelledby="upload-heading" className="panel-stack">
      <div className="card">
        <div className="section-head">
          <div>
            <h2 id="upload-heading">Interactive Radiograph Workbench &amp; Analysis Controls</h2>
            <p className="muted-text">
              Accepted formats: {ALLOWED_IMAGE_EXTENSIONS.join(", ")} (up to {MAX_UPLOAD_MB} MB). Uploaded files are
              deleted immediately after local inference.
            </p>
          </div>
          <div className="button-row">
            <button type="button" className="btn btn-accent btn-small" onClick={onLoadSyntheticDemo} disabled={busy}>
              Load Test Phantom PNG
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-small"
              onClick={() => setShowSandboxTools((v) => !v)}
              aria-expanded={showSandboxTools}
            >
              {showSandboxTools ? "Hide Validation Tester" : "Test Upload Guardrails"}
            </button>
          </div>
        </div>

        {showSandboxTools && (
          <div className="callout callout-info guardrail-tester" role="region" aria-label="Upload validation tester">
            <div className="section-head" style={{ marginBottom: "0.4rem" }}>
              <strong>Interactive Guardrail Sandbox (Click to Test Client Rejections):</strong>
            </div>
            <div className="button-row">
              <button type="button" className="btn btn-small btn-secondary" onClick={() => triggerSimulatedBadFile("pdf")}>
                Simulate .PDF Upload
              </button>
              <button type="button" className="btn btn-small btn-secondary" onClick={() => triggerSimulatedBadFile("empty")}>
                Simulate 0-Byte File
              </button>
              <button type="button" className="btn btn-small btn-secondary" onClick={() => triggerSimulatedBadFile("corrupt")}>
                Simulate Corrupt .PNG
              </button>
              <button type="button" className="btn btn-small btn-secondary" onClick={() => triggerSimulatedBadFile("oversized")}>
                Simulate &gt;{MAX_UPLOAD_MB} MB File
              </button>
            </div>
          </div>
        )}

        <div className="upload-layout">
          <div className="upload-column">
            <div
              className={`dropzone ${selectedFile ? "has-file" : ""} ${isDragging ? "dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
            >
              <input
                ref={inputRef}
                id="xray-upload-input"
                type="file"
                accept={ALLOWED_IMAGE_EXTENSIONS.join(",")}
                onChange={handleInputChange}
                className="sr-only"
                aria-describedby="upload-help-text"
              />
              {!selectedFile ? (
                <div className="dropzone-empty">
                  <p className="dropzone-title">Drop a chest radiograph image here or browse locally</p>
                  <p id="upload-help-text" className="muted-text">
                    Non-image files, empty files, corrupted headers, and files above {MAX_UPLOAD_MB} MB are rejected.
                  </p>
                  <div className="button-row" style={{ justifyContent: "center" }}>
                    <label htmlFor="xray-upload-input" className="btn btn-primary" role="button" tabIndex={0}>
                      Choose X-Ray Image
                    </label>
                    <button type="button" className="btn btn-secondary" onClick={onLoadSyntheticDemo}>
                      Try Synthetic Phantom
                    </button>
                  </div>
                </div>
              ) : (
                <div className="preview-box">
                  <div className="preview-media interactive-viewport">
                    {previewUrl ? (
                      <img
                        src={previewUrl}
                        alt={`Uploaded radiograph preview: ${selectedFile.name}`}
                        className="xray-preview-img"
                        style={{
                          transform: `scale(${zoom})`,
                          filter: filterStyle,
                        }}
                        onLoad={onImageLoad}
                      />
                    ) : (
                      <div className="preview-placeholder">Preview unavailable in browser</div>
                    )}
                  </div>

                  {/* Interactive radiographic display controls */}
                  <div className="viewport-toolbar" aria-label="Radiograph display windowing controls">
                    <div className="slider-control">
                      <label htmlFor="zoom-slider">Zoom ({zoom.toFixed(1)}×)</label>
                      <input
                        id="zoom-slider"
                        type="range"
                        min="1"
                        max="2.5"
                        step="0.1"
                        value={zoom}
                        onChange={(e) => setZoom(Number(e.target.value))}
                      />
                    </div>
                    <div className="slider-control">
                      <label htmlFor="brightness-slider">Brightness ({brightness}%)</label>
                      <input
                        id="brightness-slider"
                        type="range"
                        min="60"
                        max="150"
                        step="5"
                        value={brightness}
                        onChange={(e) => setBrightness(Number(e.target.value))}
                      />
                    </div>
                    <div className="slider-control">
                      <label htmlFor="contrast-slider">Contrast ({contrast}%)</label>
                      <input
                        id="contrast-slider"
                        type="range"
                        min="60"
                        max="180"
                        step="5"
                        value={contrast}
                        onChange={(e) => setContrast(Number(e.target.value))}
                      />
                    </div>
                    <div className="button-row">
                      <button
                        type="button"
                        className={`btn btn-small ${inverted ? "btn-primary" : "btn-secondary"}`}
                        aria-pressed={inverted}
                        onClick={() => setInverted((v) => !v)}
                      >
                        {inverted ? "Inverted: On" : "Invert Grayscale"}
                      </button>
                      <button type="button" className="btn btn-small btn-secondary" onClick={resetViewport}>
                        Reset View
                      </button>
                    </div>
                    <span className="muted-text" style={{ fontSize: "0.78rem" }}>
                      Display-only adjustment — backend always receives unmodified original file bytes.
                    </span>
                  </div>

                  <div className="preview-meta">
                    <p className="file-name" title={selectedFile.name}>
                      {selectedFile.name}
                    </p>
                    <p className="muted-text">
                      Size: {formatBytes(selectedFile.size)}
                      {imageDimensions ? ` · ${imageDimensions.width}×${imageDimensions.height} px` : ""}
                    </p>
                    <div className="button-row">
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() => inputRef.current?.click()}
                        disabled={busy}
                      >
                        Replace Image
                      </button>
                      <button
                        type="button"
                        className="btn btn-danger-outline"
                        onClick={() => {
                          resetViewport();
                          onClearFile();
                        }}
                        disabled={busy}
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {fileError && (
              <div className="callout callout-error" role="alert">
                <strong>File Validation Error:</strong> {fileError}
              </div>
            )}
          </div>

          <div className="controls-column">
            <div className="form-field">
              <label htmlFor="analysis-question">Optional Knowledge Question (for RAG Retrieval &amp; Answer)</label>
              <textarea
                id="analysis-question"
                rows={3}
                value={question}
                onChange={(e) => onQuestionChange(e.target.value)}
                placeholder="Leave blank to auto-query top predicted labels, or ask e.g. 'What is pleural effusion?'"
                disabled={busy}
              />
              <div className="chip-actions" aria-label="Sample questions">
                {SAMPLE_QUESTIONS.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    className={`mini-chip ${question === sample.text ? "active" : ""}`}
                    onClick={() => onQuestionChange(sample.text)}
                    disabled={busy}
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="form-row">
              <div className="form-field">
                <label htmlFor="explain-class-select">Grad-CAM Target Class</label>
                <select
                  id="explain-class-select"
                  value={explainClass}
                  onChange={(e) => onExplainClassChange(e.target.value)}
                  disabled={busy}
                >
                  <option value="">Auto (Top Predicted Probability)</option>
                  {classes.map((cls) => (
                    <option key={cls} value={cls}>
                      {cls}
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-field">
                <label htmlFor="explain-method-select">Attribution Method</label>
                <select
                  id="explain-method-select"
                  value={explainMethod || "gradcam"}
                  onChange={(e) => onExplainMethodChange?.(e.target.value)}
                  disabled={busy}
                >
                  <option value="gradcam">Grad-CAM</option>
                  <option value="gradcam++">Grad-CAM++</option>
                </select>
              </div>

              <div className="form-field">
                <label htmlFor="top-k-select">Retrieved Chunks (top_k)</label>
                <select
                  id="top-k-select"
                  value={topK}
                  onChange={(e) => onTopKChange(Number(e.target.value))}
                  disabled={busy}
                >
                  {[1, 2, 3, 4, 5, 8, 10].map((k) => (
                    <option key={k} value={k}>
                      {k} chunks
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <label className="checkbox-row" htmlFor="include-gradcam-checkbox">
              <input
                id="include-gradcam-checkbox"
                type="checkbox"
                checked={includeGradcam}
                onChange={(e) => onIncludeGradcamChange(e.target.checked)}
                disabled={busy}
              />
              <span>Include Grad-CAM attribution heatmap in integrated analysis</span>
            </label>

            <div className="action-bar">
              <button
                type="button"
                className="btn btn-primary"
                onClick={onRunAnalyze}
                disabled={!selectedFile || Boolean(fileError) || busy}
              >
                {loadingState.mode === "analyze" ? "Running Full Analysis..." : "Run Integrated Analysis"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={onRunPredict}
                disabled={!selectedFile || Boolean(fileError) || busy}
              >
                {loadingState.mode === "predict" ? "Predicting..." : "Predict Only"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={onRunExplain}
                disabled={!selectedFile || Boolean(fileError) || busy}
              >
                {loadingState.mode === "explain" ? "Generating Grad-CAM..." : "Grad-CAM Only"}
              </button>
            </div>

            {loadingState.active && (
              <div className="callout callout-info" role="status" aria-live="polite">
                <strong>Processing ({loadingState.mode})...</strong> Running inference on local DenseNet121 /
                FastEmbed / Ollama.
              </div>
            )}

            {backendOffline && (
              <p className="muted-text">
                Note: The backend currently appears offline. Client-side validation remains active; start FastAPI on{" "}
                <code>127.0.0.1:8000</code> to submit requests.
              </p>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
