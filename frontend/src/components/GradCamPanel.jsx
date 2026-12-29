import React, { useState } from "react";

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

export default function GradCamPanel({
  previewUrl,
  explainData,
  predictionData,
  diseaseClasses,
  selectedClass,
  onSelectClass,
  explainMethod,
  onExplainMethodChange,
  onRunExplain,
  loadingGradCam,
  hasFile,
  onNavigateUpload,
}) {
  const [viewMode, setViewMode] = useState("side-by-side");
  const [blendOpacity, setBlendOpacity] = useState(75);
  const [splitPercent, setSplitPercent] = useState(50);
  const [zoom, setZoom] = useState(1);

  const classes = diseaseClasses?.length ? diseaseClasses : DISEASE_CLASSES;
  const quickClasses = predictionData?.predictions?.slice(0, 5) || [];

  if (!explainData) {
    return (
      <section aria-labelledby="gradcam-heading" className="panel-stack">
        <div className="card empty-state">
          <h2 id="gradcam-heading">Grad-CAM Attribution Viewer</h2>
          <p className="muted-text">
            {hasFile
              ? "No Grad-CAM overlay has been generated yet for the uploaded image. Choose a target class below or run Integrated Analysis."
              : "Upload a chest X-ray first, then generate a Grad-CAM overlay for any of the 15 classes."}
          </p>
          {hasFile ? (
            <div className="inline-controls" style={{ justifyContent: "center" }}>
              <select
                aria-label="Target disease class for Grad-CAM"
                value={selectedClass}
                onChange={(e) => onSelectClass(e.target.value)}
              >
                <option value="">Auto (Top Predicted Probability)</option>
                {classes.map((cls) => (
                  <option key={cls} value={cls}>
                    {cls}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onRunExplain(selectedClass)}
                disabled={loadingGradCam}
              >
                {loadingGradCam ? "Generating Overlay..." : "Generate Grad-CAM Overlay"}
              </button>
            </div>
          ) : (
            <button type="button" className="btn btn-primary" onClick={onNavigateUpload}>
              Upload an X-Ray
            </button>
          )}
        </div>
      </section>
    );
  }

  const overlaySrc = explainData.overlay_base64
    ? `data:image/png;base64,${explainData.overlay_base64}`
    : "";

  return (
    <section aria-labelledby="gradcam-heading" className="panel-stack">
      <div className="card">
        <div className="section-head">
          <div>
            <h2 id="gradcam-heading">
              {explainData.method || "Grad-CAM"} Feature Attribution ({explainData.target_class})
            </h2>
            <p className="muted-text">
              Target layer: <code>{explainData.target_layer}</code> · Class index #{explainData.class_index} · Raw
              uncalibrated score: <strong>{(explainData.probability * 100).toFixed(2)}%</strong> (val threshold{" "}
              {explainData.threshold.toFixed(4)})
            </p>
          </div>
          {hasFile && (
            <div className="inline-controls">
              <label htmlFor="gradcam-class-picker" className="sr-only">
                Select target class
              </label>
              <select
                id="gradcam-class-picker"
                value={selectedClass || explainData.target_class}
                onChange={(e) => onSelectClass(e.target.value)}
                disabled={loadingGradCam}
              >
                {classes.map((cls) => (
                  <option key={cls} value={cls}>
                    {cls}
                  </option>
                ))}
              </select>
              <div className="sort-toggle" role="group" aria-label="Explainability algorithm">
                <button
                  type="button"
                  className={`btn btn-small ${(explainMethod || "gradcam") === "gradcam" ? "btn-primary" : "btn-secondary"}`}
                  disabled={loadingGradCam}
                  onClick={() => {
                    onExplainMethodChange?.("gradcam");
                    onRunExplain(selectedClass || explainData.target_class, "gradcam");
                  }}
                >
                  Grad-CAM
                </button>
                <button
                  type="button"
                  className={`btn btn-small ${explainMethod === "gradcam++" ? "btn-primary" : "btn-secondary"}`}
                  disabled={loadingGradCam}
                  onClick={() => {
                    onExplainMethodChange?.("gradcam++");
                    onRunExplain(selectedClass || explainData.target_class, "gradcam++");
                  }}
                >
                  Grad-CAM++
                </button>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onRunExplain(selectedClass || explainData.target_class, explainMethod || "gradcam")}
                disabled={loadingGradCam}
              >
                {loadingGradCam ? "Updating..." : "Recompute Overlay"}
              </button>
            </div>
          )}
        </div>

        {/* One-click switching across top predicted classes */}
        {hasFile && quickClasses.length > 0 && (
          <div className="quick-class-strip" aria-label="Quick target class switchers">
            <span className="muted-text">Quick inspect top scores:</span>
            {quickClasses.map((item) => (
              <button
                key={item.disease}
                type="button"
                className={`mini-chip ${explainData.target_class === item.disease ? "active" : ""}`}
                disabled={loadingGradCam}
                onClick={() => {
                  onSelectClass(item.disease);
                  onRunExplain(item.disease);
                }}
              >
                {item.disease} ({(item.probability * 100).toFixed(1)}%)
              </button>
            ))}
          </div>
        )}

        {/* Interactive inspection mode controls */}
        <div className="viewer-mode-bar">
          <div className="sort-toggle" role="group" aria-label="Grad-CAM comparison mode">
            <button
              type="button"
              className={`btn btn-small ${viewMode === "side-by-side" ? "btn-primary" : "btn-secondary"}`}
              onClick={() => setViewMode("side-by-side")}
            >
              Side-by-Side
            </button>
            <button
              type="button"
              className={`btn btn-small ${viewMode === "blend" ? "btn-primary" : "btn-secondary"}`}
              onClick={() => setViewMode("blend")}
            >
              Overlay Blend Slider
            </button>
            <button
              type="button"
              className={`btn btn-small ${viewMode === "split" ? "btn-primary" : "btn-secondary"}`}
              onClick={() => setViewMode("split")}
            >
              Split Wipe Comparator
            </button>
          </div>

          <div className="inline-controls">
            <label htmlFor="gradcam-zoom-slider" className="muted-text">
              Zoom ({zoom.toFixed(1)}×)
            </label>
            <input
              id="gradcam-zoom-slider"
              type="range"
              min="1"
              max="2.5"
              step="0.1"
              value={zoom}
              onChange={(e) => setZoom(Number(e.target.value))}
            />
            {viewMode === "blend" && (
              <>
                <label htmlFor="gradcam-opacity-slider" className="muted-text">
                  Heatmap Opacity ({blendOpacity}%)
                </label>
                <input
                  id="gradcam-opacity-slider"
                  type="range"
                  min="0"
                  max="100"
                  step="5"
                  value={blendOpacity}
                  onChange={(e) => setBlendOpacity(Number(e.target.value))}
                />
              </>
            )}
            {viewMode === "split" && (
              <>
                <label htmlFor="gradcam-split-slider" className="muted-text">
                  Wipe Position ({splitPercent}%)
                </label>
                <input
                  id="gradcam-split-slider"
                  type="range"
                  min="0"
                  max="100"
                  step="1"
                  value={splitPercent}
                  onChange={(e) => setSplitPercent(Number(e.target.value))}
                />
              </>
            )}
          </div>
        </div>

        <div className="callout callout-info" role="note">
          <strong>Attribution Boundary:</strong>{" "}
          {explainData.attribution_note ||
            "Grad-CAM is a coarse gradient attribution map on model.features.denseblock4, not a lesion segmentation mask or proof of clinical localization."}
        </div>

        {viewMode === "side-by-side" && (
          <div className="gradcam-grid">
            <figure className="media-frame">
              <figcaption>Uploaded Radiograph Preview ({explainData.image_filename})</figcaption>
              {previewUrl ? (
                <div className="zoom-stage">
                  <img
                    src={previewUrl}
                    alt={`Original X-ray ${explainData.image_filename}`}
                    style={{ transform: `scale(${zoom})` }}
                  />
                </div>
              ) : (
                <div className="preview-placeholder">Original preview not retained after reload</div>
              )}
            </figure>

            <figure className="media-frame">
              <figcaption>
                {explainData.method} Overlay — {explainData.target_class}
              </figcaption>
              {overlaySrc ? (
                <div className="zoom-stage">
                  <img
                    src={overlaySrc}
                    alt={`Grad-CAM attribution overlay for ${explainData.target_class}`}
                    style={{ transform: `scale(${zoom})` }}
                  />
                </div>
              ) : (
                <div className="preview-placeholder">Overlay image unavailable</div>
              )}
            </figure>
          </div>
        )}

        {viewMode === "blend" && (
          <figure className="media-frame interactive-comparator">
            <figcaption>
              Interactive Blend View — Original Radiograph + {blendOpacity}% {explainData.target_class} Attribution
            </figcaption>
            <div className="stacked-canvas" style={{ transform: `scale(${zoom})` }}>
              {previewUrl && (
                <img
                  src={previewUrl}
                  alt={`Original X-ray ${explainData.image_filename}`}
                  className="layer-base"
                />
              )}
              {overlaySrc && (
                <img
                  src={overlaySrc}
                  alt={`Grad-CAM attribution overlay for ${explainData.target_class}`}
                  className={previewUrl ? "layer-overlay" : "layer-base"}
                  style={{ opacity: previewUrl ? blendOpacity / 100 : 1 }}
                />
              )}
            </div>
          </figure>
        )}

        {viewMode === "split" && (
          <figure className="media-frame interactive-comparator">
            <figcaption>
              Split Wipe Comparator — Left: Original X-Ray | Right: Grad-CAM Overlay ({splitPercent}%)
            </figcaption>
            <div className="stacked-canvas" style={{ transform: `scale(${zoom})` }}>
              {overlaySrc && (
                <img
                  src={overlaySrc}
                  alt={`Grad-CAM attribution overlay for ${explainData.target_class}`}
                  className="layer-base"
                />
              )}
              {previewUrl && (
                <img
                  src={previewUrl}
                  alt={`Original X-ray ${explainData.image_filename}`}
                  className="layer-overlay"
                  style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
                />
              )}
              <div className="split-divider-line" style={{ left: `${splitPercent}%` }} aria-hidden="true" />
            </div>
          </figure>
        )}

        <dl className="metric-pills">
          <div className="summary-pill">
            <dt>Heatmap Shape</dt>
            <dd>{explainData.heatmap_shape?.join("×") || "224×224"}</dd>
          </div>
          <div className="summary-pill">
            <dt>Heatmap Min / Mean / Max</dt>
            <dd className="mono">
              {Number(explainData.heatmap_stats?.min ?? 0).toFixed(3)} /{" "}
              {Number(explainData.heatmap_stats?.mean ?? 0).toFixed(3)} /{" "}
              {Number(explainData.heatmap_stats?.max ?? 0).toFixed(3)}
            </dd>
          </div>
          <div className="summary-pill">
            <dt>PyTorch Hook Cleanup</dt>
            <dd>{explainData.hooks_cleaned ? "Verified Cleaned (true)" : "Check Required (false)"}</dd>
          </div>
        </dl>
      </div>
    </section>
  );
}
