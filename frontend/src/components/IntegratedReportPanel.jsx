import React, { useRef, useState } from "react";
import { renderTextWithCitations } from "./CitationText";

export default function IntegratedReportPanel({ report, previewUrl, onNavigateUpload }) {
  const [activeSourceId, setActiveSourceId] = useState(null);
  const [copied, setCopied] = useState(false);
  const [overlayOpacity, setOverlayOpacity] = useState(80);
  const [collapsed, setCollapsed] = useState({});
  const sourceRefs = useRef({});

  if (!report) {
    return (
      <section aria-labelledby="report-heading" className="panel-stack">
        <div className="card empty-state">
          <h2 id="report-heading">Integrated MedAgent Report</h2>
          <p className="muted-text">
            Run <strong>Run Integrated Analysis</strong> on an uploaded chest X-ray to populate this structured
            report separating classifier probabilities, Grad-CAM attribution, retrieved passages, cited LLM text, and
            prototype limitations.
          </p>
          <button type="button" className="btn btn-primary" onClick={onNavigateUpload}>
            Go to Upload &amp; Run Integrated Analysis
          </button>
        </div>
      </section>
    );
  }

  const {
    input,
    generated_at: generatedAt,
    model_predictions: preds,
    explainability,
    retrieved_evidence: evidence = [],
    generated_answer: gen,
    warnings = [],
    limitations = [],
    metadata,
  } = report;

  const toggleSection = (key) => {
    setCollapsed((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleSelectCitation = (sid) => {
    setActiveSourceId((prev) => (prev === sid ? null : sid));
    setCollapsed((prev) => ({ ...prev, sources: false }));
    const el = sourceRefs.current[sid];
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  const handleCopyJson = async () => {
    if (navigator?.clipboard?.writeText) {
      await navigator.clipboard.writeText(JSON.stringify(report, null, 2));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `medagent_report_${(input?.image_filename || "case").replace(/[^A-Za-z0-9._-]/g, "_")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section aria-labelledby="report-heading" className="panel-stack">
      <div className="card">
        <div className="section-head">
          <div>
            <p className="eyebrow">Strict Separation of Model, Visual Attribution, Evidence &amp; LLM Text</p>
            <h2 id="report-heading">Integrated Research Analysis Report</h2>
            <p className="muted-text">
              File: <strong>{input?.image_filename}</strong> · Retrieval Query:{" "}
              <code>{input?.retrieval_query}</code> · Timestamp: {generatedAt}
            </p>
          </div>
          <div className="button-row">
            <button type="button" className="btn btn-secondary" onClick={handleCopyJson}>
              {copied ? "Copied JSON" : "Copy JSON"}
            </button>
            <button type="button" className="btn btn-primary" onClick={handleDownloadJson}>
              Export Report JSON
            </button>
          </div>
        </div>

        {warnings.length > 0 && (
          <div className="callout callout-warning" role="status">
            <strong>Pipeline Warnings ({warnings.length}):</strong>
            <ul className="plain-list">
              {warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <div className="grid-two">
        {/* 1. Vision Classifier Output */}
        <article className="card">
          <div className="section-head">
            <h3>1. Vision Classifier Output (Uncalibrated Probabilities)</h3>
            <button
              type="button"
              className="btn btn-small btn-secondary"
              onClick={() => toggleSection("vision")}
            >
              {collapsed.vision ? "Expand" : "Collapse"}
            </button>
          </div>
          {!collapsed.vision && (
            <>
              <p className="muted-text">
                Top label score: <strong>{preds?.top_class}</strong> ({(preds?.top_probability * 100).toFixed(2)}%)
                <br />
                Above validation F1 threshold:{" "}
                <strong>
                  {preds?.positive_labels?.length ? preds.positive_labels.join(", ") : "None above threshold"}
                </strong>
              </p>
              <ul className="compact-score-list">
                {(preds?.predictions || []).slice(0, 6).map((item) => (
                  <li key={item.disease} className="compact-score-row">
                    <span>{item.disease}</span>
                    <span className="mono">
                      Raw {(item.probability * 100).toFixed(1)}% (thr {(item.threshold * 100).toFixed(1)}%)
                      {item.predicted_positive ? " *" : ""}
                      {typeof item.calibrated_probability === "number"
                        ? ` · Cal ${(item.calibrated_probability * 100).toFixed(1)}% (${
                            item.calibrated_positive ? "Cal+" : "Cal-"
                          })`
                        : ""}
                    </span>
                  </li>
                ))}
              </ul>
              <p className="muted-text">
                Showing top 6 of {preds?.predictions?.length || 15} classes (* indicates above raw validation threshold;
                Cal shows validation-fitted Platt scaling separately when loaded).
              </p>
            </>
          )}
        </article>

        {/* 2. Grad-CAM Attribution */}
        <article className="card">
          <div className="section-head">
            <h3>2. Grad-CAM Feature Attribution</h3>
            <button
              type="button"
              className="btn btn-small btn-secondary"
              onClick={() => toggleSection("gradcam")}
            >
              {collapsed.gradcam ? "Expand" : "Collapse"}
            </button>
          </div>
          {!collapsed.gradcam &&
            (explainability ? (
              <>
                <p className="muted-text">
                  Target class: <strong>{explainability.target_class}</strong> · Layer:{" "}
                  <code>{explainability.target_layer}</code> · Hooks cleaned:{" "}
                  <strong>{String(explainability.hooks_cleaned)}</strong>
                </p>
                {previewUrl && explainability.overlay_base64 && (
                  <div className="inline-controls" style={{ marginBottom: "0.4rem" }}>
                    <label htmlFor="report-overlay-slider" className="muted-text">
                      Overlay Opacity ({overlayOpacity}%)
                    </label>
                    <input
                      id="report-overlay-slider"
                      type="range"
                      min="0"
                      max="100"
                      step="5"
                      value={overlayOpacity}
                      onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                    />
                  </div>
                )}
                <div className="report-media-pair">
                  {previewUrl && (
                    <img
                      src={previewUrl}
                      alt={`Uploaded radiograph ${input?.image_filename}`}
                      className="report-thumb"
                    />
                  )}
                  {explainability.overlay_base64 && (
                    <img
                      src={`data:image/png;base64,${explainability.overlay_base64}`}
                      alt={`Grad-CAM heatmap overlay for ${explainability.target_class}`}
                      className="report-thumb"
                      style={{ opacity: previewUrl ? overlayOpacity / 100 : 1 }}
                    />
                  )}
                </div>
                <p className="muted-text">{explainability.attribution_note}</p>
              </>
            ) : (
              <p className="muted-text">Grad-CAM generation was skipped for this run (`include_gradcam=false`).</p>
            ))}
        </article>
      </div>

      {/* 3. Grounded LLM Synthesis */}
      <article className="card">
        <div className="section-head">
          <h3>3. Grounded Language Model Synthesis (Click [S#] to Highlight Evidence)</h3>
          <div className="badge-row">
            <span className={`status-badge ${gen?.status === "ok" ? "badge-ok" : "badge-warn"}`}>
              Status: {gen?.status}
            </span>
            <span className="status-badge badge-neutral">
              Valid IDs: {gen?.citation_validation?.valid_ids?.join(", ") || "None"}
            </span>
          </div>
        </div>
        <div className="answer-prose">
          {renderTextWithCitations(gen?.answer, activeSourceId, handleSelectCitation)}
        </div>
        {gen?.guardrails_triggered?.length > 0 && (
          <p className="muted-text">Guardrails triggered: {gen.guardrails_triggered.join(", ")}</p>
        )}
      </article>

      {/* 4. Retrieved Evidence Sources */}
      <article className="card">
        <div className="section-head">
          <h3>4. Retrieved Knowledge Base Sources ({evidence.length})</h3>
          {activeSourceId && (
            <button type="button" className="btn btn-small btn-secondary" onClick={() => setActiveSourceId(null)}>
              Clear Highlight ([{activeSourceId}])
            </button>
          )}
        </div>
        {evidence.length === 0 ? (
          <div className="callout callout-info" role="status">
            No relevant passages were retrieved from the starter index.
          </div>
        ) : (
          <div className="passages-grid">
            {evidence.map((item) => {
              const sid = `S${item.rank}`;
              return (
                <div
                  key={`${item.rank}-${item.chunk_id}`}
                  ref={(el) => {
                    sourceRefs.current[sid] = el;
                  }}
                  className={`passage-card interactive-passage ${activeSourceId === sid ? "highlighted" : ""}`}
                  onClick={() => setActiveSourceId(sid)}
                >
                  <header className="passage-header">
                    <span className="source-id-pill">[{sid}]</span>
                    <strong className="source-name">{item.source_name}</strong>
                    <span className="mono muted-text">sim {Number(item.similarity).toFixed(3)}</span>
                  </header>
                  <p className="passage-text">{item.text}</p>
                  {item.source_url && (
                    <footer className="passage-footer">
                      <a href={item.source_url} target="_blank" rel="noreferrer noopener">
                        {item.source_url}
                      </a>
                    </footer>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </article>

      {/* 5. Mandatory Limitations & Provenance */}
      <article className="card callout-warning-card">
        <h3>5. Mandatory Limitations &amp; System Provenance</h3>
        <ul className="limitations-list">
          {limitations.map((lim, idx) => (
            <li key={idx}>{lim}</li>
          ))}
        </ul>
        <p className="muted-text">
          Checkpoint: <code>{metadata?.model?.checkpoint}</code> (Epoch {metadata?.model?.checkpoint_epoch}) · KB:{" "}
          {metadata?.knowledge_base?.number_of_chunks} chunks from{" "}
          {(metadata?.knowledge_base?.documents || []).join(", ")}
        </p>
      </article>
    </section>
  );
}
