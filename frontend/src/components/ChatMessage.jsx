import React, { useRef, useState } from "react";
import { renderTextWithCitations } from "./CitationText";
import PredictionsPanel from "./PredictionsPanel";
import GradCamPanel from "./GradCamPanel";

function formatClockTime(isoString) {
  if (!isoString) return "";
  try {
    return new Date(isoString).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

export default function ChatMessage({
  message,
  diseaseClasses,
  loading,
  onExplainTurn,
  onFollowUpPrompt,
  onQuickAttachDemo,
}) {
  const [sectionFilter, setSectionFilter] = useState("all");
  const [activeSourceId, setActiveSourceId] = useState(null);
  const [copiedJson, setCopiedJson] = useState(false);
  const [inspectImageOpen, setInspectImageOpen] = useState(false);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [invertGray, setInvertGray] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pickerClass, setPickerClass] = useState("");
  const sourceRefs = useRef({});

  if (message.role === "user") {
    const imgFilter = `brightness(${brightness}%) contrast(${contrast}%) invert(${invertGray ? 100 : 0}%)`;
    return (
      <article className="chat-turn chat-turn-user" aria-label="User message">
        <div className="turn-avatar user-avatar" aria-hidden="true">
          You
        </div>
        <div className="turn-body">
          <div className="turn-meta">
            <strong>You</strong>
            {message.modeLabel && <span className="mini-pill">{message.modeLabel}</span>}
            {message.timestamp && <span className="muted-text">{formatClockTime(message.timestamp)}</span>}
          </div>

          <div className="user-bubble">
            <p className="turn-text">{message.text}</p>
            {message.imageFilename && (
              <div className="user-attachment-card">
                <div className="user-attachment-header">
                  {message.imagePreviewUrl && (
                    <img
                      src={message.imagePreviewUrl}
                      alt={`Attached radiograph: ${message.imageFilename}`}
                      className="user-thumb"
                    />
                  )}
                  <div className="user-attachment-info">
                    <strong>{message.imageFilename}</strong>
                    <span className="muted-text">
                      {message.imageMeta || "Radiograph attached"}
                    </span>
                  </div>
                  {message.imagePreviewUrl && (
                    <button
                      type="button"
                      className="btn btn-small btn-secondary"
                      onClick={() => setInspectImageOpen((v) => !v)}
                    >
                      {inspectImageOpen ? "Hide Viewer" : "Inspect Windowing"}
                    </button>
                  )}
                </div>

                {inspectImageOpen && message.imagePreviewUrl && (
                  <div className="inline-xray-inspector">
                    <div className="preview-media interactive-viewport">
                      <img
                        src={message.imagePreviewUrl}
                        alt={`Windowed preview: ${message.imageFilename}`}
                        className="xray-preview-img"
                        style={{ transform: `scale(${zoom})`, filter: imgFilter }}
                      />
                    </div>
                    <div className="viewport-toolbar">
                      <label>
                        Zoom ({zoom.toFixed(1)}×)
                        <input
                          type="range"
                          min="1"
                          max="2.5"
                          step="0.1"
                          value={zoom}
                          onChange={(e) => setZoom(Number(e.target.value))}
                        />
                      </label>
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
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </article>
    );
  }

  // Assistant Turn
  if (message.pending) {
    return (
      <article className="chat-turn chat-turn-assistant" aria-label="MedAgent assistant working">
        <div className="turn-avatar assistant-avatar" aria-hidden="true">
          MA
        </div>
        <div className="turn-body">
          <div className="turn-meta">
            <strong>MedAgent Assistant</strong>
            <span className="status-badge badge-neutral">Running Pipeline</span>
          </div>
          <div className="assistant-loading-card" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            <span>{message.pendingText || "Analyzing inputs cleanly across model, Grad-CAM, and RAG index..."}</span>
          </div>
        </div>
      </article>
    );
  }

  if (message.error) {
    return (
      <article className="chat-turn chat-turn-assistant" aria-label="MedAgent error message">
        <div className="turn-avatar assistant-avatar" aria-hidden="true">
          MA
        </div>
        <div className="turn-body">
          <div className="turn-meta">
            <strong>MedAgent Assistant</strong>
            <span className="status-badge badge-error">Request Error</span>
          </div>
          <div className="callout callout-error" role="alert">
            <strong>Request Error:</strong> {message.error}
          </div>
        </div>
      </article>
    );
  }

  const {
    predictionData,
    explainData,
    askResult,
    retrieveResult,
    report,
    warnings = [],
    limitations = [],
    explainMethod = "gradcam",
  } = message;

  const passages = askResult?.sources
    ? Object.entries(askResult.sources).map(([sid, meta]) => ({ sid, ...meta }))
    : retrieveResult?.results?.map((item) => ({ sid: `S${item.rank}`, ...item })) || [];

  const citationCheck = askResult?.citation_check;
  const guardrails = askResult?.guardrails_triggered || [];
  const hasAnswer = Boolean(askResult || retrieveResult);
  const hasPreds = Boolean(predictionData);
  const hasExplain = Boolean(explainData);
  const hasSources = hasAnswer || passages.length > 0;
  const detailTabCount = [hasAnswer, hasPreds, hasExplain, hasSources].filter(Boolean).length;

  const handleSelectCitation = (sid) => {
    setActiveSourceId((prev) => (prev === sid ? null : sid));
    if (sectionFilter !== "all" && sectionFilter !== "sources") {
      setSectionFilter("all");
    }
    const el = sourceRefs.current[sid];
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  const handleCopyJson = async () => {
    const payload = report || askResult || predictionData || explainData || retrieveResult;
    if (payload && navigator?.clipboard?.writeText) {
      await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
      setCopiedJson(true);
      setTimeout(() => setCopiedJson(false), 2000);
    }
  };

  const handleDownloadJson = () => {
    const payload = report || askResult || predictionData || explainData || retrieveResult;
    if (!payload) return;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const fname = (report?.input?.image_filename || message.imageFilename || "medagent_turn").replace(
      /[^A-Za-z0-9._-]/g,
      "_",
    );
    a.download = `medagent_${fname}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <article className="chat-turn chat-turn-assistant" aria-label="MedAgent assistant response">
      <div className="turn-avatar assistant-avatar" aria-hidden="true">
        MA
      </div>
      <div className="turn-body">
        <div className="turn-meta">
          <strong>MedAgent Assistant</strong>
          <span className="status-badge badge-warn">Research Only · Not a Diagnosis</span>
          {message.timestamp && <span className="muted-text">{formatClockTime(message.timestamp)}</span>}
          {(report || askResult || predictionData || explainData) && (
            <div className="turn-export-actions">
              <button type="button" className="btn btn-small btn-secondary" onClick={handleCopyJson}>
                {copiedJson ? "Copied JSON" : "Copy JSON"}
              </button>
              <button type="button" className="btn btn-small btn-secondary" onClick={handleDownloadJson}>
                Export JSON
              </button>
            </div>
          )}
        </div>

        {warnings.length > 0 && (
          <div className="callout callout-warning" role="status">
            <strong>Pipeline Notices ({warnings.length}):</strong>
            <ul className="plain-list">
              {warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Section switcher tabs inside multi-part assistant turn */}
        {detailTabCount > 1 && (
          <div className="turn-section-tabs" role="tablist" aria-label="Assistant response sections">
            <button
              type="button"
              role="tab"
              aria-selected={sectionFilter === "all"}
              className={`mini-chip ${sectionFilter === "all" ? "active" : ""}`}
              onClick={() => setSectionFilter("all")}
            >
              All Details
            </button>
            {hasAnswer && (
              <button
                type="button"
                role="tab"
                aria-selected={sectionFilter === "answer"}
                className={`mini-chip ${sectionFilter === "answer" ? "active" : ""}`}
                onClick={() => setSectionFilter("answer")}
              >
                Answer &amp; Citations
              </button>
            )}
            {hasPreds && (
              <button
                type="button"
                role="tab"
                aria-selected={sectionFilter === "predictions"}
                className={`mini-chip ${sectionFilter === "predictions" ? "active" : ""}`}
                onClick={() => setSectionFilter("predictions")}
              >
                15-Class Scores
              </button>
            )}
            {hasExplain && (
              <button
                type="button"
                role="tab"
                aria-selected={sectionFilter === "gradcam"}
                className={`mini-chip ${sectionFilter === "gradcam" ? "active" : ""}`}
                onClick={() => setSectionFilter("gradcam")}
              >
                {explainData.method || "Grad-CAM"} Map
              </button>
            )}
            {hasSources && (
              <button
                type="button"
                role="tab"
                aria-selected={sectionFilter === "sources"}
                className={`mini-chip ${sectionFilter === "sources" ? "active" : ""}`}
                onClick={() => setSectionFilter("sources")}
              >
                Sources ({passages.length})
              </button>
            )}
          </div>
        )}

        <div className="assistant-sections">
          {/* 1. Grounded Synthesis / Knowledge Response */}
          {hasAnswer && (sectionFilter === "all" || sectionFilter === "answer") && (
            <section className="card assistant-answer-card" aria-label="Grounded language model synthesis">
              {askResult && (
                <>
                  <div className="answer-badges">
                    <span
                      className={`status-badge ${
                        askResult.status === "ok"
                          ? "badge-ok"
                          : askResult.status === "llm_offline"
                            ? "badge-warn"
                            : "badge-neutral"
                      }`}
                    >
                      Status: {askResult.status}
                    </span>
                    {askResult.model && <span className="status-badge badge-neutral">Model: {askResult.model}</span>}
                    {citationCheck && (
                      <span
                        className={`status-badge ${
                          citationCheck.all_identifiers_valid ? "badge-ok" : "badge-warn"
                        }`}
                      >
                        {citationCheck.all_identifiers_valid
                          ? `Citations Verified (${citationCheck.valid_ids?.join(", ") || "none"})`
                          : `Invalid IDs Flagged (${citationCheck.invalid_ids?.join(", ")})`}
                      </span>
                    )}
                    {guardrails.length > 0 && (
                      <span className="status-badge badge-neutral">Guardrails: {guardrails.join(", ")}</span>
                    )}
                  </div>

                  {askResult.status === "llm_offline" && (
                    <div className="callout callout-warning" role="status">
                      Ollama local generation is unavailable or timed out — showing retrieved medical passages below.
                    </div>
                  )}

                  {activeSourceId && (
                    <div className="inline-controls" style={{ marginBottom: "0.55rem" }}>
                      <button
                        type="button"
                        className="btn btn-small btn-secondary"
                        onClick={() => setActiveSourceId(null)}
                      >
                        Clear Highlight ([{activeSourceId}])
                      </button>
                    </div>
                  )}

                  <div className="answer-prose">
                    {renderTextWithCitations(askResult.answer, activeSourceId, handleSelectCitation)}
                  </div>
                </>
              )}

              {!askResult && retrieveResult && (
                <div className="answer-prose muted-text">
                  Retrieval-only query returned <strong>{passages.length}</strong> ranked passage(s) from the
                  NLM MedlinePlus Health Topics index for <code>{retrieveResult.query}</code>.
                </div>
              )}
            </section>
          )}

          {/* 2. Vision Classifier Screening Scores */}
          {hasPreds && (sectionFilter === "all" || sectionFilter === "predictions") && (
            <div className="chat-embedded-panel">
              <PredictionsPanel
                predictionData={predictionData}
                onInspectGradCam={(cls) => onExplainTurn(message.id, cls, explainMethod)}
                onAskClass={(cls) =>
                  onFollowUpPrompt(`What is ${cls.toLowerCase().replaceAll("_", " ")} and what can cause it?`)
                }
                onNavigateUpload={onQuickAttachDemo}
                loadingGradCam={loading}
              />
            </div>
          )}

          {/* 3. Visual Attribution Map (Grad-CAM / Grad-CAM++) */}
          {hasExplain && (sectionFilter === "all" || sectionFilter === "gradcam") && (
            <div className="chat-embedded-panel">
              <GradCamPanel
                previewUrl={message.imagePreviewUrl}
                explainData={explainData}
                predictionData={predictionData}
                diseaseClasses={diseaseClasses}
                selectedClass={pickerClass || explainData.target_class}
                onSelectClass={(cls) => setPickerClass(cls)}
                explainMethod={explainMethod}
                onExplainMethodChange={() => {}}
                onRunExplain={(cls, meth) =>
                  onExplainTurn(message.id, cls || pickerClass || explainData.target_class, meth || explainMethod)
                }
                loadingGradCam={loading}
                hasFile={Boolean(message.sourceFile)}
                onNavigateUpload={onQuickAttachDemo}
              />
            </div>
          )}

          {/* 4. Retrieved Medical Source Passages */}
          {hasSources && (sectionFilter === "all" || sectionFilter === "sources") && (
            <section className="card sources-card" aria-label="Retrieved medical knowledge sources">
              <div className="section-head">
                <div>
                  <h3>Retrieved Medical Sources ({passages.length})</h3>
                  <p className="muted-text">
                    Untrusted NLM MedlinePlus &amp; educational excerpts ranked by FastEmbed cosine similarity (strictly
                    separated from vision scores and LLM text).
                  </p>
                </div>
                {activeSourceId && (
                  <button
                    type="button"
                    className="btn btn-small btn-secondary"
                    onClick={() => setActiveSourceId(null)}
                  >
                    Clear Highlight ([{activeSourceId}])
                  </button>
                )}
              </div>

              {passages.length === 0 ? (
                <div className="callout callout-warning" role="status">
                  Retrieval returned zero matching passages from the knowledge index.
                </div>
              ) : (
                <div className="passage-list">
                  {passages.map((p) => {
                    const isHighlighted = activeSourceId === p.sid;
                    return (
                      <article
                        key={p.sid}
                        ref={(el) => {
                          if (el) sourceRefs.current[p.sid] = el;
                        }}
                        className={`passage-card ${isHighlighted ? "highlighted-passage" : ""}`}
                      >
                        <div className="passage-head">
                          <div>
                            <span className="citation-chip">[{p.sid}]</span> <strong>{p.source_name}</strong>
                          </div>
                          <span className="mono muted-text">
                            sim {(p.similarity || 0).toFixed(3)} · chunk {p.chunk_index}
                          </span>
                        </div>
                        <p className="passage-text">{p.text}</p>
                        {p.source_url && (
                          <a
                            href={p.source_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="source-link"
                          >
                            {p.source_url}
                          </a>
                        )}
                      </article>
                    );
                  })}
                </div>
              )}
            </section>
          )}
        </div>

        {/* Limitations & quick interactive follow-up suggestions */}
        <div className="turn-footer-actions">
          <div className="chip-actions" aria-label="Suggested follow-up prompts">
            {hasPreds && message.sourceFile && (
              <button
                type="button"
                className="mini-chip"
                disabled={loading}
                onClick={() =>
                  onExplainTurn(
                    message.id,
                    explainData?.target_class || predictionData?.top_class || "",
                    explainMethod === "gradcam++" ? "gradcam" : "gradcam++",
                  )
                }
              >
                Switch to {explainMethod === "gradcam++" ? "Grad-CAM" : "Grad-CAM++"}
              </button>
            )}
            {hasPreds && predictionData?.top_class && (
              <button
                type="button"
                className="mini-chip"
                disabled={loading}
                onClick={() =>
                  onFollowUpPrompt(
                    `What is ${predictionData.top_class.toLowerCase().replaceAll("_", " ")} and what evidence exists in the starter knowledge base?`,
                  )
                }
              >
                Ask KB about {predictionData.top_class}
              </button>
            )}
            <button
              type="button"
              className="mini-chip"
              disabled={loading}
              onClick={() => onFollowUpPrompt("What is pleural effusion and how is it evaluated?")}
            >
              Ask: Pleural Effusion
            </button>
            <button
              type="button"
              className="mini-chip"
              disabled={loading}
              onClick={() => onFollowUpPrompt("What is the recommended dosage of metformin for diabetes?")}
            >
              Test OOS Safety Guardrail
            </button>
          </div>

          {limitations.length > 0 && (
            <details className="limitations-details">
              <summary className="muted-text">
                Prototype Limitations &amp; Calibration Disclosures ({limitations.length})
              </summary>
              <ul className="plain-list muted-text">
                {limitations.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      </div>
    </article>
  );
}
