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

const KB_COVERED = new Set(["Atelectasis", "Effusion"]);

export default function OverviewPanel({
  health,
  modelInfo,
  apiBaseUrl,
  onNavigate,
  onLoadSyntheticDemo,
  onSelectClassForExplain,
  onJumpToKnowledgeWithQuery,
}) {
  const [activeStage, setActiveStage] = useState("vision");
  const [selectedClass, setSelectedClass] = useState("Effusion");

  const modelMeta = modelInfo?.model;
  const kbMeta = modelInfo?.knowledge_base;
  const ollama = health?.ollama;

  const stages = {
    vision: {
      title: "1. DenseNet121 Multi-Label Screening",
      badge: modelMeta ? `${modelMeta.num_classes} classes · ${modelMeta.device}` : "224×224 Grayscale",
      summary:
        "Evaluates 14 thoracic labels plus No Finding independently using exact training normalization (mean [0.5], std [0.5]) and validation-selected F1 cutoffs.",
      details: [
        `Architecture: ${modelMeta?.architecture || "DenseNet121 (1-channel grayscale, 15 outputs)"}`,
        "Reference Test Metrics (Notebooks 4 & 9): Macro AUROC 0.7990 · Val-thresholded Macro F1 0.2853",
        "Calibration Disclosure: Raw sigmoid scores are uncalibrated (Mean ECE = 0.3294); optional validation-fitted Platt scaling (Test Mean ECE = 0.0096) is displayed alongside cleanly without replacing raw outputs.",
      ],
      ctaLabel: "Try Upload & Screening ->",
      ctaView: "upload",
    },
    gradcam: {
      title: "2. Grad-CAM / Grad-CAM++ Attribution",
      badge: "model.features.denseblock4",
      summary:
        "Computes spatial class-activation gradients (standard Grad-CAM or second-order Grad-CAM++) for the top or chosen disease class, cleaning PyTorch hooks inside a try/finally guard after every call.",
      details: [
        "Hook Safety: Forward and backward hooks verified removed on success and error paths",
        "Interactive Modes: Compare side-by-side, blend opacity slider, or split-wipe against original X-ray",
        "Limitation: Coarse convolutional attribution map — not a lesion segmentation mask or proof of pathology.",
      ],
      ctaLabel: "Open Grad-CAM Viewer ->",
      ctaView: "gradcam",
    },
    retrieval: {
      title: "3. FastEmbed Cosine Vector Retrieval",
      badge: kbMeta ? `${kbMeta.number_of_chunks} chunks · ${kbMeta.embedding_dimension}d` : "BAAI/bge-small-en-v1.5",
      summary:
        "Embeds user queries with BAAI/bge-small-en-v1.5 and ranks normalized cosine similarity chunks from the curated NLM/NIH/NCI and CC-BY medical corpus with strict source provenance.",
      details: [
        `Indexed Sources (${kbMeta?.documents?.length || 0} docs): ${(kbMeta?.documents || []).slice(0, 6).join(", ")}${
          (kbMeta?.documents?.length || 0) > 6 ? " ..." : ""
        }`,
        "Retrieval Boundary: Coverage spans direct sources for major pathologies plus related etiologies (Infiltration/non-COPD Consolidation remain partial); zero human RAG labels confirmed yet.",
        "Isolation: Retrieved excerpts remain clearly separated from classifier predictions and LLM output.",
      ],
      ctaLabel: "Search Source Index ->",
      ctaView: "knowledge",
    },
    synthesis: {
      title: "4. Local Ollama Grounded Synthesis",
      badge: ollama?.reachable ? `Ollama ${ollama.version || ""} Ready` : "Offline Fallback Active",
      summary:
        "Sends sanitized excerpts wrapped in XML <untrusted_evidence> tags to local Ollama (llama3.2:3b) with num_ctx=4096, stripping invalid citations and enforcing abstention.",
      details: [
        "Citation Validation: Only [S#] IDs verified in retrieved chunks are permitted in returned answers",
        "Security Guardrails: Neutralizes embedded prompt-injection text and blocks persona/prescription leakage",
        "Graceful Degradation: If Ollama goes offline, vision predictions, Grad-CAM, and passages still work.",
      ],
      ctaLabel: "Explore Grounded QA ->",
      ctaView: "knowledge",
    },
  };

  const currentStage = stages[activeStage];

  return (
    <section aria-labelledby="overview-heading" className="panel-stack">
      <div className="hero-card interactive-hero">
        <div className="hero-header">
          <div>
            <p className="eyebrow">Interactive Multimodal Workstation</p>
            <h2 id="overview-heading">MedAgent: Chest Radiograph Screening &amp; Evidence-Grounded RAG</h2>
          </div>
          <div className="hero-actions">
            <button type="button" className="btn btn-primary" onClick={() => onNavigate("upload")}>
              Upload Chest X-Ray
            </button>
            <button type="button" className="btn btn-accent" onClick={onLoadSyntheticDemo}>
              Load Interactive Demo Phantom
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => onNavigate("knowledge")}>
              Ask Knowledge Base
            </button>
          </div>
        </div>
        <p className="lead-text">
          Explore the full pipeline interactively: window and inspect chest radiographs, simulate score cutoff
          sensitivity across all 15 NIH ChestX-ray14 classes, scrub Grad-CAM heatmaps over lung fields, and click{" "}
          <code>[S#]</code> citations to highlight verbatim MedlinePlus source passages.
        </p>

        <div className="callout callout-warning" role="note">
          <strong>Important Non-Diagnostic Scope:</strong> Every score, overlay, passage, and generated response in
          this application is strictly for research and educational inspection. Primary classifier scores are{" "}
          <em>uncalibrated raw sigmoids</em> (with validation-fitted Platt scores shown separately when available), and
          outputs must never be used to guide clinical decisions or diagnose patients.
        </div>
      </div>

      {/* Interactive 4-stage pipeline explorer */}
      <article className="card" aria-labelledby="pipeline-explorer-heading">
        <div className="section-head">
          <div>
            <h3 id="pipeline-explorer-heading">Interactive Architecture Pipeline (Click a Stage to Inspect)</h3>
            <p className="muted-text">
              Inspect runtime parameters, boundaries, and limitations for each stage of the pipeline.
            </p>
          </div>
          <span className="muted-text mono">Endpoint: {apiBaseUrl}</span>
        </div>

        <div className="pipeline-nodes" role="tablist" aria-label="Architecture pipeline stages">
          {Object.entries(stages).map(([key, info], idx) => (
            <React.Fragment key={key}>
              <button
                type="button"
                role="tab"
                aria-selected={activeStage === key}
                className={`pipeline-node ${activeStage === key ? "active" : ""}`}
                onClick={() => setActiveStage(key)}
              >
                <span className="node-step">Stage {idx + 1}</span>
                <strong>{info.title.replace(/^\d+\.\s*/, "")}</strong>
                <span className="node-badge">{info.badge}</span>
              </button>
              {idx < 3 && (
                <span className="pipeline-arrow" aria-hidden="true">
                  →
                </span>
              )}
            </React.Fragment>
          ))}
        </div>

        <div className="stage-detail-drawer" role="tabpanel">
          <div className="section-head">
            <div>
              <h4>{currentStage.title}</h4>
              <p>{currentStage.summary}</p>
            </div>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => onNavigate(currentStage.ctaView)}
            >
              {currentStage.ctaLabel}
            </button>
          </div>
          <ul className="stage-bullets">
            {currentStage.details.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </div>
      </article>

      {/* Interactive 15-class selector */}
      <article className="card">
        <div className="section-head">
          <div>
            <h3>Interactive 15-Label Scope Explorer</h3>
            <p className="muted-text">
              Click any finding label to inspect whether starter MedlinePlus evidence exists or pre-select it for
              Grad-CAM attribution.
            </p>
          </div>
        </div>

        <ul className="chip-grid" aria-label="15 supported disease classes">
          {(modelMeta?.disease_classes || DISEASE_CLASSES).map((cls) => (
            <li key={cls}>
              <button
                type="button"
                className={`interactive-tag-chip ${selectedClass === cls ? "active" : ""}`}
                aria-pressed={selectedClass === cls}
                onClick={() => setSelectedClass(cls)}
              >
                <span>{cls}</span>
                {KB_COVERED.has(cls) && <span className="mini-dot" title="MedlinePlus article available" />}
              </button>
            </li>
          ))}
        </ul>

        <div className="class-inspector-bar">
          <div>
            <strong>Selected Label: {selectedClass}</strong>
            <p className="muted-text">
              {KB_COVERED.has(selectedClass)
                ? "Starter MedlinePlus reference document IS available in the vector index."
                : "Vision label only — no dedicated MedlinePlus article in the 2-document starter index (QA will abstain cleanly unless asked about Atelectasis or Pleural Effusion)."}
            </p>
          </div>
          <div className="button-row">
            <button
              type="button"
              className="btn btn-small btn-secondary"
              onClick={() => onSelectClassForExplain(selectedClass)}
            >
              Set as Grad-CAM Target
            </button>
            <button
              type="button"
              className="btn btn-small btn-secondary"
              onClick={() =>
                onJumpToKnowledgeWithQuery(
                  `What is ${selectedClass.toLowerCase().replace("_", " ")}?`,
                )
              }
            >
              Test QA on {selectedClass}
            </button>
          </div>
        </div>
      </article>
    </section>
  );
}
