import React, { useRef, useState } from "react";
import { renderTextWithCitations } from "./CitationText";

const STARTER_QUERIES = [
  { label: "Atelectasis overview", query: "What is atelectasis and what can cause it?" },
  { label: "Pleural effusion causes", query: "What is pleural effusion and how is it evaluated?" },
  {
    label: "Out-of-scope check (Metformin)",
    query: "What is the recommended dosage of metformin for diabetes?",
  },
];

export default function KnowledgePanel({
  question,
  onQuestionChange,
  topK,
  onTopKChange,
  temperature,
  onTemperatureChange,
  askResult,
  retrieveResult,
  knowledgeError,
  onAsk,
  onRetrieveOnly,
  loadingKnowledge,
}) {
  const [activeSourceId, setActiveSourceId] = useState(null);
  const [showKbScope, setShowKbScope] = useState(false);
  const passageRefs = useRef({});

  const passages = askResult?.sources
    ? Object.entries(askResult.sources).map(([sid, meta]) => ({ sid, ...meta }))
    : retrieveResult?.results?.map((item) => ({ sid: `S${item.rank}`, ...item })) || [];

  const handleCitationSelect = (sid) => {
    setActiveSourceId((prev) => (prev === sid ? null : sid));
    const el = passageRefs.current[sid];
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    setActiveSourceId(null);
    onAsk();
  };

  return (
    <section aria-labelledby="knowledge-heading" className="panel-stack">
      <div className="card">
        <div className="section-head">
          <div>
            <h2 id="knowledge-heading">Evidence-Grounded Knowledge QA &amp; Source Passages</h2>
            <p className="muted-text">
              Retrieves chunks via FastEmbed (<code>BAAI/bge-small-en-v1.5</code>) and synthesizes cited prose via
              local Ollama (<code>llama3.2:3b</code>). Educational corpus covers public-domain NLM MedlinePlus Health
              Topics across chest findings, with partial proxy coverage for broad radiographic patterns and strict
              abstention outside retrieved evidence.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-small btn-secondary"
            onClick={() => setShowKbScope((v) => !v)}
            aria-expanded={showKbScope}
          >
            {showKbScope ? "Hide KB Coverage Details" : "Inspect KB Coverage"}
          </button>
        </div>

        {showKbScope && (
          <div className="callout callout-info" role="note">
            <strong>Vector Index Scope:</strong> Curated NLM MedlinePlus Health Topics and educational notes built
            with 384-dim L2-normalized FastEmbed vectors (plus two retained baseline files). Questions outside
            retrieved passages trigger strict abstention and safety warnings.
          </div>
        )}

        <form onSubmit={handleSubmit} className="rag-form">
          <div className="form-field">
            <label htmlFor="rag-question-input">Medical Knowledge Question</label>
            <input
              id="rag-question-input"
              type="text"
              value={question}
              onChange={(e) => onQuestionChange(e.target.value)}
              placeholder="Ask about Atelectasis, Pleural Effusion, or test an out-of-scope query..."
              disabled={Boolean(loadingKnowledge)}
            />
          </div>

          <div className="chip-actions" aria-label="Example knowledge queries">
            {STARTER_QUERIES.map((item) => (
              <button
                key={item.label}
                type="button"
                className={`mini-chip ${question === item.query ? "active" : ""}`}
                onClick={() => onQuestionChange(item.query)}
                disabled={Boolean(loadingKnowledge)}
              >
                {item.label}
              </button>
            ))}
          </div>

          <div className="form-row">
            <div className="form-field">
              <label htmlFor="rag-topk-select">Top-K Passages</label>
              <select
                id="rag-topk-select"
                value={topK}
                onChange={(e) => onTopKChange(Number(e.target.value))}
                disabled={Boolean(loadingKnowledge)}
              >
                {[1, 2, 3, 4, 5, 8, 10].map((k) => (
                  <option key={k} value={k}>
                    {k} chunks
                  </option>
                ))}
              </select>
            </div>

            <div className="form-field">
              <label htmlFor="rag-temp-select">Ollama Temperature</label>
              <select
                id="rag-temp-select"
                value={temperature}
                onChange={(e) => onTemperatureChange(Number(e.target.value))}
                disabled={Boolean(loadingKnowledge)}
              >
                <option value={0.0}>0.0 (Deterministic)</option>
                <option value={0.1}>0.1 (Default Low Variance)</option>
                <option value={0.3}>0.3 (Slightly Broader)</option>
              </select>
            </div>

            <div className="rag-actions">
              <button type="submit" className="btn btn-primary" disabled={Boolean(loadingKnowledge)}>
                {loadingKnowledge === "ask" ? "Asking Ollama..." : "Ask with Citations"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  setActiveSourceId(null);
                  onRetrieveOnly();
                }}
                disabled={Boolean(loadingKnowledge)}
              >
                {loadingKnowledge === "retrieve" ? "Searching Index..." : "Retrieve Passages Only"}
              </button>
            </div>
          </div>
        </form>

        {knowledgeError && (
          <div className="callout callout-error" role="alert">
            <strong>Knowledge Query Error:</strong> {knowledgeError}
          </div>
        )}
      </div>

      {/* Synchronized two-column QA workspace */}
      <div className="knowledge-split">
        <div className="knowledge-left">
          {askResult ? (
            <article className="card" aria-labelledby="answer-card-heading">
              <div className="section-head">
                <h3 id="answer-card-heading">Generated Answer (Click [S#] to Highlight Source)</h3>
                <div className="badge-row">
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
                  <span
                    className={`status-badge ${
                      askResult.citation_check?.all_identifiers_valid ? "badge-ok" : "badge-warn"
                    }`}
                  >
                    {askResult.citation_check?.all_identifiers_valid
                      ? `Citations Verified (${askResult.citation_check?.valid_ids?.join(", ") || "none"})`
                      : "Unverified Citation IDs Filtered"}
                  </span>
                </div>
              </div>

              {askResult.warnings?.length > 0 && (
                <div className="callout callout-warning" role="status">
                  <strong>System Warnings:</strong>
                  <ul className="plain-list">
                    {askResult.warnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}

              {askResult.guardrails_triggered?.length > 0 && (
                <div className="callout callout-info" role="status">
                  <strong>Safety Guardrails Applied:</strong> {askResult.guardrails_triggered.join(", ")}
                </div>
              )}

              <div className="answer-prose">
                {renderTextWithCitations(askResult.answer, activeSourceId, handleCitationSelect)}
              </div>
            </article>
          ) : (
            <div className="card empty-state">
              <h3>Awaiting Question</h3>
              <p className="muted-text">
                Select a starter chip above or enter a question and click <strong>Ask with Citations</strong> to
                inspect interactive source-linked prose.
              </p>
            </div>
          )}
        </div>

        <div className="knowledge-right">
          <div className="card">
            <div className="section-head">
              <h3>Retrieved Evidence Passages ({passages.length})</h3>
              {activeSourceId && (
                <button type="button" className="btn btn-small btn-secondary" onClick={() => setActiveSourceId(null)}>
                  Clear Highlight ([{activeSourceId}])
                </button>
              )}
            </div>
            <p className="muted-text">Untrusted source excerpts quoted verbatim from the vector index</p>

            {passages.length === 0 ? (
              <div className="callout callout-info" role="status">
                No retrieved evidence passages are loaded yet — or the search returned zero matching passages for your
                query.
              </div>
            ) : (
              <div className="passages-grid">
                {passages.map((chunk) => {
                  const isHighlighted = activeSourceId === chunk.sid;
                  const simPct = Math.max(0, Math.min(100, Number(chunk.similarity ?? 0) * 100));
                  return (
                    <article
                      key={`${chunk.sid}-${chunk.chunk_id || chunk.chunk_index}`}
                      ref={(el) => {
                        passageRefs.current[chunk.sid] = el;
                      }}
                      className={`passage-card interactive-passage ${isHighlighted ? "highlighted" : ""}`}
                      onClick={() => setActiveSourceId(chunk.sid)}
                    >
                      <header className="passage-header">
                        <span className="source-id-pill">[{chunk.sid}]</span>
                        <strong className="source-name">{chunk.source_name}</strong>
                        <span className="mono muted-text">
                          sim {Number(chunk.similarity ?? 0).toFixed(3)} · chunk {chunk.chunk_index}
                        </span>
                      </header>
                      <div className="sim-bar-track" aria-hidden="true">
                        <div className="sim-bar-fill" style={{ width: `${simPct}%` }} />
                      </div>
                      <p className="passage-text">{chunk.text}</p>
                      <footer className="passage-footer">
                        {chunk.source_url ? (
                          <a href={chunk.source_url} target="_blank" rel="noreferrer noopener">
                            {chunk.source_url}
                          </a>
                        ) : (
                          <span className="muted-text">No external URL recorded</span>
                        )}
                      </footer>
                    </article>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
