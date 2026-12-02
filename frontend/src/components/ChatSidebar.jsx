import React from "react";

export default function ChatSidebar({
  sessions,
  activeSessionId,
  onSelectSession,
  onNewChat,
  health,
  modelInfo,
  backendOffline,
  checkingHealth,
  onRefreshStatus,
  onOpenScopeModal,
  showGuardrailTools,
  onToggleGuardrailTools,
  sidebarOpen,
  onToggleSidebar,
}) {
  const numClasses = modelInfo?.model?.num_classes || 15;
  const numChunks = modelInfo?.knowledge_base?.number_of_chunks || 11;

  return (
    <aside
      className={`chat-sidebar ${sidebarOpen ? "open" : "collapsed"}`}
      aria-label="Conversation history and runtime status"
    >
      <div className="sidebar-top">
        <div className="sidebar-brand">
          <div>
            <div className="brand-row">
              <span className="brand-dot" aria-hidden="true" />
              <h1 className="brand-title">MedAgent</h1>
            </div>
            <p className="brand-subtitle">Radiology Screening · Cited RAG</p>
          </div>
          <button
            type="button"
            className="btn btn-small btn-secondary mobile-only"
            onClick={onToggleSidebar}
            aria-label="Close sidebar"
          >
            ✕
          </button>
        </div>

        <button type="button" className="btn btn-primary sidebar-new-btn" onClick={onNewChat}>
          + New Case Chat
        </button>
      </div>

      <div className="sidebar-section sidebar-history">
        <div className="sidebar-label">Recent Case Threads ({sessions.length})</div>
        <div className="history-list" role="list">
          {sessions.map((sess) => {
            const isActive = sess.id === activeSessionId;
            return (
              <button
                key={sess.id}
                type="button"
                role="listitem"
                className={`history-item ${isActive ? "active" : ""}`}
                onClick={() => onSelectSession(sess.id)}
                aria-current={isActive ? "true" : undefined}
              >
                <span className="history-title">{sess.title}</span>
                <span className="history-meta">
                  {sess.messages.length === 0
                    ? "Empty thread"
                    : `${Math.ceil(sess.messages.length / 2)} turn${sess.messages.length > 2 ? "s" : ""}`}
                  {sess.lastFilename ? ` · ${sess.lastFilename}` : ""}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="sidebar-section sidebar-status">
        <div className="sidebar-label-row">
          <span className="sidebar-label">Live System Status</span>
          <button
            type="button"
            className="btn btn-small btn-secondary"
            onClick={onRefreshStatus}
            disabled={checkingHealth}
          >
            {checkingHealth ? "..." : "Refresh"}
          </button>
        </div>

        <div className="sidebar-badges" aria-live="polite">
          <span
            className={`status-badge ${
              backendOffline ? "badge-error" : health?.status === "ok" ? "badge-ok" : "badge-neutral"
            }`}
          >
            API: {backendOffline ? "Offline" : health?.status === "ok" ? "Ready" : "Checking"}
          </span>
          <span className={`status-badge ${health?.model_loaded ? "badge-ok" : "badge-neutral"}`}>
            Model: {health?.model_loaded ? `Loaded (${numClasses})` : "Unavailable"}
          </span>
          <span className={`status-badge ${health?.retriever_loaded ? "badge-ok" : "badge-neutral"}`}>
            Index: {health?.retriever_loaded ? `${numChunks} chunks` : "Unavailable"}
          </span>
          <span
            className={`status-badge ${
              health?.ollama?.reachable ? "badge-ok" : health ? "badge-warn" : "badge-neutral"
            }`}
          >
            Ollama: {health?.ollama?.reachable ? "Online" : health ? "Offline (Fallback)" : "Unknown"}
          </span>
        </div>
      </div>

      <div className="sidebar-section sidebar-tools">
        <div className="sidebar-label">Workspace Tools</div>
        <button type="button" className="btn btn-secondary sidebar-tool-btn" onClick={onOpenScopeModal}>
          Pipeline &amp; 15-Label Scope
        </button>
        <button
          type="button"
          className={`btn btn-secondary sidebar-tool-btn ${showGuardrailTools ? "active-tool" : ""}`}
          onClick={onToggleGuardrailTools}
          aria-expanded={showGuardrailTools}
        >
          {showGuardrailTools ? "Hide Guardrail Simulator" : "Upload Guardrail Simulator"}
        </button>
      </div>

      <div className="sidebar-footer">
        <strong>Not a Diagnosis</strong>
        <p className="muted-text">
          DenseNet121 + Grad-CAM/++ + 2 starter MedlinePlus docs. Research prototype only.
        </p>
      </div>
    </aside>
  );
}
