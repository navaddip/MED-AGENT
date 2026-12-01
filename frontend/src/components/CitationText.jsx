import React from "react";

/**
 * Split generated answer prose into plain text and interactive [S#] citation pills.
 */
export function renderTextWithCitations(text = "", activeSourceId = null, onSelectCitation = null) {
  if (!text) return null;
  const parts = String(text).split(/(\[S\d+\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(S\d+)\]$/);
    if (!match) {
      return <React.Fragment key={idx}>{part}</React.Fragment>;
    }
    const sid = match[1];
    const isActive = activeSourceId === sid;
    return (
      <button
        key={`${sid}-${idx}`}
        type="button"
        className={`inline-citation-pill ${isActive ? "active" : ""}`}
        onClick={() => onSelectCitation?.(sid)}
        title={`Highlight source passage [${sid}]`}
        aria-pressed={isActive}
      >
        [{sid}]
      </button>
    );
  });
}
