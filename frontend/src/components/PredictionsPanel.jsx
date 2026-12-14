import React, { useMemo, useState } from "react";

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

export default function PredictionsPanel({
  predictionData,
  onInspectGradCam,
  onAskClass,
  onNavigateUpload,
  loadingGradCam,
}) {
  const [sortBy, setSortBy] = useState("probability");
  const [filterMode, setFilterMode] = useState("all");
  const [searchTerm, setSearchTerm] = useState("");
  const [simulateCutoff, setSimulateCutoff] = useState(false);
  const [customCutoff, setCustomCutoff] = useState(0.5);
  const [selectedRow, setSelectedRow] = useState(null);

  const filteredAndSortedRows = useMemo(() => {
    const raw = predictionData?.predictions ? [...predictionData.predictions] : [];
    const term = searchTerm.trim().toLowerCase();
    const filtered = raw.filter((row) => {
      if (term && !row.disease.toLowerCase().includes(term)) return false;
      const isAbove = simulateCutoff ? row.probability >= customCutoff : row.predicted_positive;
      if (filterMode === "above") return isAbove;
      if (filterMode === "below") return !isAbove;
      return true;
    });

    if (sortBy === "canonical") {
      return filtered.sort(
        (a, b) => CANONICAL_CLASSES.indexOf(a.disease) - CANONICAL_CLASSES.indexOf(b.disease),
      );
    }
    if (sortBy === "alpha") {
      return filtered.sort((a, b) => a.disease.localeCompare(b.disease));
    }
    return filtered.sort((a, b) => b.probability - a.probability);
  }, [predictionData, sortBy, filterMode, searchTerm, simulateCutoff, customCutoff]);

  const simulatedAboveCount = useMemo(() => {
    if (!predictionData?.predictions) return 0;
    return predictionData.predictions.filter((r) => r.probability >= customCutoff).length;
  }, [predictionData, customCutoff]);

  if (!predictionData) {
    return (
      <section aria-labelledby="predictions-heading" className="panel-stack">
        <div className="card empty-state">
          <h2 id="predictions-heading">15-Class Model Probability Scores</h2>
          <p className="muted-text">
            No radiograph has been evaluated yet. Upload a chest X-ray (or load the synthetic phantom) and run either{" "}
            <strong>Predict Only</strong> or <strong>Run Integrated Analysis</strong>.
          </p>
          <button type="button" className="btn btn-primary" onClick={onNavigateUpload}>
            Upload an X-Ray
          </button>
        </div>
      </section>
    );
  }

  return (
    <section aria-labelledby="predictions-heading" className="panel-stack">
      <div className="card">
        <div className="section-head">
          <div>
            <h2 id="predictions-heading">15-Class Classifier Scores ({predictionData.image_filename})</h2>
            <p className="muted-text">
              Primary DenseNet121 sigmoid scores are <strong>raw uncalibrated probabilities</strong> compared against
              validation F1 cutoffs (<code>optimal_thresholds.json</code>). When validation-fitted Platt calibration
              is loaded, calibrated scores and separate calibrated thresholds are shown alongside in a distinct column.
            </p>
          </div>
          <div className="sort-toggle" role="group" aria-label="Sort disease predictions">
            <button
              type="button"
              className={`btn btn-small ${sortBy === "probability" ? "btn-primary" : "btn-secondary"}`}
              onClick={() => setSortBy("probability")}
            >
              Highest Score
            </button>
            <button
              type="button"
              className={`btn btn-small ${sortBy === "canonical" ? "btn-primary" : "btn-secondary"}`}
              onClick={() => setSortBy("canonical")}
            >
              Canonical 15 Order
            </button>
            <button
              type="button"
              className={`btn btn-small ${sortBy === "alpha" ? "btn-primary" : "btn-secondary"}`}
              onClick={() => setSortBy("alpha")}
            >
              A–Z
            </button>
          </div>
        </div>

        <div className="summary-strip">
          <div className="summary-pill">
            <span className="pill-label">Highest Score</span>
            <strong>
              {predictionData.top_class} ({(predictionData.top_probability * 100).toFixed(1)}%)
            </strong>
          </div>
          <div className="summary-pill">
            <span className="pill-label">Labels Above Locked Val Threshold</span>
            <strong>
              {predictionData.positive_labels?.length
                ? predictionData.positive_labels.join(", ")
                : "None above threshold"}
            </strong>
          </div>
        </div>

        {/* Interactive search, filter, and educational what-if cutoff simulator */}
        <div className="explorer-toolbar">
          <div className="toolbar-left">
            <label htmlFor="class-filter-input" className="sr-only">
              Filter disease classes
            </label>
            <input
              id="class-filter-input"
              type="search"
              className="search-input"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Filter 15 labels..."
            />
            <div className="button-row" role="group" aria-label="Filter predictions by threshold status">
              <button
                type="button"
                className={`mini-chip ${filterMode === "all" ? "active" : ""}`}
                onClick={() => setFilterMode("all")}
              >
                All ({predictionData.predictions?.length || 15})
              </button>
              <button
                type="button"
                className={`mini-chip ${filterMode === "above" ? "active" : ""}`}
                onClick={() => setFilterMode("above")}
              >
                Above Cutoff
              </button>
              <button
                type="button"
                className={`mini-chip ${filterMode === "below" ? "active" : ""}`}
                onClick={() => setFilterMode("below")}
              >
                Below Cutoff
              </button>
            </div>
          </div>

          <div className="simulator-box">
            <label className="checkbox-row" htmlFor="simulate-cutoff-toggle">
              <input
                id="simulate-cutoff-toggle"
                type="checkbox"
                checked={simulateCutoff}
                onChange={(e) => setSimulateCutoff(e.target.checked)}
              />
              <span>Cutoff Sensitivity Simulator (educational visualization; locked thresholds unchanged)</span>
            </label>
            {simulateCutoff && (
              <div className="simulator-slider-row">
                <label htmlFor="custom-cutoff-slider" className="mono">
                  Simulated cutoff: {customCutoff.toFixed(2)} ({simulatedAboveCount}/15 above)
                </label>
                <input
                  id="custom-cutoff-slider"
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.01"
                  value={customCutoff}
                  onChange={(e) => setCustomCutoff(Number(e.target.value))}
                />
              </div>
            )}
          </div>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Label</th>
                <th scope="col">Raw Score (Uncalibrated)</th>
                {predictionData.predictions.some((r) => typeof r.calibrated_probability === "number") && (
                  <th scope="col">Calibrated (Val Platt)</th>
                )}
                <th scope="col">Score Bar vs Threshold</th>
                <th scope="col">Val Threshold (Raw)</th>
                <th scope="col">Threshold Status</th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredAndSortedRows.map((row) => {
                const pct = Math.max(0, Math.min(100, row.probability * 100));
                const thrPct = Math.max(0, Math.min(100, row.threshold * 100));
                const simPct = Math.max(0, Math.min(100, customCutoff * 100));
                const showCal = predictionData.predictions.some((r) => typeof r.calibrated_probability === "number");
                const hasCalRow = typeof row.calibrated_probability === "number";
                const isSelected = selectedRow === row.disease;
                return (
                  <tr
                    key={row.disease}
                    className={`${row.predicted_positive ? "row-flagged" : ""} ${
                      isSelected ? "row-selected" : ""
                    }`}
                    onClick={() => setSelectedRow(row.disease)}
                  >
                    <th scope="row">{row.disease}</th>
                    <td className="mono">
                      {row.probability.toFixed(4)} ({pct.toFixed(1)}%)
                    </td>
                    {showCal && (
                      <td className="mono">
                        {hasCalRow ? (
                          <span>
                            {(row.calibrated_probability * 100).toFixed(1)}%{" "}
                            <span
                              className={`status-badge ${row.calibrated_positive ? "badge-info-pill" : "badge-neutral"}`}
                              title={`Val-fitted Platt threshold: ${row.calibrated_threshold != null ? row.calibrated_threshold.toFixed(2) : "n/a"}`}
                            >
                              {row.calibrated_positive ? "Cal+" : "Cal-"}
                            </span>
                          </span>
                        ) : (
                          <span className="muted-text">n/a</span>
                        )}
                      </td>
                    )}
                    <td>
                      <div
                        className="bar-track"
                        role="img"
                        aria-label={`${row.disease} score ${pct.toFixed(1)}%, validation threshold ${thrPct.toFixed(1)}%`}
                      >
                        <div
                          className={`bar-fill ${row.predicted_positive ? "bar-fill-active" : ""}`}
                          style={{ width: `${pct}%` }}
                        />
                        <div
                          className="threshold-tick"
                          style={{ left: `${thrPct}%` }}
                          title={`Locked Val Threshold: ${row.threshold.toFixed(3)}`}
                        />
                        {simulateCutoff && (
                          <div
                            className="sim-threshold-tick"
                            style={{ left: `${simPct}%` }}
                            title={`Simulated Cutoff: ${customCutoff.toFixed(2)}`}
                          />
                        )}
                      </div>
                    </td>
                    <td className="mono">{row.threshold.toFixed(4)}</td>
                    <td>
                      <span className={`status-badge ${row.predicted_positive ? "badge-flagged" : "badge-neutral"}`}>
                        {row.predicted_positive ? "Above val threshold" : "Below val threshold"}
                      </span>
                      {simulateCutoff && (
                        <span
                          className={`status-badge ${
                            row.probability >= customCutoff ? "badge-info-pill" : "badge-neutral"
                          }`}
                          style={{ marginLeft: "0.35rem" }}
                        >
                          Sim: {row.probability >= customCutoff ? "Above" : "Below"}
                        </span>
                      )}
                    </td>
                    <td>
                      <div className="button-row">
                        <button
                          type="button"
                          className="btn btn-small btn-secondary"
                          onClick={(e) => {
                            e.stopPropagation();
                            onInspectGradCam(row.disease);
                          }}
                          disabled={loadingGradCam}
                        >
                          Inspect Grad-CAM
                        </button>
                        {onAskClass && (
                          <button
                            type="button"
                            className="btn btn-small btn-secondary"
                            onClick={(e) => {
                              e.stopPropagation();
                              onAskClass(row.disease);
                            }}
                          >
                            Ask KB
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
