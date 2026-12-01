import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  analyzeCase,
  askQuestion,
  explainImage,
  fetchHealth,
  fetchModelInfo,
  getApiBaseUrl,
  predictImage,
  retrieveEvidence,
} from "./api/client";
import { checkImageSignature, validateImageFile } from "./utils/fileValidation";
import { createSyntheticPhantomPng } from "./utils/demoPhantom";
import OverviewPanel from "./components/OverviewPanel";
import UploadPanel from "./components/UploadPanel";
import PredictionsPanel from "./components/PredictionsPanel";
import GradCamPanel from "./components/GradCamPanel";
import KnowledgePanel from "./components/KnowledgePanel";
import IntegratedReportPanel from "./components/IntegratedReportPanel";

const NAV_VIEWS = [
  { id: "overview", label: "1. Overview & Safety" },
  { id: "upload", label: "2. Upload & Preview" },
  { id: "predictions", label: "3. 15-Class Scores" },
  { id: "gradcam", label: "4. Grad-CAM Viewer" },
  { id: "knowledge", label: "5. Cited Knowledge QA" },
  { id: "report", label: "6. Integrated Report" },
];

export default function App() {
  const apiBaseUrl = getApiBaseUrl();
  const [activeView, setActiveView] = useState("overview");

  // Backend readiness metadata
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const [checkingHealth, setCheckingHealth] = useState(false);

  // Selected X-ray file state
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [imageDimensions, setImageDimensions] = useState(null);
  const [fileError, setFileError] = useState("");
  const previewUrlRef = useRef("");

  // Shared analysis controls
  const [question, setQuestion] = useState("");
  const [explainClass, setExplainClass] = useState("");
  const [explainMethod, setExplainMethod] = useState("gradcam");
  const [includeGradcam, setIncludeGradcam] = useState(true);
  const [topK, setTopK] = useState(5);
  const [temperature, setTemperature] = useState(0.1);

  // Result states
  const [predictionData, setPredictionData] = useState(null);
  const [explainData, setExplainData] = useState(null);
  const [askResult, setAskResult] = useState(null);
  const [retrieveResult, setRetrieveResult] = useState(null);
  const [analyzeReport, setAnalyzeReport] = useState(null);

  // Loading & error banners
  const [loadingState, setLoadingState] = useState({ active: false, mode: "" });
  const [loadingKnowledge, setLoadingKnowledge] = useState("");
  const [apiError, setApiError] = useState("");
  const [knowledgeError, setKnowledgeError] = useState("");

  const refreshBackendStatus = useCallback(async () => {
    setCheckingHealth(true);
    try {
      const [h, info] = await Promise.all([
        fetchHealth(apiBaseUrl),
        fetchModelInfo(apiBaseUrl).catch(() => null),
      ]);
      setHealth(h);
      if (info) setModelInfo(info);
      setBackendOffline(false);
    } catch (err) {
      setHealth(null);
      setBackendOffline(true);
      if (err?.isOffline) {
        setApiError(err.message);
      }
    } finally {
      setCheckingHealth(false);
    }
  }, [apiBaseUrl]);

  useEffect(() => {
    refreshBackendStatus();
  }, [refreshBackendStatus]);

  useEffect(() => {
    return () => {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    };
  }, []);

  const clearPreviewUrl = () => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = "";
    }
    setPreviewUrl("");
    setImageDimensions(null);
  };

  const handleFileSelected = async (file) => {
    setApiError("");
    const basicCheck = validateImageFile(file);
    if (!basicCheck.valid) {
      setFileError(basicCheck.message);
      setSelectedFile(null);
      clearPreviewUrl();
      return;
    }

    const sigCheck = await checkImageSignature(file);
    if (!sigCheck.ok) {
      setFileError(sigCheck.reason);
      setSelectedFile(null);
      clearPreviewUrl();
      return;
    }

    clearPreviewUrl();
    const nextUrl = URL.createObjectURL(file);
    previewUrlRef.current = nextUrl;
    setPreviewUrl(nextUrl);
    setSelectedFile(file);
    setFileError("");
    setPredictionData(null);
    setExplainData(null);
    setAnalyzeReport(null);
  };

  const handleLoadSyntheticDemo = async () => {
    const phantom = createSyntheticPhantomPng();
    await handleFileSelected(phantom);
    if (!question.trim()) {
      setQuestion("What is pleural effusion and what are common symptoms?");
    }
    setActiveView("upload");
  };

  const handleClearFile = () => {
    clearPreviewUrl();
    setSelectedFile(null);
    setFileError("");
    setApiError("");
    setPredictionData(null);
    setExplainData(null);
    setAnalyzeReport(null);
  };

  const handleImageLoad = (e) => {
    const img = e.currentTarget;
    if (img?.naturalWidth && img?.naturalHeight) {
      setImageDimensions({ width: img.naturalWidth, height: img.naturalHeight });
    }
  };

  const handleRunPredict = async () => {
    if (!selectedFile || fileError) return;
    setLoadingState({ active: true, mode: "predict" });
    setApiError("");
    try {
      const res = await predictImage(selectedFile, apiBaseUrl);
      setPredictionData(res);
      setBackendOffline(false);
      setActiveView("predictions");
    } catch (err) {
      if (err?.isOffline) setBackendOffline(true);
      setApiError(err?.message || "Prediction request failed.");
    } finally {
      setLoadingState({ active: false, mode: "" });
    }
  };

  const handleRunExplain = async (targetOverride, methodOverride) => {
    if (!selectedFile || fileError) return;
    const chosen = typeof targetOverride === "string" ? targetOverride : explainClass;
    const chosenMethod = typeof methodOverride === "string" ? methodOverride : explainMethod;
    setLoadingState({ active: true, mode: "explain" });
    setApiError("");
    try {
      const res = await explainImage(selectedFile, chosen, apiBaseUrl, undefined, chosenMethod);
      setExplainData(res);
      setExplainClass(res.target_class || chosen);
      setExplainMethod(chosenMethod);
      setBackendOffline(false);
      setActiveView("gradcam");
    } catch (err) {
      if (err?.isOffline) setBackendOffline(true);
      setApiError(err?.message || "Grad-CAM generation failed.");
    } finally {
      setLoadingState({ active: false, mode: "" });
    }
  };

  const handleRunAnalyze = async () => {
    if (!selectedFile || fileError) return;
    setLoadingState({ active: true, mode: "analyze" });
    setApiError("");
    try {
      const res = await analyzeCase(
        {
          file: selectedFile,
          question,
          explainClass,
          includeGradcam,
          topK,
          explainMethod,
        },
        apiBaseUrl,
      );
      setAnalyzeReport(res);
      setPredictionData({
        image_filename: res.input?.image_filename,
        top_class: res.model_predictions?.top_class,
        top_probability: res.model_predictions?.top_probability,
        positive_labels: res.model_predictions?.positive_labels || [],
        predictions: res.model_predictions?.predictions || [],
        model_metadata: res.metadata?.model || {},
        limitations: res.limitations || [],
      });
      setExplainData(
        res.explainability
          ? {
              image_filename: res.input?.image_filename,
              ...res.explainability,
            }
          : null,
      );

      const sourceRegistry = {};
      (res.retrieved_evidence || []).forEach((chunk) => {
        sourceRegistry[`S${chunk.rank}`] = chunk;
      });
      setAskResult({
        status: res.generated_answer?.status,
        query: res.input?.retrieval_query,
        answer: res.generated_answer?.answer,
        sources: sourceRegistry,
        citation_check: res.generated_answer?.citation_validation,
        guardrails_triggered: res.generated_answer?.guardrails_triggered || [],
        model: res.generated_answer?.model,
        warnings: res.warnings || [],
        generation_metrics: res.generated_answer?.generation_metrics,
        limitations: res.limitations || [],
      });
      setRetrieveResult(null);
      setBackendOffline(false);
      setActiveView("report");
    } catch (err) {
      if (err?.isOffline) setBackendOffline(true);
      setApiError(err?.message || "Integrated analysis failed.");
    } finally {
      setLoadingState({ active: false, mode: "" });
    }
  };

  const handleAsk = async (queryOverride = null) => {
    const activeQuestion = (queryOverride ?? question).trim();
    if (queryOverride !== null) {
      setQuestion(queryOverride);
    }
    setKnowledgeError("");
    if (!activeQuestion) {
      setKnowledgeError("Please enter a non-empty question before querying the knowledge base.");
      return;
    }
    setLoadingKnowledge("ask");
    try {
      const res = await askQuestion(activeQuestion, topK, temperature, apiBaseUrl);
      setAskResult(res);
      setRetrieveResult(null);
      setBackendOffline(false);
    } catch (err) {
      if (err?.isOffline) setBackendOffline(true);
      setKnowledgeError(err?.message || "Knowledge QA request failed.");
    } finally {
      setLoadingKnowledge("");
    }
  };

  const handleRetrieveOnly = async () => {
    setKnowledgeError("");
    if (!question.trim()) {
      setKnowledgeError("Please enter a non-empty search query for retrieval.");
      return;
    }
    setLoadingKnowledge("retrieve");
    try {
      const res = await retrieveEvidence(question.trim(), topK, apiBaseUrl);
      setRetrieveResult(res);
      setAskResult(null);
      setBackendOffline(false);
    } catch (err) {
      if (err?.isOffline) setBackendOffline(true);
      setKnowledgeError(err?.message || "Retrieval request failed.");
    } finally {
      setLoadingKnowledge("");
    }
  };

  const diseaseClasses = modelInfo?.model?.disease_classes || [];

  const workflowSteps = [
    { view: "upload", label: "Radiograph", done: Boolean(selectedFile && !fileError) },
    { view: "predictions", label: "15-Class Scores", done: Boolean(predictionData) },
    { view: "gradcam", label: "Grad-CAM Map", done: Boolean(explainData) },
    { view: "knowledge", label: "Evidence & QA", done: Boolean(askResult || retrieveResult) },
    { view: "report", label: "Integrated Report", done: Boolean(analyzeReport) },
  ];

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <div className="safety-banner" role="region" aria-label="Research prototype safety notice">
        <strong>RESEARCH &amp; EDUCATIONAL PROTOTYPE ONLY:</strong> Not a medical device, not a clinical diagnosis,
        and not a substitute for qualified clinician evaluation. Knowledge coverage is limited to 2 MedlinePlus starter
        documents.
      </div>

      <header className="app-header">
        <div className="header-inner">
          <div>
            <h1 className="brand-title">MedAgent</h1>
            <p className="brand-subtitle">
              Chest Radiograph Multi-Label Screening · Grad-CAM Attribution · Cited Local RAG
            </p>
          </div>

          <div className="status-cluster" aria-live="polite">
            <span
              className={`status-badge ${
                backendOffline ? "badge-error" : health?.status === "ok" ? "badge-ok" : "badge-neutral"
              }`}
            >
              API: {backendOffline ? "Offline" : health?.status === "ok" ? "Ready" : "Checking"}
            </span>
            <span className={`status-badge ${health?.model_loaded ? "badge-ok" : "badge-neutral"}`}>
              Model: {health?.model_loaded ? "Loaded" : "Unavailable"}
            </span>
            <span className={`status-badge ${health?.retriever_loaded ? "badge-ok" : "badge-neutral"}`}>
              Index: {health?.retriever_loaded ? "Loaded" : "Unavailable"}
            </span>
            <span
              className={`status-badge ${
                health?.ollama?.reachable ? "badge-ok" : health ? "badge-warn" : "badge-neutral"
              }`}
            >
              Ollama: {health?.ollama?.reachable ? "Online" : health ? "Offline (Fallback)" : "Unknown"}
            </span>
            <button
              type="button"
              className="btn btn-small btn-secondary"
              onClick={refreshBackendStatus}
              disabled={checkingHealth}
            >
              {checkingHealth ? "Checking..." : "Refresh Status"}
            </button>
          </div>
        </div>

        {/* Live workflow progress tracker */}
        <div className="workflow-strip" aria-label="Active case progress">
          {workflowSteps.map((step, idx) => (
            <button
              key={step.view}
              type="button"
              className={`workflow-pill ${step.done ? "done" : ""} ${activeView === step.view ? "current" : ""}`}
              onClick={() => setActiveView(step.view)}
            >
              <span className="step-dot" aria-hidden="true">
                {step.done ? "✓" : idx + 1}
              </span>
              <span>{step.label}</span>
            </button>
          ))}
        </div>

        <nav className="nav-tabs" aria-label="MedAgent workspace views">
          {NAV_VIEWS.map((view) => (
            <button
              key={view.id}
              type="button"
              className={`nav-tab ${activeView === view.id ? "active" : ""}`}
              aria-current={activeView === view.id ? "page" : undefined}
              onClick={() => setActiveView(view.id)}
            >
              {view.label}
            </button>
          ))}
        </nav>
      </header>

      <main id="main-content" className="main-container">
        {apiError && (
          <div className="callout callout-error global-alert" role="alert">
            <div>
              <strong>Request Error:</strong> {apiError}
            </div>
            <button
              type="button"
              className="btn btn-small btn-secondary"
              onClick={() => setApiError("")}
              aria-label="Dismiss error alert"
            >
              Dismiss
            </button>
          </div>
        )}

        {activeView === "overview" && (
          <OverviewPanel
            health={health}
            modelInfo={modelInfo}
            apiBaseUrl={apiBaseUrl}
            onNavigate={setActiveView}
            onLoadSyntheticDemo={handleLoadSyntheticDemo}
            onSelectClassForExplain={(cls) => {
              setExplainClass(cls);
              setActiveView("upload");
            }}
            onJumpToKnowledgeWithQuery={(q) => {
              setQuestion(q);
              setActiveView("knowledge");
            }}
          />
        )}

        {activeView === "upload" && (
          <UploadPanel
            selectedFile={selectedFile}
            previewUrl={previewUrl}
            imageDimensions={imageDimensions}
            onImageLoad={handleImageLoad}
            fileError={fileError}
            onFileSelected={handleFileSelected}
            onClearFile={handleClearFile}
            onLoadSyntheticDemo={handleLoadSyntheticDemo}
            question={question}
            onQuestionChange={setQuestion}
            explainClass={explainClass}
            onExplainClassChange={setExplainClass}
            explainMethod={explainMethod}
            onExplainMethodChange={setExplainMethod}
            includeGradcam={includeGradcam}
            onIncludeGradcamChange={setIncludeGradcam}
            topK={topK}
            onTopKChange={setTopK}
            diseaseClasses={diseaseClasses}
            loadingState={loadingState}
            onRunAnalyze={handleRunAnalyze}
            onRunPredict={handleRunPredict}
            onRunExplain={() => handleRunExplain()}
            backendOffline={backendOffline}
          />
        )}

        {activeView === "predictions" && (
          <PredictionsPanel
            predictionData={predictionData}
            onInspectGradCam={(cls) => handleRunExplain(cls)}
            onAskClass={(cls) => {
              const query = `What is ${cls.toLowerCase().replace("_", " ")}?`;
              setActiveView("knowledge");
              handleAsk(query);
            }}
            onNavigateUpload={() => setActiveView("upload")}
            loadingGradCam={loadingState.mode === "explain"}
          />
        )}

        {activeView === "gradcam" && (
          <GradCamPanel
            previewUrl={previewUrl}
            explainData={explainData}
            predictionData={predictionData}
            diseaseClasses={diseaseClasses}
            selectedClass={explainClass}
            onSelectClass={setExplainClass}
            explainMethod={explainMethod}
            onExplainMethodChange={setExplainMethod}
            onRunExplain={(cls, meth) => handleRunExplain(cls, meth)}
            loadingGradCam={loadingState.mode === "explain"}
            hasFile={Boolean(selectedFile && !fileError)}
            onNavigateUpload={() => setActiveView("upload")}
          />
        )}

        {activeView === "knowledge" && (
          <KnowledgePanel
            question={question}
            onQuestionChange={setQuestion}
            topK={topK}
            onTopKChange={setTopK}
            temperature={temperature}
            onTemperatureChange={setTemperature}
            askResult={askResult}
            retrieveResult={retrieveResult}
            knowledgeError={knowledgeError}
            onAsk={() => handleAsk()}
            onRetrieveOnly={handleRetrieveOnly}
            loadingKnowledge={loadingKnowledge}
          />
        )}

        {activeView === "report" && (
          <IntegratedReportPanel
            report={analyzeReport}
            previewUrl={previewUrl}
            onNavigateUpload={() => setActiveView("upload")}
          />
        )}
      </main>

      <footer className="app-footer">
        <p>
          MedAgent Local Research Interface · Configured API: <code>{apiBaseUrl}</code> · Non-clinical prototype (NIH
          ChestX-ray14 + 2 MedlinePlus starter docs)
        </p>
      </footer>
    </div>
  );
}
