import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  analyzeCase,
  chatQuestion,
  explainImage,
  fetchHealth,
  fetchModelInfo,
  getApiBaseUrl,
  predictImage,
  retrieveEvidence,
} from "./api/client";
import { checkImageSignature, formatBytes, validateImageFile } from "./utils/fileValidation";
import { createSyntheticPhantomPng } from "./utils/demoPhantom";
import ChatSidebar from "./components/ChatSidebar";
import ChatMessage from "./components/ChatMessage";
import ChatComposer from "./components/ChatComposer";
import OverviewPanel from "./components/OverviewPanel";

let _seq = 1;
function nextId(prefix = "id") {
  _seq += 1;
  return `${prefix}-${Date.now()}-${_seq}`;
}

function createEmptySession(title = "New Case Chat") {
  return {
    id: nextId("case"),
    title,
    createdAt: new Date().toISOString(),
    lastFilename: "",
    lastFile: null,
    lastPreviewUrl: "",
    messages: [],
  };
}

function truncateTitle(text, fallback = "Radiology Analysis") {
  const clean = (text || "").trim().replace(/\s+/g, " ");
  if (!clean) return fallback;
  return clean.length > 40 ? `${clean.slice(0, 38)}...` : clean;
}

export default function App() {
  const apiBaseUrl = getApiBaseUrl();

  // Backend status & metadata
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const [checkingHealth, setCheckingHealth] = useState(false);
  const [globalError, setGlobalError] = useState("");

  // Multi-thread ChatGPT sessions
  const [sessions, setSessions] = useState(() => [createEmptySession("New Case Chat")]);
  const [activeSessionId, setActiveSessionId] = useState("");
  const resolvedSessionId = activeSessionId && sessions.some((s) => s.id === activeSessionId)
    ? activeSessionId
    : sessions[0]?.id;
  const activeSession = useMemo(
    () => sessions.find((s) => s.id === resolvedSessionId) || sessions[0],
    [sessions, resolvedSessionId],
  );

  // Staged file & prompt controls in bottom composer
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [imageDimensions, setImageDimensions] = useState(null);
  const [fileError, setFileError] = useState("");
  const [prompt, setPrompt] = useState("");
  const [imageMode, setImageMode] = useState("analyze");
  const [textMode, setTextMode] = useState("chat");
  const [explainClass, setExplainClass] = useState("");
  const [explainMethod, setExplainMethod] = useState("gradcam");
  const [topK, setTopK] = useState(5);
  const [temperature, setTemperature] = useState(0.1);

  // UI overlays & busy state
  const [sending, setSending] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [showScopeModal, setShowScopeModal] = useState(false);
  const [showGuardrailTools, setShowGuardrailTools] = useState(false);

  const createdUrlsRef = useRef([]);
  const messagesEndRef = useRef(null);

  const registerPreviewUrl = (file) => {
    if (!file || typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
      return "";
    }
    const url = URL.createObjectURL(file);
    createdUrlsRef.current.push(url);
    return url;
  };

  useEffect(() => {
    return () => {
      createdUrlsRef.current.forEach((url) => {
        try {
          URL.revokeObjectURL(url);
        } catch {
          // ignore
        }
      });
    };
  }, []);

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
      setGlobalError("");
    } catch (err) {
      setHealth(null);
      setBackendOffline(true);
      if (err?.isOffline) {
        setGlobalError(err.message);
      }
    } finally {
      setCheckingHealth(false);
    }
  }, [apiBaseUrl]);

  useEffect(() => {
    refreshBackendStatus();
  }, [refreshBackendStatus]);

  useEffect(() => {
    if (messagesEndRef.current && typeof messagesEndRef.current.scrollIntoView === "function") {
      messagesEndRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [activeSession?.messages?.length]);

  const updateSession = useCallback((sessionId, updater) => {
    setSessions((prev) => prev.map((s) => (s.id === sessionId ? updater(s) : s)));
  }, []);

  const handleFileSelected = async (file) => {
    setGlobalError("");
    const basicCheck = validateImageFile(file);
    if (!basicCheck.valid) {
      setFileError(basicCheck.message);
      setSelectedFile(null);
      setPreviewUrl("");
      setImageDimensions(null);
      return null;
    }

    const sigCheck = await checkImageSignature(file);
    if (!sigCheck.ok) {
      setFileError(sigCheck.reason);
      setSelectedFile(null);
      setPreviewUrl("");
      setImageDimensions(null);
      return null;
    }

    const url = registerPreviewUrl(file);
    setSelectedFile(file);
    setPreviewUrl(url);
    setImageDimensions(null);
    setFileError("");

    if (url && typeof Image !== "undefined") {
      const probe = new Image();
      probe.onload = () => {
        if (probe.naturalWidth && probe.naturalHeight) {
          setImageDimensions({ width: probe.naturalWidth, height: probe.naturalHeight });
        }
      };
      probe.src = url;
    }
    return { file, url };
  };

  const handleClearStagedFile = () => {
    setSelectedFile(null);
    setPreviewUrl("");
    setImageDimensions(null);
    setFileError("");
  };

  const handleNewChat = () => {
    const fresh = createEmptySession("New Case Chat");
    setSessions((prev) => [fresh, ...prev]);
    setActiveSessionId(fresh.id);
    setPrompt("");
    handleClearStagedFile();
    setGlobalError("");
  };

  const handleLoadSyntheticDemo = async (autoSubmit = false) => {
    const phantom = createSyntheticPhantomPng();
    const staged = await handleFileSelected(phantom);
    const defaultQ = "What is pleural effusion and what are common symptoms?";
    if (!prompt.trim()) {
      setPrompt(defaultQ);
    }
    setShowScopeModal(false);
    if (autoSubmit && staged) {
      await executeSend({
        overridePrompt: defaultQ,
        overrideFile: staged.file,
        overridePreviewUrl: staged.url,
        overrideImageMode: "analyze",
      });
    }
  };

  const executeSend = async ({
    overridePrompt = null,
    overrideFile = null,
    overridePreviewUrl = null,
    overrideImageMode = null,
    overrideTextMode = null,
  } = {}) => {
    if (sending) return;

    const targetSessionId = activeSession.id;
    const fileToUse = overrideFile !== null ? overrideFile : selectedFile;
    const previewToUse = overridePreviewUrl !== null ? overridePreviewUrl : previewUrl;
    const hasFile = Boolean(fileToUse && (overrideFile !== null || !fileError));
    const activeImageMode = overrideImageMode || imageMode;
    const activeTextMode = overrideTextMode || textMode;
    const rawText = (overridePrompt !== null ? overridePrompt : prompt).trim();

    if (!hasFile && !rawText) return;

    const modeLabel = hasFile
      ? activeImageMode === "predict"
        ? "Predict Only"
        : activeImageMode === "explain"
          ? `Grad-CAM Only (${explainMethod === "gradcam++" ? "Grad-CAM++" : "Grad-CAM"})`
          : `Integrated Analysis (${explainMethod === "gradcam++" ? "Grad-CAM++" : "Grad-CAM"})`
      : activeTextMode === "retrieve"
        ? "Retrieve Passages"
        : "Cited Knowledge QA";

    const displayUserText =
      rawText ||
      (hasFile
        ? activeImageMode === "predict"
          ? `Score all 15 NIH ChestX-ray14 labels for ${fileToUse.name}.`
          : activeImageMode === "explain"
            ? `Generate ${explainMethod === "gradcam++" ? "Grad-CAM++" : "Grad-CAM"} attribution heatmap for ${fileToUse.name}.`
            : `Run full multimodal screening, ${explainMethod === "gradcam++" ? "Grad-CAM++" : "Grad-CAM"}, and knowledge synthesis for ${fileToUse.name}.`
        : "");

    const userMsgId = nextId("usr");
    const pendingAsstId = nextId("ast");
    const nowIso = new Date().toISOString();

    const userMessage = {
      id: userMsgId,
      role: "user",
      timestamp: nowIso,
      text: displayUserText,
      modeLabel,
      imageFilename: hasFile ? fileToUse.name : "",
      imagePreviewUrl: hasFile ? previewToUse : "",
      imageMeta: hasFile
        ? `${formatBytes(fileToUse.size)}${imageDimensions ? ` · ${imageDimensions.width}×${imageDimensions.height} px` : ""}`
        : "",
    };

    const pendingAssistant = {
      id: pendingAsstId,
      role: "assistant",
      pending: true,
      pendingText: hasFile
        ? `Running DenseNet121${activeImageMode !== "predict" ? ` + ${explainMethod === "gradcam++" ? "Grad-CAM++" : "Grad-CAM"}` : ""}${activeImageMode === "analyze" ? " + FastEmbed + Ollama" : ""}...`
        : activeTextMode === "retrieve"
          ? "Searching MedlinePlus vector index..."
          : "Retrieving MedlinePlus evidence & generating cited response via Ollama...",
    };

    updateSession(targetSessionId, (s) => {
      const updatedTitle =
        s.messages.length === 0
          ? hasFile
            ? `${fileToUse.name}${rawText ? ` · ${truncateTitle(rawText, "")}` : ""}`
            : truncateTitle(displayUserText, "Medical Knowledge QA")
          : s.title;
      return {
        ...s,
        title: updatedTitle,
        lastFilename: hasFile ? fileToUse.name : s.lastFilename,
        lastFile: hasFile ? fileToUse : s.lastFile,
        lastPreviewUrl: hasFile ? previewToUse : s.lastPreviewUrl,
        messages: [...s.messages, userMessage, pendingAssistant],
      };
    });

    // Clear composer prompt and staged attachment cleanly on submit (just like ChatGPT)
    setPrompt("");
    if (overrideFile === null && hasFile) {
      setSelectedFile(null);
      setPreviewUrl("");
      setImageDimensions(null);
      setFileError("");
    }

    setSending(true);
    setGlobalError("");

    try {
      let assistantMessage = {
        id: pendingAsstId,
        role: "assistant",
        timestamp: new Date().toISOString(),
        pending: false,
        sourceFile: hasFile ? fileToUse : null,
        imageFilename: hasFile ? fileToUse.name : "",
        imagePreviewUrl: hasFile ? previewToUse : "",
        explainMethod,
      };

      if (hasFile) {
        if (activeImageMode === "predict") {
          const predRes = await predictImage(fileToUse, apiBaseUrl);
          assistantMessage = {
            ...assistantMessage,
            predictionData: predRes,
            limitations: predRes.limitations || [],
          };
        } else if (activeImageMode === "explain") {
          const expRes = await explainImage(fileToUse, explainClass, apiBaseUrl, undefined, explainMethod);
          assistantMessage = {
            ...assistantMessage,
            explainData: expRes,
            explainMethod: expRes.method === "Grad-CAM++" ? "gradcam++" : explainMethod,
          };
        } else {
          const res = await analyzeCase(
            {
              file: fileToUse,
              question: rawText,
              explainClass,
              includeGradcam: true,
              topK,
              explainMethod,
            },
            apiBaseUrl,
          );
          const sourceRegistry = {};
          (res.retrieved_evidence || []).forEach((chunk) => {
            sourceRegistry[`S${chunk.rank}`] = chunk;
          });
          assistantMessage = {
            ...assistantMessage,
            report: res,
            predictionData: {
              image_filename: res.input?.image_filename,
              top_class: res.model_predictions?.top_class,
              top_probability: res.model_predictions?.top_probability,
              positive_labels: res.model_predictions?.positive_labels || [],
              predictions: res.model_predictions?.predictions || [],
              model_metadata: res.metadata?.model || {},
              limitations: res.limitations || [],
            },
            explainData: res.explainability
              ? {
                  image_filename: res.input?.image_filename,
                  ...res.explainability,
                }
              : null,
            askResult: {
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
            },
            warnings: res.warnings || [],
            limitations: res.limitations || [],
          };
        }
      } else if (activeTextMode === "retrieve") {
        const retRes = await retrieveEvidence(rawText, topK, apiBaseUrl);
        assistantMessage = {
          ...assistantMessage,
          retrieveResult: retRes,
          limitations: retRes.knowledge_base?.coverage_note ? [retRes.knowledge_base.coverage_note] : [],
        };
      } else {
        const chatRes = await chatQuestion(rawText, topK, temperature, apiBaseUrl);
        assistantMessage = {
          ...assistantMessage,
          askResult: chatRes,
          warnings: chatRes.warnings || [],
          limitations: chatRes.limitations || [],
        };
      }

      setBackendOffline(false);
      updateSession(targetSessionId, (s) => ({
        ...s,
        messages: s.messages.map((m) => (m.id === pendingAsstId ? assistantMessage : m)),
      }));
    } catch (err) {
      if (err?.isOffline) setBackendOffline(true);
      const errMsg = err?.message || "Request failed.";
      setGlobalError(errMsg);
      updateSession(targetSessionId, (s) => ({
        ...s,
        messages: s.messages.map((m) =>
          m.id === pendingAsstId
            ? {
                id: pendingAsstId,
                role: "assistant",
                pending: false,
                timestamp: new Date().toISOString(),
                error: errMsg,
              }
            : m,
        ),
      }));
    } finally {
      setSending(false);
    }
  };

  // Re-run Grad-CAM or Grad-CAM++ directly inside an existing assistant message card
  const handleExplainTurn = async (messageId, targetCls, methodOverride) => {
    const targetSessionId = activeSession.id;
    const targetMsg = activeSession.messages.find((m) => m.id === messageId);
    const fileToUse = targetMsg?.sourceFile || activeSession.lastFile;
    if (!fileToUse || sending) return;

    const method = methodOverride || targetMsg?.explainMethod || explainMethod;
    setSending(true);
    setGlobalError("");
    try {
      const expRes = await explainImage(fileToUse, targetCls || "", apiBaseUrl, undefined, method);
      setBackendOffline(false);
      updateSession(targetSessionId, (s) => ({
        ...s,
        messages: s.messages.map((m) =>
          m.id === messageId
            ? {
                ...m,
                explainData: expRes,
                explainMethod: method,
              }
            : m,
        ),
      }));
    } catch (err) {
      if (err?.isOffline) setBackendOffline(true);
      setGlobalError(err?.message || "Grad-CAM recomputation failed.");
    } finally {
      setSending(false);
    }
  };

  const diseaseClasses = modelInfo?.model?.disease_classes || [];

  return (
    <div className="chatgpt-app">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <div className="safety-banner" role="region" aria-label="Research prototype safety notice">
        <strong>RESEARCH &amp; EDUCATIONAL PROTOTYPE ONLY:</strong> Not a medical device, not a clinical diagnosis,
        and not a substitute for qualified clinician evaluation. Knowledge coverage is limited to 2 MedlinePlus starter
        documents.
      </div>

      <div className="chatgpt-workspace">
        <ChatSidebar
          sessions={sessions}
          activeSessionId={activeSession.id}
          onSelectSession={(id) => {
            setActiveSessionId(id);
            handleClearStagedFile();
          }}
          onNewChat={handleNewChat}
          health={health}
          modelInfo={modelInfo}
          backendOffline={backendOffline}
          checkingHealth={checkingHealth}
          onRefreshStatus={refreshBackendStatus}
          onOpenScopeModal={() => setShowScopeModal(true)}
          showGuardrailTools={showGuardrailTools}
          onToggleGuardrailTools={() => setShowGuardrailTools((v) => !v)}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
        />

        <div className="chat-main-pane">
          <header className="chat-topbar">
            <div className="topbar-left">
              <button
                type="button"
                className="btn btn-small btn-secondary"
                onClick={() => setSidebarOpen((v) => !v)}
                aria-label="Toggle conversation sidebar"
              >
                {sidebarOpen ? "Hide Sidebar" : "Show Sidebar"}
              </button>
              <div className="topbar-title-block">
                <strong className="topbar-title">{activeSession.title}</strong>
                <span className="muted-text topbar-sub">
                  DenseNet121 (15 classes) · Grad-CAM / Grad-CAM++ · FastEmbed · Ollama llama3.2:3b
                </span>
              </div>
            </div>

            <div className="topbar-right">
              <span
                className={`status-badge ${
                  backendOffline ? "badge-error" : health?.status === "ok" ? "badge-ok" : "badge-neutral"
                }`}
              >
                API: {backendOffline ? "Offline" : health?.status === "ok" ? "Ready" : "Checking"}
              </span>
              <span
                className={`status-badge ${
                  health?.ollama?.reachable ? "badge-ok" : health ? "badge-warn" : "badge-neutral"
                }`}
              >
                Ollama: {health?.ollama?.reachable ? "Online" : health ? "Offline (Fallback)" : "Unknown"}
              </span>
            </div>
          </header>

          {globalError && (
            <div className="callout callout-error global-chat-alert" role="alert">
              <div>
                <strong>Notice:</strong> {globalError}
              </div>
              <button
                type="button"
                className="btn btn-small btn-secondary"
                onClick={() => setGlobalError("")}
                aria-label="Dismiss error alert"
              >
                Dismiss
              </button>
            </div>
          )}

          <main id="main-content" className="chat-scroll-area">
            {activeSession.messages.length === 0 ? (
              <div className="chat-welcome">
                <div className="welcome-badge">Interactive Multimodal Radiology Chat</div>
                <h2>MedAgent Assistant</h2>
                <p className="lead-text">
                  Ask chest radiology questions backed by cited MedlinePlus sources, or attach a chest radiograph to
                  generate all 15 DenseNet121 scores, Grad-CAM / Grad-CAM++ heatmaps, and grounded synthesis inside the
                  conversation.
                </p>

                <div className="callout callout-warning" role="note" style={{ textAlign: "left" }}>
                  <strong>Strictly Non-Diagnostic Research View:</strong> Primary DenseNet121 sigmoids are{" "}
                  <em>uncalibrated</em> (<code>Mean ECE = 0.3294</code>), optional validation-fitted Platt scores appear
                  in a separate column when loaded, Grad-CAM/++ show coarse gradient attributions rather than segmentation
                  masks, and the curated KB reflects educational reference passages with partial pattern coverage.
                </div>

                <div className="starter-grid" role="group" aria-label="Suggested starter actions">
                  <button
                    type="button"
                    className="starter-card starter-primary"
                    disabled={sending || backendOffline}
                    onClick={() => handleLoadSyntheticDemo(true)}
                  >
                    <strong>Analyze Demo Chest X-Ray Phantom</strong>
                    <span>Attach 224×224 phantom + ask about pleural effusion (full pipeline)</span>
                  </button>

                  <button
                    type="button"
                    className="starter-card"
                    disabled={sending || backendOffline}
                    onClick={() =>
                      executeSend({
                        overridePrompt: "What is pleural effusion and how is it evaluated?",
                        overrideFile: null,
                        overrideTextMode: "chat",
                      })
                    }
                  >
                    <strong>Pleural Effusion Evaluation</strong>
                    <span>Query cited MedlinePlus passages via POST /chat</span>
                  </button>

                  <button
                    type="button"
                    className="starter-card"
                    disabled={sending || backendOffline}
                    onClick={() =>
                      executeSend({
                        overridePrompt: "What is atelectasis and what can cause it?",
                        overrideFile: null,
                        overrideTextMode: "chat",
                      })
                    }
                  >
                    <strong>Atelectasis Risk Factors</strong>
                    <span>Retrieve &amp; verify [S#] citations from local RAG index</span>
                  </button>

                  <button
                    type="button"
                    className="starter-card"
                    disabled={sending || backendOffline}
                    onClick={() =>
                      executeSend({
                        overridePrompt: "What is the recommended dosage of metformin for diabetes?",
                        overrideFile: null,
                        overrideTextMode: "chat",
                      })
                    }
                  >
                    <strong>Out-of-Scope Guardrail Check</strong>
                    <span>Verify safe abstention when KB lacks source coverage</span>
                  </button>
                </div>

                <div className="welcome-secondary-actions">
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => handleLoadSyntheticDemo(false)}
                  >
                    Stage Demo Phantom in Composer Only
                  </button>
                  <button type="button" className="btn btn-secondary" onClick={() => setShowScopeModal(true)}>
                    Inspect Pipeline &amp; 15-Label Scope
                  </button>
                </div>
              </div>
            ) : (
              <div className="chat-thread">
                {activeSession.messages.map((msg) => (
                  <ChatMessage
                    key={msg.id}
                    message={msg}
                    diseaseClasses={diseaseClasses}
                    loading={sending}
                    onExplainTurn={handleExplainTurn}
                    onFollowUpPrompt={(text) =>
                      executeSend({
                        overridePrompt: text,
                        overrideFile: null,
                        overrideTextMode: "chat",
                      })
                    }
                    onQuickAttachDemo={() => handleLoadSyntheticDemo(false)}
                  />
                ))}
                <div ref={messagesEndRef} />
              </div>
            )}
          </main>

          <ChatComposer
            selectedFile={selectedFile}
            previewUrl={previewUrl}
            imageDimensions={imageDimensions}
            fileError={fileError}
            onDismissFileError={() => setFileError("")}
            onFileSelected={handleFileSelected}
            onClearFile={handleClearStagedFile}
            onLoadSyntheticDemo={() => handleLoadSyntheticDemo(false)}
            activeSessionFile={activeSession.lastFile}
            onReattachSessionFile={() => {
              if (activeSession.lastFile) {
                setSelectedFile(activeSession.lastFile);
                setPreviewUrl(activeSession.lastPreviewUrl || registerPreviewUrl(activeSession.lastFile));
                setFileError("");
              }
            }}
            prompt={prompt}
            onPromptChange={setPrompt}
            imageMode={imageMode}
            onImageModeChange={setImageMode}
            textMode={textMode}
            onTextModeChange={setTextMode}
            explainClass={explainClass}
            onExplainClassChange={setExplainClass}
            explainMethod={explainMethod}
            onExplainMethodChange={setExplainMethod}
            topK={topK}
            onTopKChange={setTopK}
            temperature={temperature}
            onTemperatureChange={setTemperature}
            diseaseClasses={diseaseClasses}
            loading={sending}
            backendOffline={backendOffline}
            showGuardrailTools={showGuardrailTools}
            onSend={() => executeSend()}
          />
        </div>
      </div>

      {/* Modal Inspector for Pipeline Architecture & 15-Label KB Coverage */}
      {showScopeModal && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="MedAgent Architecture and 15-Label Scope"
        >
          <div className="modal-panel">
            <div className="modal-header">
              <strong>Architecture Pipeline &amp; 15-Class Scope Explorer</strong>
              <button
                type="button"
                className="btn btn-small btn-secondary"
                onClick={() => setShowScopeModal(false)}
              >
                Close
              </button>
            </div>
            <div className="modal-body">
              <OverviewPanel
                health={health}
                modelInfo={modelInfo}
                apiBaseUrl={apiBaseUrl}
                onNavigate={() => setShowScopeModal(false)}
                onLoadSyntheticDemo={() => handleLoadSyntheticDemo(false)}
                onSelectClassForExplain={(cls) => {
                  setExplainClass(cls);
                  setShowScopeModal(false);
                }}
                onJumpToKnowledgeWithQuery={(q) => {
                  setShowScopeModal(false);
                  executeSend({ overridePrompt: q, overrideFile: null, overrideTextMode: "chat" });
                }}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
