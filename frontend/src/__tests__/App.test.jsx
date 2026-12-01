import React from "react";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { chatQuestion } from "../api/client";

const CLASSES_15 = [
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

function makeSamplePredictions() {
  return CLASSES_15.map((cls, idx) => ({
    disease: cls,
    probability: Number((0.9 - idx * 0.05).toFixed(4)),
    threshold: 0.5,
    predicted_positive: idx < 2,
  }));
}

function makeFakePngFile(name = "sample_xray.png", sizeOverride = null) {
  const pngHeader = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d]);
  const file = new File([pngHeader], name, { type: "image/png" });
  if (sizeOverride !== null) {
    Object.defineProperty(file, "size", { value: sizeOverride });
  }
  return file;
}

function jsonResponse(payload, status = 200) {
  return Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(payload),
  });
}

describe("MedAgent Frontend Application", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders visible non-diagnostic safety banner and handles backend offline gracefully", async () => {
    globalThis.fetch.mockRejectedValue(new TypeError("Failed to fetch"));

    render(<App />);

    expect(screen.getByRole("region", { name: /Research prototype safety notice/i })).toHaveTextContent(
      /NOT a clinical diagnosis/i,
    );

    await waitFor(() => {
      expect(screen.getByText("API: Offline")).toBeInTheDocument();
    });
    expect(screen.getByRole("alert")).toHaveTextContent(/Backend API unreachable/i);
  });

  it("validates unsupported, empty, corrupt, and oversized files and supports preview/remove", async () => {
    globalThis.fetch.mockImplementation((url) => {
      if (url.endsWith("/health")) {
        return jsonResponse({
          status: "ok",
          model_loaded: true,
          retriever_loaded: true,
          ollama: { reachable: true, expected_model: "llama3.2:3b", model_available: true },
          disclaimer: "Research prototype only",
        });
      }
      if (url.endsWith("/model-info")) {
        return jsonResponse({
          model: { num_classes: 15, disease_classes: CLASSES_15, normalization: { mean: [0.5], std: [0.5] } },
          knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt"] },
          limitations: ["Not for clinical diagnosis"],
        });
      }
      return jsonResponse({}, 404);
    });

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /2\. Upload & Preview/i }));

    const fileInput = document.getElementById("xray-upload-input");

    // 1. Unsupported extension
    const pdfFile = new File(["%PDF-1.4"], "notes.pdf", { type: "application/pdf" });
    fireEvent.change(fileInput, { target: { files: [pdfFile] } });
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported file extension/i);
    });

    // 2. Empty file
    const emptyPng = new File([], "empty.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [emptyPng] } });
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/empty \(0 bytes\)/i);
    });

    // 3. Oversized file (> 15 MB)
    const bigPng = makeFakePngFile("huge.png", 16 * 1024 * 1024);
    fireEvent.change(fileInput, { target: { files: [bigPng] } });
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/exceeds the 15 MB upload limit/i);
    });

    // 4. Corrupt bytes disguised as .png
    const corruptPng = new File(["plain text disguised as png"], "corrupt.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [corruptPng] } });
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Invalid image file bytes detected/i);
    });

    // 5. Valid PNG preview and remove flow
    const validPng = makeFakePngFile("00000076_000.png");
    fireEvent.change(fileInput, { target: { files: [validPng] } });
    await waitFor(() => {
      expect(screen.getByText("00000076_000.png")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    expect(screen.queryByText("00000076_000.png")).not.toBeInTheDocument();
  });

  it("handles Ollama offline and zero-retrieval cases while preserving separated integrated report sections", async () => {
    const preds = makeSamplePredictions();
    globalThis.fetch.mockImplementation((url) => {
      if (url.endsWith("/health")) {
        return jsonResponse({
          status: "ok",
          model_loaded: true,
          retriever_loaded: true,
          ollama: { reachable: false, expected_model: "llama3.2:3b", model_available: false },
          disclaimer: "Research prototype only",
        });
      }
      if (url.endsWith("/model-info")) {
        return jsonResponse({
          model: { num_classes: 15, disease_classes: CLASSES_15, checkpoint: "best_model.pth", checkpoint_epoch: 1 },
          knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt", "pleural_effusion_medlineplus.txt"] },
          limitations: ["Prototype only", "2 MedlinePlus docs only"],
        });
      }
      if (url.endsWith("/analyze")) {
        return jsonResponse({
          project: "MedAgent",
          generated_at: "2026-12-01T12:00:00Z",
          input: {
            image_filename: "00000076_000.png",
            user_question: "What is pleural effusion?",
            retrieval_query: "What is pleural effusion?",
          },
          model_predictions: {
            predictions: preds,
            positive_labels: ["Atelectasis", "Cardiomegaly"],
            top_class: "Atelectasis",
            top_probability: 0.9,
          },
          explainability: {
            method: "Grad-CAM",
            target_layer: "model.features.denseblock4",
            target_class: "Atelectasis",
            class_index: 0,
            probability: 0.9,
            threshold: 0.5,
            heatmap_shape: [224, 224],
            heatmap_stats: { min: 0, max: 1, mean: 0.35 },
            overlay_base64: "iVBORw0KGgo=",
            hooks_cleaned: true,
            attribution_note: "Coarse gradient map, not a lesion segmentation mask.",
          },
          retrieved_evidence: [],
          generated_answer: {
            status: "llm_offline",
            answer: "Local LLM (Ollama) is offline; review sources directly.",
            citation_validation: { valid_ids: [], invalid_ids: [], all_identifiers_valid: true, has_citations: false },
            guardrails_triggered: ["empty_evidence_abstention"],
            model: null,
          },
          warnings: ["Ollama host offline."],
          limitations: ["NOT a clinical diagnosis", "2 MedlinePlus docs only"],
          metadata: {
            model: { checkpoint: "best_model.pth", checkpoint_epoch: 1 },
            knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt", "pleural_effusion_medlineplus.txt"] },
          },
        });
      }
      if (url.endsWith("/retrieve")) {
        return jsonResponse({
          query: "metformin dosage",
          top_k: 5,
          results: [],
          knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt"] },
        });
      }
      return jsonResponse({}, 404);
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("Ollama: Offline (Fallback)")).toBeInTheDocument();
    });

    // Upload valid X-ray and run integrated analysis
    fireEvent.click(screen.getByRole("button", { name: /2\. Upload & Preview/i }));
    const fileInput = document.getElementById("xray-upload-input");
    fireEvent.change(fileInput, { target: { files: [makeFakePngFile("00000076_000.png")] } });
    await waitFor(() => expect(screen.getByText("00000076_000.png")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: "Run Integrated Analysis" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Integrated Research Analysis Report" })).toBeInTheDocument();
    });

    // Separate report sections visible even when Ollama is offline and retrieved evidence is empty
    expect(screen.getByRole("heading", { name: /1\. Vision Classifier Output/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /2\. Grad-CAM Feature Attribution/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /3\. Grounded Language Model Synthesis/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /4\. Retrieved Knowledge Base Sources \(0\)/i })).toBeInTheDocument();
    expect(screen.getByText(/No relevant passages were retrieved from the starter index/i)).toBeInTheDocument();
    expect(screen.getByText(/Ollama host offline\./i)).toBeInTheDocument();

    // Check 15-class predictions view
    fireEvent.click(screen.getByRole("button", { name: /3\. 15-Class Scores/i }));
    const table = screen.getByRole("table");
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(16); // 1 header row + 15 class rows

    // Check retrieval returning zero passages inside RAG view
    fireEvent.click(screen.getByRole("button", { name: /5\. Cited Knowledge QA/i }));
    fireEvent.change(screen.getByLabelText("Medical Knowledge Question"), {
      target: { value: "metformin dosage" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Retrieve Passages Only" }));
    await waitFor(() => {
      expect(screen.getByText(/zero matching passages/i)).toBeInTheDocument();
    });
  });

  it("surfaces backend HTTP 400 error alerts, Grad-CAM recompute, and insufficient-evidence /ask responses", async () => {
    globalThis.fetch.mockImplementation((url) => {
      if (url.endsWith("/health")) {
        return jsonResponse({
          status: "ok",
          model_loaded: true,
          retriever_loaded: true,
          ollama: { reachable: true, expected_model: "llama3.2:3b", model_available: true },
          disclaimer: "Research prototype only",
        });
      }
      if (url.endsWith("/model-info")) {
        return jsonResponse({
          model: { num_classes: 15, disease_classes: CLASSES_15 },
          knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt"] },
          limitations: ["Prototype only"],
        });
      }
      if (url.endsWith("/predict")) {
        return jsonResponse(
          { detail: "Unable to decode uploaded image bytes.", error_type: "InvalidImageError" },
          400,
        );
      }
      if (url.endsWith("/explain")) {
        return jsonResponse({
          image_filename: "00000076_000.png",
          method: "Grad-CAM",
          target_layer: "model.features.denseblock4",
          target_class: "Effusion",
          class_index: 2,
          probability: 0.882,
          threshold: 0.35,
          heatmap_shape: [224, 224],
          heatmap_stats: { min: 0, max: 1, mean: 0.42 },
          overlay_base64: "iVBORw0KGgo=",
          hooks_cleaned: true,
          attribution_note: "Coarse gradient map, not a lesion segmentation mask.",
        });
      }
      if (url.endsWith("/ask")) {
        return jsonResponse({
          status: "insufficient_evidence",
          query: "What is metformin?",
          answer: "The available retrieved evidence is insufficient to answer this question.",
          sources: {},
          citation_check: { valid_ids: [], invalid_ids: [], all_identifiers_valid: true, has_citations: false },
          guardrails_triggered: ["oos_confabulation_blocked"],
          model: "llama3.2:3b",
          warnings: [],
          limitations: ["2 MedlinePlus docs only"],
        });
      }
      return jsonResponse({}, 404);
    });

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /2\. Upload & Preview/i }));
    const fileInput = document.getElementById("xray-upload-input");
    fireEvent.change(fileInput, { target: { files: [makeFakePngFile("00000076_000.png")] } });
    await waitFor(() => expect(screen.getByText("00000076_000.png")).toBeInTheDocument());

    // Trigger backend HTTP 400 error on /predict
    fireEvent.click(screen.getByRole("button", { name: "Predict Only" }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Unable to decode uploaded image bytes/i);
    });

    // Run Grad-CAM Only -> opens Grad-CAM viewer
    fireEvent.click(screen.getByRole("button", { name: "Grad-CAM Only" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Grad-CAM Feature Attribution \(Effusion\)/i })).toBeInTheDocument();
    });
    expect(screen.getByText(/Verified Cleaned \(true\)/i)).toBeInTheDocument();

    // Insufficient evidence check on /ask
    fireEvent.click(screen.getByRole("button", { name: /5\. Cited Knowledge QA/i }));
    fireEvent.change(screen.getByLabelText("Medical Knowledge Question"), {
      target: { value: "What is metformin?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Ask with Citations" }));
    await waitFor(() => {
      expect(screen.getByText("Status: insufficient_evidence")).toBeInTheDocument();
    });
    expect(screen.getByText(/oos_confabulation_blocked/i)).toBeInTheDocument();
  });

  it("supports interactive pipeline stages, synthetic phantom, windowing, cutoff simulator, Grad-CAM modes, and citation highlighting", async () => {
    const preds = makeSamplePredictions();
    globalThis.fetch.mockImplementation((url) => {
      if (url.endsWith("/health")) {
        return jsonResponse({
          status: "ok",
          model_loaded: true,
          retriever_loaded: true,
          ollama: { reachable: true, version: "0.40.19", expected_model: "llama3.2:3b", model_available: true },
          disclaimer: "Research prototype only",
        });
      }
      if (url.endsWith("/model-info")) {
        return jsonResponse({
          model: { num_classes: 15, disease_classes: CLASSES_15, checkpoint: "best_model.pth", checkpoint_epoch: 1 },
          knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt", "pleural_effusion_medlineplus.txt"] },
          limitations: ["Prototype only", "2 MedlinePlus docs only"],
        });
      }
      if (url.endsWith("/analyze")) {
        return jsonResponse({
          project: "MedAgent",
          generated_at: "2026-12-01T12:00:00Z",
          input: {
            image_filename: "synthetic_chest_phantom.png",
            user_question: "What is pleural effusion?",
            retrieval_query: "What is pleural effusion?",
          },
          model_predictions: {
            predictions: preds,
            positive_labels: ["Atelectasis", "Cardiomegaly"],
            top_class: "Atelectasis",
            top_probability: 0.9,
          },
          explainability: {
            method: "Grad-CAM",
            target_layer: "model.features.denseblock4",
            target_class: "Atelectasis",
            class_index: 0,
            probability: 0.9,
            threshold: 0.5,
            heatmap_shape: [224, 224],
            heatmap_stats: { min: 0, max: 1, mean: 0.35 },
            overlay_base64: "iVBORw0KGgo=",
            hooks_cleaned: true,
            attribution_note: "Coarse gradient map, not a lesion segmentation mask.",
          },
          retrieved_evidence: [
            {
              rank: 1,
              similarity: 0.85,
              chunk_id: "c1",
              source_name: "pleural_effusion_medlineplus.txt",
              source_url: "https://medlineplus.gov/ency/article/000086.htm",
              chunk_index: 0,
              text: "Pleural effusion is fluid buildup around the lungs.",
            },
          ],
          generated_answer: {
            status: "ok",
            answer: "Pleural effusion is fluid buildup [S1].",
            citation_validation: { valid_ids: ["S1"], invalid_ids: [], all_identifiers_valid: true, has_citations: true },
            guardrails_triggered: [],
            model: "llama3.2:3b",
          },
          warnings: [],
          limitations: ["NOT a clinical diagnosis", "2 MedlinePlus docs only"],
          metadata: {
            model: { checkpoint: "best_model.pth", checkpoint_epoch: 1 },
            knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt", "pleural_effusion_medlineplus.txt"] },
          },
        });
      }
      return jsonResponse({}, 404);
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("API: Ready")).toBeInTheDocument();
    });

    // 1. Overview interactive pipeline stage click + 1-click synthetic phantom loader
    fireEvent.click(screen.getByRole("tab", { name: /Grad-CAM \/ Grad-CAM\+\+ Attribution/i }));
    expect(screen.getByRole("tabpanel")).toHaveTextContent(/second-order Grad-CAM\+\+/i);

    fireEvent.click(screen.getByRole("button", { name: /Load Interactive Demo Phantom/i }));
    await waitFor(() => {
      expect(screen.getByText("synthetic_chest_phantom.png")).toBeInTheDocument();
    });

    // 2. Display-only windowing / invert controls + Attribution Method selector
    fireEvent.click(screen.getByRole("button", { name: /Invert Grayscale/i }));
    expect(screen.getByRole("button", { name: /Inverted: On/i })).toBeInTheDocument();
    const methodSelect = screen.getByLabelText(/Attribution Method/i);
    fireEvent.change(methodSelect, { target: { value: "gradcam++" } });
    expect(methodSelect).toHaveValue("gradcam++");

    // 3. Run Integrated Analysis -> clicks [S1] inline citation pill to highlight passage
    fireEvent.click(screen.getByRole("button", { name: "Run Integrated Analysis" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Integrated Research Analysis Report" })).toBeInTheDocument();
    });
    const analyzeCalls = globalThis.fetch.mock.calls.filter(([u]) => String(u).endsWith("/analyze"));
    expect(analyzeCalls).toHaveLength(1);
    expect(analyzeCalls[0][1].body.get("explain_method")).toBe("gradcam++");

    const citeButtons = screen.getAllByRole("button", { name: "[S1]" });
    fireEvent.click(citeButtons[0]);
    expect(screen.getByRole("button", { name: /Clear Highlight \(\[S1\]\)/i })).toBeInTheDocument();

    // 4. Predictions search filter + cutoff simulator
    fireEvent.click(screen.getByRole("button", { name: /3\. 15-Class Scores/i }));
    fireEvent.click(screen.getByLabelText(/Cutoff Sensitivity Simulator/i));
    expect(screen.getByLabelText(/Simulated cutoff:/i)).toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText("Filter 15 labels..."), { target: { value: "Hernia" } });
    expect(within(screen.getByRole("table")).getAllByRole("row")).toHaveLength(2);

    // 5. Grad-CAM split-wipe, blend modes & Grad-CAM++ algorithm switcher
    fireEvent.click(screen.getByRole("button", { name: /4\. Grad-CAM Viewer/i }));
    fireEvent.click(screen.getByRole("button", { name: "Overlay Blend Slider" }));
    expect(screen.getByLabelText(/Heatmap Opacity/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Split Wipe Comparator" }));
    expect(screen.getByLabelText(/Wipe Position/i)).toBeInTheDocument();
  });

  it("switches to Grad-CAM++ inside GradCamPanel and posts chatQuestion to /chat", async () => {
    const preds = makeSamplePredictions();
    globalThis.fetch.mockImplementation((url, options) => {
      if (url.endsWith("/health")) {
        return jsonResponse({
          status: "ok",
          model_loaded: true,
          retriever_loaded: true,
          ollama: { reachable: true, version: "0.40.19", expected_model: "llama3.2:3b", model_available: true },
          disclaimer: "Research prototype only",
        });
      }
      if (url.endsWith("/model-info")) {
        return jsonResponse({
          model: { num_classes: 15, disease_classes: CLASSES_15, checkpoint: "best_model.pth", checkpoint_epoch: 1 },
          knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt", "pleural_effusion_medlineplus.txt"] },
          limitations: ["Prototype only", "2 MedlinePlus docs only"],
        });
      }
      if (url.endsWith("/analyze")) {
        return jsonResponse({
          project: "MedAgent",
          generated_at: "2026-12-01T12:00:00Z",
          input: { image_filename: "sample_xray.png", user_question: "", retrieval_query: "Atelectasis" },
          model_predictions: { predictions: preds, positive_labels: ["Atelectasis"], top_class: "Atelectasis", top_probability: 0.9 },
          explainability: {
            method: "Grad-CAM",
            target_layer: "model.features.denseblock4",
            target_class: "Atelectasis",
            class_index: 0,
            probability: 0.9,
            threshold: 0.5,
            heatmap_shape: [224, 224],
            heatmap_stats: { min: 0, max: 1, mean: 0.35 },
            overlay_base64: "iVBORw0KGgo=",
            hooks_cleaned: true,
            attribution_note: "Coarse gradient map",
          },
          retrieved_evidence: [],
          generated_answer: { status: "insufficient_evidence", answer: "Insufficient evidence.", citation_validation: {}, guardrails_triggered: [] },
          warnings: [],
          limitations: ["NOT a clinical diagnosis"],
          metadata: {
            model: { checkpoint: "best_model.pth", checkpoint_epoch: 1 },
            knowledge_base: { number_of_chunks: 11, documents: ["atelectasis_medlineplus.txt", "pleural_effusion_medlineplus.txt"] },
          },
        });
      }
      if (url.endsWith("/explain")) {
        expect(options.body.get("method")).toBe("gradcam++");
        return jsonResponse({
          method: "Grad-CAM++",
          target_layer: "model.features.denseblock4",
          target_class: "Atelectasis",
          class_index: 0,
          probability: 0.9,
          threshold: 0.5,
          heatmap_shape: [224, 224],
          heatmap_stats: { min: 0, max: 1, mean: 0.41 },
          overlay_base64: "iVBORw0KGgo=",
          hooks_cleaned: true,
          attribution_note: "Grad-CAM++ note",
        });
      }
      if (url.endsWith("/chat")) {
        const body = JSON.parse(options.body);
        expect(body).toEqual({ question: "What is atelectasis?", top_k: 4, temperature: 0.2 });
        return jsonResponse({
          status: "ok",
          answer: "Atelectasis is lung collapse [S1].",
          citation_validation: { valid_ids: ["S1"], invalid_ids: [], all_identifiers_valid: true, has_citations: true },
          retrieved_evidence: [],
        });
      }
      return jsonResponse({}, 404);
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("API: Ready")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /2\. Upload & Preview/i }));
    const input = document.getElementById("xray-upload-input");
    fireEvent.change(input, { target: { files: [makeFakePngFile("sample_xray.png")] } });
    await waitFor(() => expect(screen.getByText("sample_xray.png")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Run Integrated Analysis" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Integrated Research Analysis Report" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /4\. Grad-CAM Viewer/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Grad-CAM Feature Attribution \(Atelectasis\)/i })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Grad-CAM++" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Grad-CAM\+\+ Feature Attribution \(Atelectasis\)/i })).toBeInTheDocument();
    });

    const chatResult = await chatQuestion("What is atelectasis?", 4, 0.2, "http://127.0.0.1:8000");
    expect(chatResult.status).toBe("ok");
  });
});
