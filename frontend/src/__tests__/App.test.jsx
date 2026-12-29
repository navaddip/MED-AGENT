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

function setupDefaultHealthMocks(extraHandler = null) {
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
        model: {
          num_classes: 15,
          disease_classes: CLASSES_15,
          checkpoint: "best_model.pth",
          checkpoint_epoch: 1,
          normalization: { mean: [0.5], std: [0.5] },
        },
        knowledge_base: {
          number_of_chunks: 216,
          documents: ["collapsed_lung_nlm_topic.txt", "pleural_disorders_nlm_topic.txt"],
        },
        limitations: ["NOT a clinical diagnosis", "Educational research prototype only"],
      });
    }
    if (extraHandler) {
      return extraHandler(url, options);
    }
    return jsonResponse({}, 404);
  });
}

describe("MedAgent ChatGPT-Style Interface", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn());
    if (typeof Element !== "undefined" && !Element.prototype.scrollIntoView) {
      Element.prototype.scrollIntoView = vi.fn();
    }
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders visible safety banner and handles backend offline gracefully", async () => {
    globalThis.fetch.mockRejectedValue(new TypeError("Failed to fetch"));

    render(<App />);

    expect(screen.getByRole("region", { name: /Research prototype safety notice/i })).toHaveTextContent(
      /NOT a clinical diagnosis/i,
    );

    await waitFor(() => {
      expect(screen.getAllByText("API: Offline").length).toBeGreaterThanOrEqual(1);
    });
    expect(screen.getByRole("alert")).toHaveTextContent(/Backend API unreachable/i);
  });

  it("validates unsupported, empty, corrupt, and oversized uploads in composer and supports preview/remove", async () => {
    setupDefaultHealthMocks();
    render(<App />);
    await waitFor(() => expect(screen.getAllByText("API: Ready").length).toBeGreaterThanOrEqual(1));

    const input = document.getElementById("xray-upload-input");

    // 1. Unsupported extension
    fireEvent.change(input, {
      target: { files: [new File(["hello"], "report.pdf", { type: "application/pdf" })] },
    });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported file extension/i));

    // 2. Empty file
    fireEvent.change(input, {
      target: { files: [new File([], "empty.png", { type: "image/png" })] },
    });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/empty \(0 bytes\)/i));

    // 3. Corrupt PNG magic bytes
    fireEvent.change(input, {
      target: { files: [new File(["not_a_real_png"], "fake.png", { type: "image/png" })] },
    });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/Invalid image file bytes detected/i));

    // 4. Oversized > 15 MB
    fireEvent.change(input, { target: { files: [makeFakePngFile("huge.png", 16 * 1024 * 1024)] } });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/exceeds the 15 MB/i));

    // 5. Valid file stage, windowing, and Remove
    fireEvent.change(input, { target: { files: [makeFakePngFile("valid_xray.png")] } });
    await waitFor(() => expect(screen.getByText("valid_xray.png")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /Window \/ Invert/i }));
    fireEvent.click(screen.getByRole("button", { name: /Invert Grayscale/i }));
    expect(screen.getByRole("button", { name: /Inverted: On/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    expect(screen.queryByText("valid_xray.png")).not.toBeInTheDocument();
  });

  it("renders Ollama offline and zero-retrieval cleanly inside assistant chat card with separated panels", async () => {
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
          knowledge_base: { number_of_chunks: 216, documents: ["collapsed_lung_nlm_topic.txt"] },
          limitations: ["NOT a clinical diagnosis", "Educational research prototype only"],
        });
      }
      if (url.endsWith("/analyze")) {
        return jsonResponse({
          project: "MedAgent",
          generated_at: "2026-12-02T12:00:00Z",
          input: { image_filename: "sample_xray.png", user_question: "What causes pleural effusion?", retrieval_query: "What causes pleural effusion?" },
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
            answer: "Ollama service unreachable. Retrieved evidence passages remain available for inspection below.",
            citation_validation: { valid_ids: [], invalid_ids: [], all_identifiers_valid: true, has_citations: false },
            guardrails_triggered: ["llm_offline_fallback"],
            model: "llama3.2:3b",
          },
          warnings: ["Ollama offline fallback activated."],
          limitations: ["NOT a clinical diagnosis", "Educational research prototype only"],
          metadata: {
            model: { checkpoint: "best_model.pth", checkpoint_epoch: 1 },
            knowledge_base: { number_of_chunks: 216, documents: ["collapsed_lung_nlm_topic.txt"] },
          },
        });
      }
      return jsonResponse({}, 404);
    });

    render(<App />);
    await waitFor(() => expect(screen.getAllByText(/Ollama: Offline \(Fallback\)/i).length).toBeGreaterThanOrEqual(1));

    const input = document.getElementById("xray-upload-input");
    fireEvent.change(input, { target: { files: [makeFakePngFile("sample_xray.png")] } });
    await waitFor(() => expect(screen.getByText("sample_xray.png")).toBeInTheDocument());

    fireEvent.change(document.getElementById("chat-prompt-input"), {
      target: { value: "What causes pleural effusion?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Analyze & Send" }));

    await waitFor(() => {
      expect(screen.getByText("Status: llm_offline")).toBeInTheDocument();
    });
    expect(screen.getByText(/Ollama local generation is unavailable/i)).toBeInTheDocument();
    expect(screen.getByText(/Zero matching passages/i)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /15-Class Classifier Scores \(sample_xray\.png\)/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Grad-CAM Feature Attribution \(Atelectasis\)/i })).toBeInTheDocument();
    expect(screen.getByText(/Raw uncalibrated score:/i)).toBeInTheDocument();
  });

  it("handles HTTP 400 error alerts, Grad-CAM -> Grad-CAM++ toggle inside chat turn, and OOS /chat refusal", async () => {
    setupDefaultHealthMocks((url, options) => {
      if (url.endsWith("/predict")) {
        return jsonResponse({ detail: "Unable to decode uploaded image bytes.", error_type: "InvalidImageError" }, 400);
      }
      if (url.endsWith("/explain")) {
        const method = options.body.get("method");
        return jsonResponse({
          image_filename: "00000076_000.png",
          method: method === "gradcam++" ? "Grad-CAM++" : "Grad-CAM",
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
      if (url.endsWith("/chat")) {
        const parsed = JSON.parse(options.body);
        expect(parsed.question).toMatch(/metformin/i);
        return jsonResponse({
          status: "insufficient_evidence",
          query: parsed.question,
          answer: "The available retrieved evidence is insufficient to answer this question.",
          sources: {},
          citation_check: { valid_ids: [], invalid_ids: [], all_identifiers_valid: true, has_citations: false },
          guardrails_triggered: ["oos_confabulation_blocked"],
          model: "llama3.2:3b",
          warnings: [],
          limitations: ["Educational research prototype only"],
        });
      }
      return jsonResponse({}, 404);
    });

    render(<App />);
    await waitFor(() => expect(screen.getAllByText("API: Ready").length).toBeGreaterThanOrEqual(1));

    const input = document.getElementById("xray-upload-input");
    fireEvent.change(input, { target: { files: [makeFakePngFile("00000076_000.png")] } });
    await waitFor(() => expect(screen.getByText("00000076_000.png")).toBeInTheDocument());

    // Predict Only -> surfaces 400 alert
    fireEvent.change(screen.getByLabelText("Image workflow mode"), { target: { value: "predict" } });
    fireEvent.click(screen.getByRole("button", { name: "Predict Scores" }));
    await waitFor(() => {
      expect(screen.getAllByRole("alert").some((el) => /Unable to decode uploaded image bytes/i.test(el.textContent))).toBe(true);
    });

    // Re-attach same X-ray from session bar and run Grad-CAM Only -> toggle Grad-CAM++
    fireEvent.click(screen.getByRole("button", { name: /Re-attach 00000076_000\.png/i }));
    fireEvent.change(screen.getByLabelText("Image workflow mode"), { target: { value: "explain" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate Heatmap" }));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Grad-CAM Feature Attribution \(Effusion\)/i })).toBeInTheDocument();
    });
    expect(screen.getByText(/Verified Cleaned \(true\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Grad-CAM++" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Grad-CAM\+\+ Feature Attribution \(Effusion\)/i })).toBeInTheDocument();
    });

    // OOS /chat follow-up in same thread
    fireEvent.change(document.getElementById("chat-prompt-input"), {
      target: { value: "What is metformin dosage?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(screen.getByText("Status: insufficient_evidence")).toBeInTheDocument());
    expect(screen.getByText(/oos_confabulation_blocked/i)).toBeInTheDocument();
  });

  it("supports ChatGPT starter phantom card, citation highlight, cutoff simulator, Grad-CAM modes, scope modal & chat sessions", async () => {
    const preds = makeSamplePredictions().map((item, idx) =>
      idx === 0
        ? { ...item, score_type: "raw_uncalibrated_sigmoid", calibrated_probability: 0.24, calibrated_threshold: 0.16, calibrated_positive: true }
        : { ...item, score_type: "raw_uncalibrated_sigmoid", calibrated_probability: 0.05, calibrated_threshold: 0.14, calibrated_positive: false },
    );
    setupDefaultHealthMocks((url) => {
      if (url.endsWith("/analyze")) {
        return jsonResponse({
          project: "MedAgent",
          generated_at: "2026-12-02T12:00:00Z",
          input: {
            image_filename: "synthetic_chest_phantom.png",
            user_question: "What is pleural effusion and what are common symptoms?",
            retrieval_query: "What is pleural effusion and what are common symptoms?",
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
              source_name: "pleural_disorders_nlm_topic.txt",
              source_url: "https://medlineplus.gov/pleuraldisorders.html",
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
          limitations: ["NOT a clinical diagnosis", "Educational research prototype only"],
          metadata: {
            model: { checkpoint: "best_model.pth", checkpoint_epoch: 1 },
            knowledge_base: { number_of_chunks: 216, documents: ["collapsed_lung_nlm_topic.txt", "pleural_disorders_nlm_topic.txt"] },
          },
        });
      }
      if (url.endsWith("/chat")) {
        return jsonResponse({
          status: "ok",
          answer: "Atelectasis is lung collapse [S1].",
          sources: {},
          citation_check: { valid_ids: ["S1"], invalid_ids: [], all_identifiers_valid: true, has_citations: true },
          guardrails_triggered: [],
        });
      }
      return jsonResponse({}, 404);
    });

    render(<App />);
    await waitFor(() => expect(screen.getAllByText("API: Ready").length).toBeGreaterThanOrEqual(1));

    // 1. Open Architecture & Scope modal and inspect Stage 2
    fireEvent.click(screen.getByRole("button", { name: "Pipeline & 15-Label Scope" }));
    fireEvent.click(screen.getByRole("tab", { name: /Grad-CAM \/ Grad-CAM\+\+ Attribution/i }));
    expect(screen.getByRole("tabpanel")).toHaveTextContent(/second-order Grad-CAM\+\+/i);
    fireEvent.click(screen.getByRole("button", { name: "Close" }));

    // 2. One-click ChatGPT starter prompt: Analyze Demo Chest X-Ray Phantom
    fireEvent.click(screen.getByRole("button", { name: /Analyze Demo Chest X-Ray Phantom/i }));

    await waitFor(() => {
      expect(screen.getAllByText(/Pleural effusion is fluid buildup/i).length).toBeGreaterThanOrEqual(2);
    });

    // 3. Inline [S1] citation pill highlights source passage
    const citeButtons = screen.getAllByRole("button", { name: "[S1]" });
    fireEvent.click(citeButtons[0]);
    expect(screen.getAllByRole("button", { name: /Clear Highlight \(\[S1\]\)/i }).length).toBeGreaterThanOrEqual(1);

    // 4. Embedded 15-Class Predictions cutoff simulator + search filter + raw/calibrated column separation
    expect(screen.getByText("Raw Score (Uncalibrated)")).toBeInTheDocument();
    expect(screen.getByText("Calibrated (Val Platt)")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText(/Cutoff Sensitivity Simulator/i));
    expect(screen.getByLabelText(/Simulated cutoff:/i)).toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText("Filter 15 labels..."), { target: { value: "Hernia" } });
    expect(within(screen.getByRole("table")).getAllByRole("row")).toHaveLength(2);

    // 5. Embedded Grad-CAM Overlay Blend & Split Wipe modes
    fireEvent.click(screen.getByRole("button", { name: "Overlay Blend Slider" }));
    expect(screen.getByLabelText(/Heatmap Opacity/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Split Wipe Comparator" }));
    expect(screen.getByLabelText(/Wipe Position/i)).toBeInTheDocument();

    // 6. Start a New Case Chat thread cleanly
    fireEvent.click(screen.getByRole("button", { name: /\+ New Case Chat/i }));
    expect(screen.getByRole("heading", { name: "MedAgent Assistant" })).toBeInTheDocument();

    const chatRes = await chatQuestion("What is atelectasis?", 4, 0.2, "http://127.0.0.1:8000");
    expect(chatRes.status).toBe("ok");
  });
});
