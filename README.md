# MedAgent — Explainable AI-Powered Medical Imaging & Clinical Knowledge Assistant

<p align="center">
  <strong>Bridging Medical Image Analysis, Explainable AI, and Evidence-Grounded Medical Knowledge Retrieval</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Project-Research%20Prototype-blueviolet" />
  <img src="https://img.shields.io/badge/Python-3.x-blue" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-red" />
  <img src="https://img.shields.io/badge/Computer%20Vision-DenseNet121-green" />
  <img src="https://img.shields.io/badge/RAG-FastEmbed-orange" />
  <img src="https://img.shields.io/badge/LLM-Llama%203.2-blue" />
  <img src="https://img.shields.io/badge/Status-Development-yellow" />
</p>

---

## 1. Project Overview

**MedAgent** is an AI-powered medical imaging research prototype that integrates deep learning, explainable artificial intelligence (XAI), medical knowledge retrieval, and large language models into a unified pipeline.

The system is designed to analyze chest X-ray images, identify patterns associated with multiple thoracic conditions, generate visual explanations of model predictions, retrieve relevant medical information, and produce responses grounded in retrieved evidence.

Instead of treating medical image classification as an isolated task, MedAgent combines multiple AI capabilities into a single workflow.

### Core capabilities

- **Multi-label Chest X-ray Classification:** Uses a DenseNet121-based deep learning model to predict 15 classes from chest radiographs.
- **Explainable AI:** Uses Grad-CAM and Grad-CAM++ to visualize image regions that influence model predictions.
- **Medical Knowledge Retrieval:** Uses FastEmbed embeddings and cosine similarity to retrieve relevant medical information.
- **Retrieval-Augmented Generation (RAG):** Uses a locally hosted Llama 3.2 model to generate answers using retrieved medical evidence.
- **Integrated AI Pipeline:** Connects image classification, visual explanation, knowledge retrieval, and language generation.

### Project vision

The long-term vision is to develop an explainable, evidence-grounded medical AI assistant that helps users understand model outputs and explore relevant medical knowledge.

MedAgent is a research and educational prototype. It is not a replacement for radiologists, physicians, clinical diagnosis, or professional medical judgment.

---

## 2. Problem Statement

Medical imaging workflows involve interpreting complex visual patterns and connecting those findings with medical knowledge.

Traditional image classification systems often provide only a predicted label or probability score. Although useful, these outputs may not explain what influenced the prediction or provide supporting medical context.

Several challenges motivate MedAgent:

1. **Limited interpretability:** Deep learning models can produce predictions without explaining which image regions influenced them.
2. **Multi-label complexity:** A single chest X-ray may contain multiple findings simultaneously.
3. **Class imbalance:** Some medical conditions occur much less frequently than others in the training dataset.
4. **Disconnected information:** Image classification and medical knowledge resources are often separate systems.
5. **Unverified generated answers:** Language models may generate plausible but unsupported medical statements.
6. **Reproducibility and trust:** Model outputs need measurable evaluation, traceable evidence, and transparent limitations.

MedAgent explores an integrated approach to address these engineering and research challenges.

---

## 3. Proposed Solution

MedAgent follows a hybrid AI architecture combining specialized machine learning components with a locally hosted language model.

The proposed workflow is:

1. The user provides a chest X-ray image.
2. A trained DenseNet121 model processes the image.
3. The classifier generates probabilities for 15 output classes.
4. Disease-specific thresholds are applied to produce binary predictions.
5. Grad-CAM generates a visual explanation for a selected prediction.
6. A medical knowledge retrieval system searches relevant documents.
7. Retrieved evidence is passed to the LLM.
8. Llama 3.2 generates an evidence-grounded response.
9. The system collects predictions, visual explanations, references, and generated text into an integrated report.

### High-level architecture

```mermaid
flowchart TD
    A[Chest X-ray Image] --> B[Image Preprocessing]
    B --> C[DenseNet121 Classifier]

    C --> D[15 Disease Probabilities]
    D --> E[Threshold-Based Predictions]

    C --> F[Grad-CAM / Grad-CAM++]
    F --> G[Visual Explanation]

    H[Medical Knowledge Documents] --> I[Text Extraction]
    I --> J[Text Cleaning and Chunking]
    J --> K[FastEmbed Embeddings]
    K --> L[Vector Index]

    M[User Question] --> N[Query Embedding]
    N --> O[Cosine Similarity Retrieval]
    L --> O

    O --> P[Relevant Medical Evidence]
    E --> Q[Integrated Context]
    G --> Q
    P --> Q

    Q --> R[Llama 3.2 via Ollama]
    R --> S[Evidence-Grounded Response]

    S --> T[Integrated MedAgent Report]
```

---

## 4. Technology Stack

The project uses a combination of deep learning, computer vision, numerical computing, information retrieval, and generative AI technologies.

| Technology | Purpose | Why it is used |
|---|---|---|
| Python | Core development | Provides the machine learning and AI ecosystem |
| PyTorch | Deep learning framework | Flexible model training and GPU acceleration |
| Torchvision | Computer vision models | Provides DenseNet121 and image transformations |
| DenseNet121 | Image classification | Reuses learned visual features through dense connections |
| NumPy | Numerical operations | Handles embeddings, matrices, and probability arrays |
| Pandas | Dataset processing | Handles metadata, labels, and evaluation results |
| Scikit-learn | Evaluation and preprocessing | Supports multi-label metrics, splitting, and classification analysis |
| Matplotlib | Visualization | Produces training curves, evaluation plots, and explainability visualizations |
| OpenCV / PIL | Image processing | Supports image loading and visual processing |
| Grad-CAM | Explainability | Highlights influential regions in an input image |
| Grad-CAM++ | Advanced explainability | Provides an alternative gradient-based localization method |
| FastEmbed | Text embeddings | Converts medical documents and questions into numerical vectors |
| BAAI/bge-small-en-v1.5 | Embedding model | Provides compact semantic representations for retrieval |
| NumPy cosine similarity | Retrieval | Performs brute-force similarity search over stored embeddings |
| Ollama | Local LLM serving | Runs language models locally |
| Llama 3.2 3B | Text generation | Generates responses using retrieved evidence |
| JSON / JSONL / CSV | Data persistence | Stores metadata, configurations, chunks, and evaluation outputs |
| Jupyter Notebook | Experimentation | Organizes experiments into reproducible development stages |

### Development hardware

The current development environment includes:

- Operating system: Windows
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU
- PyTorch: 2.13.0+cu130
- CUDA availability: Enabled and verified
- LLM runtime: Ollama
- Local LLM: `llama3.2:3b`

The project has been developed with GPU acceleration for model inference and training where supported.

---

## 5. Dataset — NIH ChestX-ray14

MedAgent uses the **NIH ChestX-ray14 dataset**, a publicly available chest radiograph dataset released by the National Institutes of Health.

The dataset contains chest X-ray images associated with 14 thoracic disease labels and a normal category.

### Dataset characteristics

- Chest radiograph images.
- Multi-label annotations.
- Patient-level metadata.
- Patient age and sex information.
- View-position information.
- Image dimensions and pixel-spacing metadata.
- Multiple findings can be associated with a single image.

### Classification labels

The current model supports 15 output classes:

| No. | Class |
|---:|---|
| 1 | Atelectasis |
| 2 | Cardiomegaly |
| 3 | Consolidation |
| 4 | Edema |
| 5 | Effusion |
| 6 | Emphysema |
| 7 | Fibrosis |
| 8 | Hernia |
| 9 | Infiltration |
| 10 | Mass |
| 11 | No Finding |
| 12 | Nodule |
| 13 | Pleural Thickening |
| 14 | Pneumonia |
| 15 | Pneumothorax |

### Important dataset consideration

The dataset annotations are derived from radiology-report labels and should not automatically be interpreted as independently confirmed clinical diagnoses.

The model is trained to predict dataset-associated labels, not to establish a patient's clinical condition.

### Data preparation

The preprocessing workflow includes:

1. Loading the cleaned metadata.
2. Inspecting missing values and duplicate records.
3. Analyzing disease distribution.
4. Encoding multiple findings into binary labels.
5. Creating patient-wise train, validation, and test splits.
6. Applying image transformations.
7. Addressing class imbalance.

### Patient-wise data splitting

The project uses patient-level grouping during dataset splitting.

This is important because multiple images may belong to the same patient. Allowing images from one patient to appear in both training and testing could produce data leakage.

The intended split structure is:

- Training dataset
- Validation dataset
- Test dataset

The generated metadata files are:

```text
data/processed/
├── clean_metadata.csv
├── train_metadata.csv
├── validation_metadata.csv
├── test_metadata.csv
├── disease_classes.json
└── dataset_config.json
```

The original image dataset is maintained separately from the processed metadata.

---

## 6. Deep Learning Model — DenseNet121

### Why DenseNet121?

MedAgent uses DenseNet121 as the primary chest X-ray classification architecture.

DenseNet121 is a convolutional neural network in which feature maps are passed between layers through dense connections.

These connections allow later layers to reuse features extracted by earlier layers.

Benefits relevant to this project include:

- Feature reuse.
- Improved gradient propagation.
- Parameter efficiency relative to some alternative architectures.
- Availability of pretrained ImageNet weights.
- Compatibility with transfer learning.

### Model architecture

The classification model uses:

- DenseNet121 feature extraction.
- Grayscale chest X-ray input.
- A modified input convolution to accommodate the image channel configuration.
- A classification head producing 15 output logits.

The final architecture is configured for multi-label prediction.

### Multi-label classification

Unlike single-label classification, multi-label classification allows multiple findings to be predicted for one image.

The model produces:

\[
z = [z_1,z_2,\ldots,z_{15}]
\]

Each output is transformed into a probability using the sigmoid function:

\[
P(y_i=1)=\frac{1}{1+e^{-z_i}}
\]

This produces an independent probability for each disease class.

### Loss function

The training pipeline uses Binary Cross-Entropy with Logits Loss:

\[
L_{\text{BCE}} =
-\frac{1}{N}
\sum_{i=1}^{N}
\left[
y_i\log(\sigma(z_i))+
(1-y_i)\log(1-\sigma(z_i))
\right]
\]

Class imbalance is addressed using positive-class weighting through `pos_weight`.

### Training configuration

The implemented training pipeline includes:

- Transfer learning.
- AdamW optimizer.
- BCEWithLogitsLoss.
- Class imbalance handling.
- ReduceLROnPlateau learning-rate scheduler.
- Mixed-precision training where supported.
- Early stopping.
- Model checkpointing.
- Training and validation history tracking.

The training configuration and results are saved for reproducibility.

### Training artifacts

```text
models/
├── checkpoints/
│   └── best_model.pth
└── final_densenet121.pth

outputs/
├── training_history.csv
└── training_config.json
```

### Current training observation

The best validation AUROC observed during the training experiment was approximately:

**0.817**

Early stopping occurred after epoch 6 in the recorded training run.

This is an experiment-specific result, not a claim of clinical performance.

---

## 7. Model Evaluation

The evaluation pipeline uses a held-out test dataset to measure model performance.

### Evaluation metrics

| Metric | Meaning |
|---|---|
| AUROC | Measures discrimination between positive and negative labels |
| Precision | Fraction of positive predictions that match positive labels |
| Recall | Fraction of positive labels detected by the model |
| F1-score | Harmonic mean of precision and recall |
| Confusion Matrix | Shows true positives, false positives, true negatives, and false negatives |
| Per-class AUROC | Measures discrimination separately for each disease |

### Threshold optimization

The model generates continuous probabilities. Binary predictions require a decision threshold.

A single threshold of 0.5 may not be appropriate for every disease because the classes have different distributions and prevalence.

MedAgent implements disease-specific threshold optimization using validation data.

The optimized thresholds are saved in:

```text
outputs/evaluation/optimal_thresholds.json
```

The same thresholds are then used for test evaluation.

**Important:** Thresholds must not be optimized using the held-out test labels.

### Recorded evaluation results

The following values were obtained during the completed Notebook 4 evaluation:

| Metric | Default threshold | Optimized thresholds |
|---|---:|---:|
| Precision | 0.148761 | 0.221912 |
| Recall | 0.771396 | 0.435516 |
| F1-score | 0.213820 | 0.285267 |
| AUROC | 0.798972 | 0.798972 |

These are recorded results from the existing evaluation experiment. They should be independently reproduced and checked before being treated as final reported results.

### Interpretation

The threshold optimization experiment increased precision and F1-score while reducing recall.

AUROC remained unchanged because threshold changes affect binary decisions rather than the underlying probability ranking.

This illustrates the trade-off between precision and recall in multi-label medical image classification.

### Evaluation outputs

```text
outputs/
└── evaluation/
    ├── optimal_thresholds.json
    ├── optimal_thresholds.csv
    ├── threshold_report.csv
    └── error_analysis.csv
```

Additional evaluation visualizations include:

- Per-class AUROC plots.
- Multi-label confusion matrices.
- Classification reports.
- Prediction confidence analysis.
- Error analysis.

---

## 8. Explainable AI — Grad-CAM and Grad-CAM++

A major component of MedAgent is model explainability.

Deep learning predictions can be difficult to interpret. Grad-CAM provides a visual representation of image regions associated with a selected model output.

### Grad-CAM

Gradient-weighted Class Activation Mapping uses gradients flowing into a convolutional feature layer to calculate a weighted combination of feature maps.

The resulting heatmap highlights regions that influence the selected class score.

Conceptually:

\[
L_{\text{Grad-CAM}}^c =
ReLU\left(
\sum_k \alpha_k^c A^k
\right)
\]

Where:

- \(A^k\) represents a feature map.
- \(\alpha_k^c\) represents the gradient-derived importance weight.
- \(c\) represents the selected class.

### Grad-CAM implementation

The project uses the DenseNet121 feature extraction layer:

```python
model.features.denseblock4
```

The implementation includes:

1. Forward hooks.
2. Gradient hooks.
3. Feature-map extraction.
4. Gradient-weighted activation calculation.
5. Heatmap normalization.
6. Heatmap resizing.
7. Image overlay generation.

### Grad-CAM++

Grad-CAM++ is also implemented to compare alternative gradient-based explanations.

The project includes visual comparisons of:

- Original chest X-ray.
- Grad-CAM heatmap.
- Grad-CAM overlay.
- Grad-CAM++ heatmap.
- Grad-CAM++ overlay.

### Error-based explainability analysis

The project also explores Grad-CAM outputs for:

- True positives.
- True negatives.
- False positives.
- False negatives.

This helps investigate how the model behaves across different prediction outcomes.

### Explainability outputs

```text
outputs/
└── explainability/
```

The notebook generates heatmaps, overlays, quantitative summaries, and visualization plots.

**Research limitation:** Grad-CAM highlights model-sensitive regions. It does not prove that a region contains a disease, provide a medically validated segmentation mask, or establish causal reasoning.

---

## 9. Medical Knowledge Retrieval — RAG

MedAgent incorporates a medical knowledge retrieval system to connect image-analysis outputs with relevant medical information.

The retrieval system uses semantic embeddings and cosine similarity.

### Why RAG?

A language model may generate unsupported or inaccurate information if it answers medical questions using only its internal parameters.

Retrieval-Augmented Generation provides relevant external context to the language model before response generation.

The retrieval pipeline allows generated answers to be associated with retrieved source material.

### Knowledge base preparation

The implemented document-processing pipeline supports:

- PDF documents.
- TXT documents.
- Markdown documents.
- Text extraction.
- Text cleaning.
- Document metadata.
- Text chunking.
- Chunk identifiers.
- Persistent document storage.

### Document chunking

Documents are split into smaller overlapping text segments.

Current chunking configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 1200 characters |
| Chunk overlap | 200 characters |

Overlapping chunks help preserve context across document boundaries.

### Embedding model

The project uses:

`BAAI/bge-small-en-v1.5`

The embedding model transforms text into numerical vectors.

For example:

```text
Medical document
      |
      v
FastEmbed
      |
      v
Numerical embedding
      |
      v
Stored vector index
```

### Vector storage

The project currently uses NumPy arrays and JSON metadata instead of a dedicated vector database.

Stored artifacts:

```text
knowledge_base/
├── raw_docs/
├── processed/
│   ├── documents.json
│   └── chunks/
│       └── medical_chunks.jsonl
└── vector_index/
    ├── medical_embeddings.npy
    ├── medical_chunk_metadata.json
    └── index_config.json
```

### Similarity search

The retrieval pipeline converts a user question into an embedding and compares it with stored document embeddings.

Cosine similarity is calculated as:

\[
\operatorname{similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

The system ranks documents based on similarity and returns the most relevant chunks.

### Current knowledge-base status

The initial retrieval pipeline was tested using two MedlinePlus starter references:

- Atelectasis.
- Pleural effusion.

These documents demonstrate the ingestion, chunking, embedding, and retrieval workflow.

They are not a comprehensive medical knowledge base.

Additional authoritative medical references must be incorporated before broader medical knowledge questions can be evaluated reliably.

---

## 10. RAG Answer Generation — Local LLM

The next component converts retrieved evidence into natural-language responses.

### LLM selection

The current implementation uses:

**Llama 3.2 3B Instruct through Ollama**

The model is hosted locally.

### Why Ollama?

Ollama provides a convenient local model-serving interface.

Advantages for this prototype include:

- Local inference.
- HTTP API integration.
- No requirement to send prompts to a hosted LLM API.
- Reproducible local model selection.
- Easy integration with Python.

### Generation pipeline

```mermaid
flowchart TD
    A[User Question] --> B[Query Embedding]
    B --> C[Similarity Search]
    C --> D[Top Retrieved Chunks]
    D --> E[Evidence Formatting]
    E --> F[LLM Prompt]
    F --> G[Llama 3.2 via Ollama]
    G --> H[Generated Answer]
    H --> I[Citation ID Validation]
    I --> J[Response with Sources]
```

### Grounded generation

The generation implementation includes:

- A system prompt emphasizing evidence-based responses.
- Retrieved document context.
- Source identifiers.
- Citation references such as `[S1]`.
- Instructions to avoid unsupported claims.
- A fallback for insufficient retrieved evidence.

### Citation validation

The notebook checks whether generated citation identifiers correspond to retrieved source identifiers.

This helps identify invalid citation references.

However, a citation identifier being valid does not prove that the cited document actually supports the associated statement.

Manual grounding review is therefore required.

### RAG evaluation artifacts

```text
outputs/
└── rag_generation/
    ├── rag_evaluation_results.json
    ├── rag_evaluation_summary.csv
    ├── manual_grounding_review.csv
    ├── citation_consistency.png
    └── generation_config.json
```

---

## 11. Integrated MedAgent Pipeline

The integrated notebook connects the previously developed components into one execution workflow.

### Notebook 8 — Integrated Pipeline

The pipeline performs:

1. Model checkpoint loading.
2. Disease class and threshold loading.
3. DenseNet121 reconstruction.
4. Chest X-ray preprocessing.
5. Image inference.
6. Multi-label prediction.
7. Grad-CAM generation.
8. Medical evidence retrieval.
9. Ollama-based answer generation.
10. Integrated report generation.

### Integrated workflow

```mermaid
flowchart TD
    A[Input Chest X-ray] --> B[Preprocessing]
    B --> C[DenseNet121]
    C --> D[Predicted Probabilities]
    D --> E[Threshold Application]

    C --> F[Grad-CAM]
    F --> G[Heatmap Overlay]

    H[User Question] --> I[FastEmbed]
    I --> J[Cosine Similarity]
    J --> K[Medical Evidence]

    E --> L[Integrated Results]
    G --> L
    K --> M[Llama 3.2]
    L --> M

    M --> N[Grounded Response]
    N --> O[Integrated Report]
```

### Integrated output files

```text
outputs/
└── integrated_medagent/
    ├── disease_predictions.csv
    ├── gradcam_overlay.png
    ├── gradcam_heatmap.npy
    └── integrated_report.json
```

These outputs preserve important results from an individual integrated pipeline execution.

The current notebook is the research prototype's main integration layer. It has not yet been converted into a production application.

---

## 12. Notebook Development Progress

The project has been developed in a modular, notebook-based workflow.

| Notebook | Title | Status |
|---|---|---|
| 01 | Data Exploration | Completed |
| 02 | Data Preprocessing | Completed |
| 03 | Model Training | Completed |
| 04 | Model Evaluation | Completed |
| 05 | Grad-CAM Explainability | Completed |
| 06 | Medical Knowledge RAG | Completed |
| 07 | RAG Answer Generation | Completed |
| 08 | Integrated MedAgent Pipeline | Completed |
| 09 | Independent Validation and Reliability Testing | In progress |
| 10 | FastAPI Backend | Planned |
| 11 | React Frontend | Planned |
| 12 | System Integration and Deployment | Planned |

### Notebook 01 — Data Exploration

Implemented:

- Dataset verification.
- Metadata loading.
- Missing-value analysis.
- Duplicate analysis.
- Disease distribution.
- Disease combinations.
- Single-label versus multi-label analysis.
- Demographic analysis.
- Image-resolution analysis.
- Bounding-box inspection.

Output:

```text
data/processed/clean_metadata.csv
```

### Notebook 02 — Data Preprocessing

Implemented:

- Multi-label encoding.
- Disease class configuration.
- Patient-wise data splitting.
- Image lookup.
- Image transformations.
- Custom PyTorch Dataset.
- Class imbalance handling.
- DataLoaders.

### Notebook 03 — Model Training

Implemented:

- DenseNet121 transfer learning.
- Modified grayscale input.
- Multi-label classifier.
- Weighted loss.
- AdamW optimization.
- Learning-rate scheduling.
- Mixed precision.
- Early stopping.
- Checkpoint saving.

### Notebook 04 — Model Evaluation

Implemented:

- Test-set inference.
- Probability calculation.
- AUROC.
- Precision, recall, and F1-score.
- Per-class evaluation.
- Confusion matrices.
- Threshold optimization.
- Error analysis.

### Notebook 05 — Explainability

Implemented:

- Basic Grad-CAM.
- Disease-specific Grad-CAM.
- TP/TN/FP/FN analysis.
- Grad-CAM statistics.
- Grad-CAM++.
- Visual comparisons.

### Notebook 06 — Medical Knowledge RAG

Implemented:

- Document ingestion.
- Text extraction.
- Text cleaning.
- Chunk creation.
- FastEmbed embeddings.
- NumPy vector storage.
- Cosine similarity retrieval.
- Retrieval testing.

### Notebook 07 — RAG Answer Generation

Implemented:

- Ollama integration.
- Llama 3.2 3B.
- Evidence-based prompting.
- Source identifiers.
- Citation ID validation.
- RAG evaluation outputs.
- Manual grounding review.

### Notebook 08 — Integrated Pipeline

Implemented:

- Model loading.
- Image prediction.
- Grad-CAM.
- Knowledge retrieval.
- LLM answer generation.
- Integrated report generation.

---

## 13. Project Directory Structure

The following represents the main project structure and the artifacts generated during development.

```text
MED-AGENT/
│
├── data/
│   ├── raw/
│   │   └── images/
│   │
│   └── processed/
│       ├── clean_metadata.csv
│       ├── train_metadata.csv
│       ├── validation_metadata.csv
│       ├── test_metadata.csv
│       ├── disease_classes.json
│       └── dataset_config.json
│
├── knowledge_base/
│   ├── raw_docs/
│   │   ├── atelectasis_medlineplus.txt
│   │   └── pleural_effusion_medlineplus.txt
│   │
│   ├── processed/
│   │   ├── documents.json
│   │   └── chunks/
│   │       └── medical_chunks.jsonl
│   │
│   └── vector_index/
│       ├── medical_embeddings.npy
│       ├── medical_chunk_metadata.json
│       └── index_config.json
│
├── models/
│   ├── checkpoints/
│   │   └── best_model.pth
│   └── final_densenet121.pth
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_model_evaluation.ipynb
│   ├── 05_gradcam_explainability.ipynb
│   ├── 06_medical_knowledge_rag.ipynb
│   ├── 07_rag_answer_generation.ipynb
│   └── 08_integrated_medagent_pipeline.ipynb
│
├── outputs/
│   ├── evaluation/
│   │   ├── optimal_thresholds.json
│   │   ├── optimal_thresholds.csv
│   │   └── error_analysis.csv
│   │
│   ├── rag/
│   │   └── manual_relevance_review.csv
│   │
│   ├── rag_generation/
│   │   ├── rag_evaluation_results.json
│   │   ├── rag_evaluation_summary.csv
│   │   ├── manual_grounding_review.csv
│   │   └── generation_config.json
│   │
│   ├── integrated_medagent/
│   │   ├── disease_predictions.csv
│   │   ├── gradcam_overlay.png
│   │   ├── gradcam_heatmap.npy
│   │   └── integrated_report.json
│   │
│   ├── training_history.csv
│   └── training_config.json
│
├── .gitignore
└── README.md
```

Additional output visualizations and intermediate artifacts may exist in the corresponding directories.

The original dataset, trained weights, and large generated files should be managed separately from Git where appropriate.

---

## 14. Installation and Setup

### Prerequisites

Install the following before running MedAgent:

- Python 3.x.
- Git.
- NVIDIA GPU drivers if using CUDA acceleration.
- CUDA-compatible PyTorch build.
- Jupyter Notebook or JupyterLab.
- Ollama.

### Clone the repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd MED-AGENT
```

### Create a virtual environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

Install the packages used by the current notebook implementation:

```powershell
python -m pip install --upgrade pip

python -m pip install `
    numpy `
    pandas `
    matplotlib `
    scikit-learn `
    pillow `
    opencv-python `
    fastembed `
    requests `
    jupyter `
    ipykernel
```

Install the appropriate PyTorch and Torchvision versions for your hardware from the official installation selector:

https://pytorch.org/get-started/locally/

Do not overwrite a working CUDA-enabled PyTorch installation with a CPU-only wheel.

### Register the Jupyter kernel

```powershell
python -m ipykernel install --user --name medagent --display-name "MedAgent Environment"
```

Launch Jupyter:

```powershell
jupyter notebook
```

Select the `MedAgent Environment` kernel.

### Verify GPU availability

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

Expected GPU configuration in the current development environment:

```text
PyTorch: 2.13.0+cu130
CUDA available: True
GPU: NVIDIA GeForce RTX 4050 Laptop GPU
```

The exact output depends on the installed environment.

---

## 15. Running the Project

### Step 1 — Prepare the dataset

Download and configure the NIH ChestX-ray14 dataset according to its access and usage terms.

Place the original images in the expected image directory:

```text
data/raw/images/
```

Ensure that the metadata files correspond to the image dataset.

### Step 2 — Execute the notebooks

Run the notebooks in numerical order:

```text
01_data_exploration.ipynb
02_data_preprocessing.ipynb
03_model_training.ipynb
04_model_evaluation.ipynb
05_gradcam_explainability.ipynb
06_medical_knowledge_rag.ipynb
07_rag_answer_generation.ipynb
08_integrated_medagent_pipeline.ipynb
```

Each notebook depends on artifacts generated by earlier notebooks.

### Step 3 — Start Ollama

Install Ollama:

https://ollama.com/

Download the Llama 3.2 model:

```powershell
ollama pull llama3.2:3b
```

Start the Ollama service if it is not already running.

Verify the model:

```powershell
ollama list
```

Test the local API:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

### Step 4 — Run the integrated pipeline

Open:

```text
notebooks/08_integrated_medagent_pipeline.ipynb
```

Configure a valid chest X-ray image path in the test-image cell.

Run the notebook cells in order.

The pipeline should generate classification predictions, an explainability overlay, retrieved medical evidence, an LLM response, and an integrated report.

---

## 16. Validation and Reliability Testing

A completed pipeline is not necessarily a validated system.

The current development phase includes independent testing of the integrated system.

### Validation objectives

**1. Environment validation**

- Verify required model files.
- Verify disease classes.
- Verify thresholds.
- Verify embedding index.
- Verify CUDA availability.
- Verify Ollama connectivity.

**2. Image prediction validation**

- Use the held-out test metadata.
- Confirm image availability.
- Reconstruct the trained architecture.
- Verify preprocessing consistency.
- Run batched GPU inference.
- Compare results with Notebook 4.

**3. Classification validation**

- Calculate per-class AUROC.
- Calculate precision and recall.
- Calculate F1-score.
- Analyze confusion matrices.
- Inspect false-positive and false-negative cases.

**4. Explainability validation**

- Check heatmap dimensions.
- Check overlay alignment.
- Check for invalid numerical values.
- Compare Grad-CAM and Grad-CAM++.
- Inspect explanations across different prediction outcomes.

**5. Retrieval validation**

- Check retrieved document relevance.
- Evaluate top-k retrieval.
- Review manual relevance annotations.
- Inspect missing or irrelevant evidence.

**6. Generation validation**

- Check citation identifiers.
- Review factual grounding.
- Identify unsupported statements.
- Test insufficient-evidence handling.
- Inspect response consistency.

**7. Integrated reliability validation**

- Test multiple images.
- Record inference latency.
- Record generation latency.
- Identify failed pipeline stages.
- Verify report completeness.

### Validation status

The initial environment and file-integrity checks have passed in the current development environment.

The complete independent test-set validation and broader reliability evaluation are still in progress.

---

## 17. Current Development Status

### Completed

- [x] Dataset exploration.
- [x] Data cleaning and preprocessing.
- [x] Multi-label disease encoding.
- [x] Patient-wise train/validation/test splitting.
- [x] DenseNet121 model development.
- [x] GPU-enabled model training.
- [x] Class imbalance handling.
- [x] Model evaluation.
- [x] Disease-specific threshold optimization.
- [x] Grad-CAM implementation.
- [x] Grad-CAM++ implementation.
- [x] Explainability analysis.
- [x] Medical document ingestion.
- [x] Medical document chunking.
- [x] FastEmbed embedding generation.
- [x] NumPy-based vector retrieval.
- [x] Cosine similarity search.
- [x] Ollama integration.
- [x] Llama 3.2 3B integration.
- [x] Evidence-grounded generation workflow.
- [x] Citation identifier validation.
- [x] Integrated MedAgent notebook.
- [x] Initial environment validation.

### In progress

- [ ] Independent test-set validation.
- [ ] Broader classification error analysis.
- [ ] Grad-CAM reliability assessment.
- [ ] Medical retrieval relevance evaluation.
- [ ] RAG factual-grounding evaluation.
- [ ] Multi-image end-to-end testing.
- [ ] Performance and latency benchmarking.

### Planned

- [ ] Expand the medical knowledge base.
- [ ] Improve retrieval ranking.
- [ ] Add automated RAG evaluation.
- [ ] Modularize notebook code into reusable Python modules.
- [ ] Build a FastAPI backend.
- [ ] Develop a React frontend.
- [ ] Implement image upload and result visualization.
- [ ] Integrate backend and frontend.
- [ ] Add automated unit and integration tests.
- [ ] Containerize the application with Docker.
- [ ] Prepare deployment configuration.
- [ ] Create technical documentation.
- [ ] Prepare research experiments and final report.

---

## 18. Future Development Roadmap

### Phase 1 — Validation and Research Reliability

Priority: High

- Complete independent evaluation.
- Validate reproducibility.
- Improve medical knowledge coverage.
- Establish retrieval-quality metrics.
- Analyze model failure cases.
- Benchmark GPU and CPU performance.

### Phase 2 — Backend Engineering

Priority: High

Develop a FastAPI application with endpoints such as:

| Endpoint | Responsibility |
|---|---|
| `GET /health` | Check API health |
| `POST /predict` | Upload and classify a chest X-ray |
| `POST /explain` | Generate Grad-CAM explanation |
| `POST /retrieve` | Retrieve relevant medical documents |
| `POST /ask` | Generate an evidence-grounded response |
| `POST /analyze` | Execute the integrated workflow |

These are planned API interfaces, not currently implemented endpoints.

### Phase 3 — Frontend Development

Priority: High

Build a React interface with:

- Image upload.
- Image preview.
- Prediction dashboard.
- Disease probability display.
- Grad-CAM heatmap visualization.
- Medical evidence panel.
- Source citations.
- AI-generated explanation.
- Analysis history.
- Downloadable reports.

### Phase 4 — System Integration

- Connect React with FastAPI.
- Connect the inference engine with the backend.
- Integrate Ollama.
- Handle loading and error states.
- Add input validation.
- Implement logging.
- Add automated tests.

### Phase 5 — Deployment and Optimization

- Dockerize the application.
- Configure model and document storage.
- Optimize inference performance.
- Add resource monitoring.
- Document deployment.
- Evaluate privacy and security requirements.

### Phase 6 — Research Extensions

Potential research directions include:

- Comparison of DenseNet121 with other CNN architectures.
- Comparison with Vision Transformers.
- Improved class imbalance strategies.
- Calibration of predicted probabilities.
- Quantitative explainability evaluation.
- Comparison of Grad-CAM and Grad-CAM++.
- Improved medical semantic retrieval.
- RAG grounding evaluation.
- Uncertainty-aware predictions.
- Multimodal medical reasoning.
- Robustness and distribution-shift testing.

These are research directions, not claims of completed functionality.

---

## 19. Limitations and Responsible AI

MedAgent is currently a research prototype.

Its predictions and generated responses must not be used as medical diagnoses or treatment recommendations.

### Current limitations

1. The classifier is trained on a specific public chest X-ray dataset.
2. Dataset labels may contain reporting and annotation noise.
3. Class imbalance affects model performance.
4. Performance may vary across hospitals, imaging equipment, and patient populations.
5. Grad-CAM is not a clinical localization or segmentation method.
6. The initial medical knowledge base is limited.
7. Retrieval relevance does not guarantee factual correctness.
8. Citation-ID validation does not guarantee that a source supports a statement.
9. The language model may produce inaccurate or incomplete answers.
10. Clinical validation, external validation, and regulatory review have not been completed.

### Responsible use

- Do not use the system to diagnose patients.
- Do not use its outputs to make treatment decisions.
- Do not interpret heatmaps as confirmed disease locations.
- Verify medical information with qualified professionals.
- Preserve data privacy.
- Use properly authorized datasets and medical documents.
- Clearly communicate model uncertainty and limitations.

---

## 20. Reproducibility and Experiment Tracking

Reproducibility is an important part of MedAgent.

The project preserves:

- Dataset metadata.
- Disease class ordering.
- Training configuration.
- Model checkpoints.
- Training history.
- Evaluation thresholds.
- Evaluation reports.
- RAG embeddings.
- Chunk metadata.
- Generation configuration.
- Integrated pipeline outputs.

For reproducible experiments, maintain the same:

- Model architecture.
- Image preprocessing.
- Dataset split.
- Class ordering.
- Threshold configuration.
- Embedding model.
- Retrieval configuration.
- LLM model version.

Record any changes between experiments instead of silently replacing previous results.

---

## 21. Dataset and Knowledge Sources

### Chest X-ray dataset

**NIH ChestX-ray14**

Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*, CVPR 2017.

- Paper: https://arxiv.org/abs/1705.02315
- NIH dataset information: https://nihcc.app.box.com/v/ChestXray-Nihcc

Follow the dataset's official access and usage conditions.

### Medical knowledge starter references

The initial knowledge base uses MedlinePlus reference pages:

- Atelectasis: https://medlineplus.gov/ency/article/000065.htm
- Pleural effusion: https://medlineplus.gov/ency/article/000086.htm

These are starter sources used to demonstrate the RAG pipeline. They do not represent comprehensive coverage of the 15 classification categories.

### Model and framework documentation

- PyTorch: https://pytorch.org/
- Torchvision: https://pytorch.org/vision/
- FastEmbed: https://github.com/qdrant/fastembed
- Ollama: https://ollama.com/
- Meta Llama: https://www.llama.com/
- Scikit-learn: https://scikit-learn.org/
- NIH ChestX-ray14: https://arxiv.org/abs/1705.02315

Check the applicable licenses and terms for each model, library, dataset, and document source before redistribution or deployment.

---

## 22. Contribution Guidelines

Contributions and research suggestions are welcome.

A suggested workflow:

1. Fork the repository.
2. Create a feature branch.
3. Implement the change.
4. Add or update tests.
5. Document the changes.
6. Submit a pull request.

For model-related contributions, include:

- Dataset and split details.
- Model configuration.
- Training settings.
- Evaluation metrics.
- Comparison with existing results.
- Known limitations.

Do not commit private medical data, credentials, large untracked datasets, or sensitive information.

---

## 23. License

A repository license has not yet been specified.

Before choosing one, review the licenses and usage restrictions of the underlying dataset, pretrained models, libraries, and medical documents.

A project-level license should be added only after those considerations are addressed.

---

## 24. Acknowledgements

MedAgent builds upon the work of the open-source machine learning, computer vision, information retrieval, and generative AI communities.

Acknowledgements go to:

- National Institutes of Health for the ChestX-ray14 dataset.
- PyTorch and Torchvision contributors.
- The FastEmbed and BGE model contributors.
- Ollama and Meta Llama contributors.
- MedlinePlus for the initial medical reference materials.

---

## 25. Final Project Summary

**MedAgent** explores how deep learning, explainability, semantic retrieval, and generative AI can be combined into an integrated medical imaging research system.

The project progresses through a complete experimental workflow:

**Data → Preprocessing → Deep Learning → Evaluation → Explainability → Medical RAG → LLM Generation → Integrated Pipeline**

The current implementation has completed eight development notebooks and established an integrated prototype.

The next major milestone is independent validation, followed by backend development, frontend engineering, and system deployment.

### Project vision

> Building AI systems that do more than produce predictions — systems that make their outputs easier to inspect, connect them with relevant evidence, and communicate their limitations clearly.

---

<p align="center">
  <strong>MedAgent — Explainable. Evidence-Grounded. Research-Driven.</strong>
</p>