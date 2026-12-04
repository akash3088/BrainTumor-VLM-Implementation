# BrainTumor-VLM
## Vision–Language Model Based Brain MRI Analysis for Automated Tumor Detection and Clinical Report Generation

BrainTumor-VLM is an AI-based brain MRI analysis application that integrates deep-learning models, explainable AI and vision–language model-assisted report generation.

The system is designed to analyze supported brain MRI studies through a web-based application. It combines tumor classification using a Swin Transformer, tumor segmentation using a unified U-Net model, Grad-CAM-based visual explanations and clinical-style report generation using MedGemma 1.5 4B.

The project is developed as an academic research prototype to demonstrate the integration of multiple AI components into a unified brain MRI analysis workflow.

---

## 1. Project Overview

BrainTumor-VLM provides an integrated workflow for:

- Brain MRI study upload and preprocessing.
- Dataset and MRI modality handling.
- Three-class brain tumor classification.
- Tumor segmentation and visualization.
- Tumor-related spatial measurements.
- Grad-CAM-based model explainability.
- Vision–language-model-assisted clinical report generation.
- Viewing and retrieving analysis results and reports.

The application supports three tumor categories:

1. Glioma
2. Meningioma
3. Pituitary

The system combines image-analysis outputs and language-model capabilities to present analysis findings in a structured, readable format.

## 2. Datasets

The project uses the following MRI datasets:

| Dataset | Purpose |
|---|---|
| BraTS – Glioma | Glioma MRI data for model development and segmentation |
| BraTS – Meningioma | Meningioma MRI data for model development and segmentation |
| PIT (ds006248) | Pituitary MRI data |

Dataset-specific preprocessing is used to prepare MRI images and masks for the corresponding model pipelines.

**Note:** The datasets are not included in this Git repository. Users must obtain them from their respective official sources and follow their applicable access conditions and licenses.

## 3. Technologies Used

### Programming Language
- Python

### Deep Learning and Image Processing
- PyTorch
- Torchvision
- timm
- NumPy
- OpenCV

### Deep Learning Architectures
- Swin Transformer Tiny
- U-Net

### Explainable AI
- Grad-CAM

### Vision–Language Model
- MedGemma 1.5 4B

### Web Application
- Flask
- HTML
- CSS
- JavaScript

### Development Environment
- Visual Studio Code
- Python virtual environment
- CUDA-enabled GPU when available

## 4. System Architecture and Workflow

The application follows a multi-stage brain MRI analysis workflow.

1. **Data Collection:** Supported brain MRI studies are provided to the application.
2. **MRI Preprocessing:** The uploaded MRI data are prepared according to the dataset and modality.
3. **Tumor Segmentation:** The unified U-Net model generates tumor segmentation masks for supported inputs.
4. **Tumor Detection and Classification:** The Swin Transformer predicts Glioma, Meningioma or Pituitary.
5. **Explainability:** Grad-CAM generates heatmaps and overlays to visualize regions influencing the classification prediction.
6. **Vision–Language Analysis:** MedGemma 1.5 4B is used with the available analysis evidence for clinical-style text generation.
7. **Clinical-Style Report Generation:** The application presents the generated report for review.

### High-Level Model Workflow

```text
              Brain MRI Study
                     |
                     v
              MRI Preprocessing
                     |
          +----------+----------+
          |                     |
          v                     v
    Swin Transformer       Unified U-Net
     Classification        Segmentation
          |                     |
          v                     v
    Tumor Category         Tumor Mask
    and Confidence         and Measurements
          |                     |
          +----------+----------+
                     |
                     v
               Grad-CAM
             Explainability
                     |
                     v
             Analysis Evidence
                     |
                     v
              MedGemma 1.5 4B
                     |
                     v
          Clinical-Style Report
                     |
                     v
              Web Application
```

The classification and segmentation components use their respective preprocessing configurations and input dimensions.

## 5. Deep Learning Models

### 5.1 Swin Transformer Classification

The classification component uses the Swin Transformer Tiny architecture.

Model configuration:

| Parameter | Configuration |
|---|---|
| Architecture | Swin Transformer Tiny |
| Model name | `swin_tiny_patch4_window7_224` |
| Input channels | 4 |
| Input image size | 224 × 224 |
| Number of classes | 3 |
| Classification framework | PyTorch |
| Model library | timm |

The classifier produces class probabilities for Glioma, Meningioma and Pituitary.

For patient-level prediction, the system processes individual MRI slices, averages their class probabilities and selects the class with the highest average probability.

### 5.2 Unified U-Net Segmentation

The project uses a unified U-Net-based segmentation model trained using the supported Glioma and Meningioma segmentation datasets, with a PIT-specific preprocessing path in the analysis workflow.

The segmentation component generates tumor masks that support:

- Tumor-region visualization.
- Spatial analysis.
- Tumor-related measurements.
- Mask-guided explainability visualization.

The segmentation pipeline uses its own MRI preprocessing configuration.

### 5.3 Grad-CAM Explainability

Grad-CAM is integrated with the Swin Transformer classifier to provide visual explanations of classification predictions.

The implementation generates:

- Raw Grad-CAM heatmaps.
- MRI heatmap overlays.
- Tumor-focused visualizations guided by the corresponding U-Net segmentation mask, when available.

The raw Grad-CAM visualization is retained. The mask-guided visualization is an additional explanatory view and is not a replacement for the actual segmentation mask.

### 5.4 Vision–Language Report Generation

MedGemma 1.5 4B is used in the report-generation stage.

The application prepares analysis evidence from the available model outputs and uses the vision–language model to support the generation of clinical-style textual reports.

The generated content is intended for academic demonstration and decision-support research, not as a confirmed medical diagnosis.

## 6. Application Features

- Web-based MRI study submission.
- MRI dataset and modality handling.
- Automated tumor classification.
- Tumor segmentation and mask visualization.
- Tumor-related measurements.
- Grad-CAM heatmap and overlay generation.
- Mask-guided tumor-focused visualization.
- MedGemma-assisted clinical-style report generation.
- Analysis result viewing and retrieval.
- Report viewing and download functionality.

## 7. Internal API Endpoints

The Flask backend exposes internal application endpoints used for communication between the frontend and backend.

| Endpoint | Purpose |
|---|---|
| `/api/analysis/status` | Retrieves analysis status |
| `/api/analysis/<study_id>` | Retrieves analysis information for a study |
| `/api/analysis/output` | Retrieves analysis output |
| `/api/analysis/report?study_id=<study_id>` | Provides report-related API functionality |

These are internal application APIs. They are not external third-party API services.

## 8. Hardware Requirements

The development environment used:

- Intel Core i7 13th Generation processor.
- NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB graphics memory.
- 16 GB system RAM.
- Windows operating system.

A CUDA-compatible GPU is useful for deep-learning inference. The Swin inference service can also select CPU execution when CUDA is unavailable.

Actual memory and storage requirements depend on the datasets, model checkpoints and MRI study sizes.

## 9. Software Requirements

- Python
- PyTorch
- Torchvision
- timm
- NumPy
- OpenCV
- Flask
- HTML, CSS and JavaScript

The exact package versions should be taken from the repository's `requirements.txt`.

## 10. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### Step 2: Open the Project Directory

```bash
cd BrainTumor-VLM-Implementation
```

### Step 3: Create a Virtual Environment

```bash
python -m venv env
```

### Step 4: Activate the Environment

For Windows PowerShell:

```powershell
.\env\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

Install the PyTorch version appropriate for your system and CUDA configuration if it is not already covered by the project requirements.

### Step 6: Configure Project Resources

Before running the application, ensure that the required model checkpoints, supported MRI data and other configured resources are available in their expected project locations.

The model checkpoints and MRI datasets may require separate downloads and setup.

### Step 7: Run the Application

From the project root directory:

```bash
python -m backend.app
```

Open the local application address displayed by Flask in your browser.

**Important:** Run the application from the project root directory so that the backend modules and configured resource paths resolve correctly.

## 11. Repository Structure

The repository contains the backend, frontend, model integration, configuration and supporting project files.

The exact directory structure and resource locations should be inspected in the repository itself. Dataset files and trained checkpoints may be maintained separately because of their size.

## 12. Results and Evaluation

The project evaluates the classification, segmentation, explainability and report-generation components as separate stages.

Classification performance is evaluated using the Swin Transformer classification results and confusion matrix.

Segmentation is evaluated using the corresponding segmentation masks and segmentation metrics.

Grad-CAM outputs are examined through generated heatmaps and overlays.

The generated clinical-style reports are reviewed as application outputs.

Only verified experimental results from the corresponding evaluation records should be used when reporting numerical performance.

## 13. Limitations

- The application is an academic research prototype and is not a clinically validated diagnostic system.
- Model performance depends on the quality and characteristics of the input MRI data.
- Dataset-specific preprocessing is required for supported MRI inputs.
- Grad-CAM visualizations represent model activation-based explanations and should not be interpreted as definitive clinical reasoning.
- Segmentation masks and measurements require appropriate interpretation.
- AI-generated clinical-style reports may contain omissions or inaccuracies and must be reviewed by qualified professionals.
- The system should not be used as a replacement for professional radiological interpretation or medical diagnosis.

## 14. Future Scope

Potential future improvements include:

- Evaluation using additional independent MRI datasets.
- Further improvement of tumor classification and segmentation.
- More comprehensive segmentation evaluation.
- Improved robustness across MRI scanners and acquisition protocols.
- Structured clinical evaluation of generated reports.
- Improved explainability and report-grounding methods.
- Additional privacy and security measures for deployment.
- Further usability improvements to the web application.

## 15. Disclaimer

BrainTumor-VLM is developed for academic, educational and research purposes.

It is not intended to replace radiologists, medical professionals or established clinical diagnostic procedures. All model predictions, segmentation outputs, visual explanations and generated reports require appropriate professional review before any clinical interpretation.

## 16. Project Information

**Project Title:** Vision–Language Model Based Brain MRI Analysis for Automated Tumor Detection and Clinical Report Generation

**Project Type:** Major Project

**Department:** Computer Science and Engineering

**Institution:** S. G. Balekundri Institute of Technology, Belagavi

**Academic Year:** 2026–2027

**Repository:** (https://github.com/akash3088/BrainTumor-VLM-Implementation)

---

**Developed as an academic major project.**