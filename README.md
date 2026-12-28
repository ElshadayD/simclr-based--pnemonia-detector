# SimCLR-Based Pneumonia Detection from Chest X-Ray Images

A self-supervised learning approach for chest X-ray classification using **SimCLR and ResNet-50**. This project explores how contrastive pretraining can be adapted to medical image classification, specifically distinguishing between normal and pneumonia chest X-ray images.

The trained model is deployed through a web application that supports single-image and batch inference, Grad-CAM visual explanations, and result reporting.

## Application Preview

![Application Demo](simclr_screenshot.png)

## Overview

The project investigates the use of SimCLR (Simple Framework for Contrastive Learning of Visual Representations) for medical image classification. A ResNet-50 encoder pretrained using SimCLR is adapted to chest X-ray images and evaluated through linear evaluation and fine-tuning experiments.

The repository includes:

- A **React + Vite frontend** for uploading and analyzing chest X-ray images.
- A **FastAPI backend** for model inference and Grad-CAM generation.
- Training and evaluation notebooks comparing different experimental settings.
- A Docker configuration for deploying the application in a single container.

## Features

### 1. Pneumonia Classification
- Classifies chest X-ray images into two categories: Normal and Pneumonia.
- Displays predicted probabilities for both classes.
- Supports individual and batch image analysis.

### 2. Grad-CAM Explainability
- Generates class activation heatmaps for Normal and Pneumonia predictions.
- Overlays heatmaps on the original chest X-ray.
- Allows users to inspect image regions that influence the model's predictions.

### 3. Test-Time Augmentation (TTA)
- Supports optional horizontal-flip augmentation.
- Averages predictions from the original and mirrored images to produce the final probabilities.

### 4. Interactive Image Viewer
- Adjust heatmap opacity.
- Zoom into images.
- Adjust brightness and contrast.
- Invert image colors.
- Compare original images and heatmaps side by side.

### 5. Batch Analysis
- Upload and analyze multiple chest X-ray images.
- Track results within the current session.
- Review predictions for individual images.

### 6. Result Management
- Adjust the pneumonia classification threshold.
- Display an uncertainty warning for predictions close to the threshold.
- Add notes to individual cases.
- Export session results as CSV.
- Generate printable reports for selected images.

## Model Architecture

The classification model consists of a SimCLR-pretrained ResNet-50 backbone and a linear classification head.

| Component | Configuration |
|---|---|
| Self-supervised learning | SimCLR |
| Backbone | ResNet-50 |
| Input resolution | 224 × 224 |
| Stem | 3 × 3 convolution, stride 1 |
| Max pooling | Removed |
| Feature dimension | 2048 |
| Classification head | Linear (2048 → 2) |
| Output classes | Normal, Pneumonia |
| Explainability | Grad-CAM |
| Model checkpoint | `linear_eval_simclr_cxr.pt` |

### Model Weights

The trained checkpoint is hosted on Hugging Face:

**[Elshaday/SimCLR_medical_image_classification](https://huggingface.co/Elshaday/SimCLR_medical_image_classification)**

The backend downloads the checkpoint automatically when the application starts for the first time.

### Preprocessing

Input chest X-ray images undergo the following preprocessing:

1. Image loading.
2. Resizing to 224 × 224 pixels.
3. ImageNet normalization.
4. Conversion into tensors for model inference.

### Grad-CAM

Grad-CAM is generated from the activations of the ResNet-50 `layer4` block. It provides visual explanations by highlighting regions that contribute to the selected class prediction.

## Project Structure

```text
.
├── backend/
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts
│
├── SIMCLR_Linear_Evaluation_Using_Medical_Data_With_Data_Balancing.ipynb
├── SIMCLR_Linear_Evaluation_Using_Medical_Data_Without_Class_Balancing.ipynb
├── SIMCLR_Linear_Evaluation_Using_Non_Medical_Data.ipynb
├── SIMCLR_Fine_Tuning_Using_Medical_Data_With_Class_Balancing.ipynb
├── SIMCLR_Fine_Tuning_Using_Medical_Data_Without_Class_Balancing.ipynb
│
├── Finetuning Simclr using a medical vs non medical dataset.pptx.pdf
├── Dockerfile
├── demo.png
└── README.md
```

## Application Preview

![Application Demo](demo.png)

## Getting Started

### Prerequisites

- Python 3.11 or later
- Node.js 20 or later
- npm
- Optional: CUDA-compatible GPU

The application can also run on CPU, although inference may be slower.

### 1. Clone the Repository

```bash
git clone https://github.com/ElshadayD/simclr-based--pnemonia-detector.git
cd simclr-based--pnemonia-detector
```

### 2. Start the Backend

```bash
cd backend

pip install -r requirements.txt

uvicorn main:app --reload
```

The backend will be available at:

```text
http://localhost:8000
```

### 3. Start the Frontend

Open another terminal:

```bash
cd frontend

npm install

npm run dev
```

Open the application at:

```text
http://localhost:5173
```

The Vite development server automatically proxies API requests to the FastAPI backend.

## Run with Docker

The repository includes a multi-stage Dockerfile that builds the frontend and serves it through the backend.

Build the image:

```bash
docker build -t cxr .
```

Run the container:

```bash
docker run -p 7860:7860 cxr
```

Open:

```text
http://localhost:7860
```

## API Reference

### Health Check

**GET `/api/health`**

Checks whether the model is loaded and ready for inference.

Example response:

```json
{
  "ready": true,
  "device": "cpu"
}
```

### Image Prediction

**POST `/api/predict`**

Accepts a chest X-ray image and returns classification probabilities and optional Grad-CAM visualizations.

**Form parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `file` | File | Required | PNG or JPEG chest X-ray image (maximum 10 MB) |
| `tta` | Boolean | `false` | Enables horizontal-flip test-time augmentation |
| `cam` | Boolean | `true` | Enables Grad-CAM generation |

Example response:

```json
{
  "normal": 0.12,
  "pneumonia": 0.88,
  "cams": {
    "normal": "data:image/png;base64,...",
    "pneumonia": "data:image/png;base64,..."
  }
}
```

## Research Experiments

The repository contains five notebooks documenting the experiments conducted during model development.

| Notebook | Experiment |
|---|---|
| `SIMCLR_Linear_Evaluation_Using_Medical_Data_With_Data_Balancing.ipynb` | Linear evaluation with class balancing |
| `SIMCLR_Linear_Evaluation_Using_Medical_Data_Without_Class_Balancing.ipynb` | Linear evaluation without class balancing |
| `SIMCLR_Linear_Evaluation_Using_Non_Medical_Data.ipynb` | Linear evaluation using non-medical pretraining data |
| `SIMCLR_Fine_Tuning_Using_Medical_Data_With_Class_Balancing.ipynb` | Fine-tuning with class balancing |
| `SIMCLR_Fine_Tuning_Using_Medical_Data_Without_Class_Balancing.ipynb` | Fine-tuning without class balancing |

These experiments investigate how pretraining data, class distribution, and adaptation strategies influence pneumonia classification performance.

Additional supporting material is available in:

`Finetuning Simclr using a medical vs non medical dataset.pptx.pdf`

## Limitations and Disclaimer

**This project is a research prototype, not a clinically validated medical device.**

- Predictions may be incorrect.
- The model should not be used for diagnosis, patient triage, or treatment decisions.
- Performance may vary across hospitals, imaging devices, populations, and acquisition conditions.
- Grad-CAM visualizations indicate model activation patterns and should not be interpreted as clinically validated explanations.
- The application currently does not include authentication or rate limiting. Appropriate security controls are required before public deployment, particularly when handling real patient images.

## Acknowledgments

- [SimCLR](https://arxiv.org/abs/2002.05709) by Ting Chen and colleagues for the self-supervised contrastive learning framework.
- [Hugging Face](https://huggingface.co/) for model hosting and distribution.

## Author

**Elshaday Desalegn Asfaw**

AI Researcher | Machine Learning | Deep Learning | NLP | Computer Vision

- GitHub: [@ElshadayD](https://github.com/ElshadayD)
- Model: [SimCLR Medical Image Classification](https://huggingface.co/Elshaday/SimCLR_medical_image_classification)

---

*This project was developed to explore the application of self-supervised representation learning to medical image classification.*
