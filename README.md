Overview

This project explores self-supervised learning (SimCLR) for medical image classification. A ResNet-50 encoder pretrained with SimCLR is adapted for chest X-ray pneumonia detection, then exposed through a small web app that supports single/batch inference and visual explanations.

The repository includes:

- A web workstation (React + Vite) for uploading X-rays, running inference, and inspecting results.
- A FastAPI backend that loads the trained model and returns predictions + Grad-CAM heatmaps.
- Training/evaluation notebooks comparing linear evaluation and fine-tuning on medical data, with and without class balancing.
- A Dockerfile for running the full app as a single container.

Features

- Pneumonia classification – predicts normal vs. pneumonia probabilities for a chest X-ray.
- Grad-CAM explanations – generates class activation heatmaps (for normal/pneumonia) overlaid on the input image.
- Test-time augmentation (TTA) – optional mirrored (horizontal-flip) inference averaged with the original prediction.
- Interactive viewer – adjust heatmap opacity, zoom, brightness, contrast, inversion, and side-by-side comparison.
- Batch workflow – queue multiple images, analyze them in one run, and track session history.
- Threshold control – adjustable pneumonia decision threshold, with an "uncertain" warning near the threshold.
- Export & reporting – export session results to CSV and print a report for the selected image.
- Notes per image – attach free-text notes to a case during a session.

How it works

- Backbone: ResNet-50 (adapted for 224×224 CXR input: 3×3 stride-1 stem, no max pooling, identity FC).
- Head: Linear classifier (2048 -> 2) on top of the SimCLR-trained backbone.
- Checkpoint: linear_eval_simclr_cxr.pt loaded from Hugging Face at runtime
(Elshaday/SimCLR_medical_image_classification).
- Preprocessing: resize to 224×224, ImageNet normalization.
- Explainability: Grad-CAM computed from layer4 activations for the selected class.

Project structure

.
├── backend/
│   ├── main.py                 # FastAPI app: /api/health, /api/predict, static serving
│   └── requirements.txt
├── frontend/
│   ├── src/                    # React + TypeScript workstation UI
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts          # Dev proxy: /api -> http://localhost:8000
├── SIMCLR_Linear_Evaluation_Using_Medical_Data_With_Data_Balancing.ipynb
├── SIMCLR_Linear_Evaluation_Using_Medical_Data_Without_Class_Balancing.ipynb
├── SIMCLR_Linear_Evaluation_Using_Non_Medical_Data.ipynb
├── SIMCLR_Fine_Tuning_Using_Medical_Data_With_Class_Balancing.ipynb
├── SIMCLR_Fine_Tuning_Using_Medical_Data_Without_Class_Balancing.ipynb
├── Finetuning Simclr using a medical vs non medical dataset.pptx.pdf
├── Dockerfile                  # Multi-stage build (frontend + backend)
├── demo.png
└── README.md

Getting started

Prerequisites

- Python 3.11+ (recommended)
- Node.js 20+ (for the frontend)
- (Optional) CUDA-capable GPU; runs on CPU as well

Run locally (development)

1. Start the backend (downloads the model checkpoint from Hugging Face on first run):

cd backend
pip install -r requirements.txt
uvicorn main:app --reload

The API will be available at http://localhost:8000.

2. Start the frontend (in a separate terminal):

cd frontend
npm install
npm run dev

Open http://localhost:5173. The Vite dev server proxies /api requests to the backend.

Run with Docker

Build and run the full app (frontend built and served by the backend):

docker build -t cxr .
docker run -p 7860:7860 cxr

Then open http://localhost:7860.

API

GET /api/health

Checks that the model can be loaded.

Response (200):

{ "ready": true, "device": "cpu" }

POST /api/predict

Runs pneumonia classification on an uploaded image.

Form fields:

- file (required): PNG/JPEG chest X-ray image (max 10 MB)
- tta (optional, default false): enable mirrored test-time augmentation
- cam (optional, default true): return Grad-CAM heatmaps

Response (200):

{
  "normal": 0.12,
  "pneumonia": 0.88,
  "cams": {
    "normal": "data:image/png;base64,...",
    "pneumonia": "data:image/png;base64,..."
  }
}

Notebooks

The notebooks document the SimCLR-based experiments behind the detector:

- SIMCLR_Linear_Evaluation_Using_Medical_Data_With_Data_Balancing.ipynb
- SIMCLR_Linear_Evaluation_Using_Medical_Data_Without_Class_Balancing.ipynb
- SIMCLR_Linear_Evaluation_Using_Non_Medical_Data.ipynb
- SIMCLR_Fine_Tuning_Using_Medical_Data_With_Class_Balancing.ipynb
- SIMCLR_Fine_Tuning_Using_Medical_Data_Without_Class_Balancing.ipynb

Supporting material: Finetuning Simclr using a medical vs non medical dataset.pptx.pdf.

Limitations & disclaimer

- This is a research demo, not a medical device.
- Predictions may be wrong and should not be used for diagnosis, triage, or treatment decisions.
- Performance depends on the training data, class balance, and domain shift; real-world clinical images may differ significantly.
- The demo app has no authentication or rate limiting. Add appropriate access controls before exposing it publicly, especially with real images.

Acknowledgments

- SimCLR (Chen et al.) for the self-supervised learning framework that inspired the approach.
- Model weights hosted on Hugging Face.
