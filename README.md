# Lung Cancer Type Classification from Chest CT Scans
### CN7023 – Artificial Intelligence & Machine Vision
**University of East London | MSc Computer Science**
**Student: Ranjeet Kumar Mahato**

---

## Project Overview

This project classifies lung cancer types from Chest CT scan images using
Transfer Learning with ResNet50. It identifies four categories:

| Class | Description |
|-------|-------------|
| Adenocarcinoma | Most common lung cancer type (~40% of cases) |
| Large Cell Carcinoma | Fast-growing, aggressive type |
| Squamous Cell Carcinoma | Linked to smoking, starts in airways |
| Normal | Healthy lung CT scan |

---

## Project Structure

```
lung_cancer_project/
├── config/
│   └── config.py           # All hyperparameters and paths
├── data/
│   ├── __init__.py
│   └── dataloader.py       # Dataset loading and augmentation
├── models/
│   ├── __init__.py
│   ├── resnet50_model.py   # ResNet50 transfer learning architecture
│   └── callbacks.py        # Training callbacks (EarlyStopping etc.)
├── training/
│   ├── __init__.py
│   └── trainer.py          # Training loop logic
├── evaluation/
│   ├── __init__.py
│   ├── evaluator.py        # Metrics, confusion matrix, classification report
│   └── visualiser.py       # All plotting functions
├── utils/
│   ├── __init__.py
│   └── helpers.py          # Shared utility functions
├── outputs/
│   ├── plots/              # Saved figures (auto-generated)
│   ├── logs/               # Training logs (auto-generated)
│   └── checkpoints/        # Saved model weights (auto-generated)
├── train.py                # ENTRY POINT: run training
├── evaluate.py             # ENTRY POINT: run evaluation on test set
├── predict.py              # ENTRY POINT: predict a single image
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Quick Start

### 1. Clone / open in VS Code
```bash
cd lung_cancer_project
code .
```

### 2. Create and activate virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
- Go to: https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images
- Download and extract into: `data/raw/`
- Your structure should look like:
```
data/raw/
├── train/
│   ├── adenocarcinoma/
│   ├── large.cell.carcinoma/
│   ├── normal/
│   └── squamous.cell.carcinoma/
├── valid/
└── test/
```

### 5. Train the model
```bash
python train.py
```

### 6. Evaluate on test set
```bash
python evaluate.py
```

### 7. Predict a single image
```bash
python predict.py --image path/to/your/ct_scan.jpg
```

---

## Results

After training, all outputs are saved to `outputs/`:
- `outputs/plots/`       — training curves, confusion matrix, sample images
- `outputs/checkpoints/` — best model weights (`best_model.keras`)
- `outputs/logs/`        — training history CSV

---

## Extending for Dissertation

This structure is designed to be extended:
- Add new models in `models/` (e.g. `densenet_model.py`, `vgg16_model.py`)
- Add Grad-CAM explainability in `evaluation/gradcam.py`
- Add a Flask web interface in a new `app/` folder
- Add experiment configs in `config/` (one `.py` per experiment)
