# Oxford-IIIT Pets Classification with ResNet50 (TensorFlow)

This project demonstrates a **GPU-safe transfer learning pipeline** for **fine-grained image classification** using **ResNet50** on the **Oxford-IIIT Pets** dataset.
The implementation is optimized for **low-VRAM GPUs** and focuses on **robust data handling, reproducibility, and explainability**.

---

## Project Overview

- Dataset: Oxford-IIIT Pets (37 classes)
- Task: Multi-class image classification
- Model: ResNet50 (ImageNet pretrained)
- Framework: TensorFlow / Keras
- Training Strategy: Transfer Learning + Fine-Tuning
- Input Size: 160x160
- Batch Size: 8
- Output Model: best_model.h5

---

## Key Features

- TFDS-based automatic dataset loading
- Robust handling of corrupted JPEG images
- GPU memory–safe configuration
- Mixed precision training
- Two-stage training strategy
- Detailed evaluation outputs
- Grad-CAM compatible for explainability

---

## Folder Structure

ResNet/
├── keras_ileri/
│   ├── resnet.py
│   ├── grad_cam.py
│   └── outputs/
│       ├── best_model.h5
│       ├── training_curves.png
│       ├── training_curves_acc.png
│       ├── confusion_matrix.png
│       └── classification_report.txt
└── README.md

---

## How to Run

1. Install dependencies:
```bash
pip install tensorflow tensorflow-datasets numpy matplotlib scikit-learn
```

2. Train the model:
```bash
python resnet.py
```

3. Run Grad-CAM (optional):
```bash
python grad_cam.py --model_path outputs/best_model.h5 --image_path path/to/image.jpg
```

---

## Training Strategy

Stage 1:
- Backbone frozen
- Learning rate: 1e-4

Stage 2:
- Fine-tuning enabled
- BatchNorm layers frozen
- Learning rate: 1e-5

---

## Results

- ~84–86% test accuracy on 37-class classification
- Errors mostly between visually similar breeds
- Balanced macro and weighted F1-scores

---

## Design Decisions

- 160x160 input resolution for low-VRAM GPUs
- Batch size = 8 for memory stability
- Mixed precision to reduce VRAM usage
- BatchNorm freezing during fine-tuning
- TFDS for reproducibility

---

## Explainability

Grad-CAM visualizations highlight image regions influencing predictions.

---

## Hardware & Environment

- Windows + VS Code
- Low-VRAM GPU friendly (e.g., RTX 3050 Ti)
- TensorFlow 2.10 compatible

---

## Requirements

- TensorFlow 2.10
- TensorFlow Datasets
- NumPy
- Matplotlib
- scikit-learn

---

## Notes

Suitable for computer vision portfolios and applied deep learning demos.
