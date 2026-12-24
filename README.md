# AI Medical Handwriting Recognition

A computer vision learning project that classifies images of handwritten medicine names into known categories. It uses a CNN and a desktop interface for image and video input.

This is a **closed-set image classifier**, not full prescription OCR or a clinical decision system. Predictions must never be used to prescribe, dispense or verify medication.

## Features

- 128 × 128 RGB image preprocessing and CNN training using TensorFlow/Keras.
- Training-time rotation, shifting, shearing and zoom augmentation.
- Single-image prediction with class confidence.
- Image/video prediction interface with top-three candidate labels and CSV logging.

## Run locally

```bash
git clone https://github.com/abhishek1kr/AI_medical_handwriting_Recognition.git
cd AI_medical_handwriting_Recognition
python -m venv .venv
```

Activate the environment: Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`.

```bash
python -m pip install tensorflow pandas numpy opencv-python pillow
```

Tkinter must be available in the Python installation. The prediction scripts expect `doctor_handwriting_model.keras` and `Training/training_labels.csv` in the repository layout.

- `python result.py` — Single-image prediction GUI.
- `python live_camera_dedection.py` — Image/video prediction interface.
- `python index.py` — Train and evaluate a CNN using the dataset layout below.

## Dataset layout

```text
Training/training_words/       Training/training_labels.csv
Validation/validation_words/   Validation/validation_labels.csv
Testing/testing_words/         Testing/testing_labels.csv
```

Each labels CSV uses the columns `IMAGE` and `MEDICINE_NAME`. Training and inference must use the same class mapping. The prediction interface logs captured images and confidence scores locally; use non-sensitive samples and never commit real patient information.

## Dataset summary

The checked-in label files contain 4,680 labelled records across 78 medicine-name classes. The splits are balanced by class:

| Split | Labelled records | Records per class |
|---|---:|---:|
| Training | 3,120 | 40 |
| Validation | 780 | 10 |
| Testing | 780 | 10 |

These counts describe label manifests, not prediction accuracy. Validation and testing have identical filename/label manifests; a spot check found different image file contents. Full cross-split duplicate checking is still needed before calling the test set independent.

## Evaluation

Report top-1 accuracy, top-3 accuracy and per-class precision/recall on a held-out test set. Confidence scores do not establish clinical reliability. Real-world handwriting, unseen medicine names and poor image quality can cause incorrect predictions.

## Stack

Python · TensorFlow/Keras · OpenCV · NumPy · Pandas · Pillow · Tkinter
