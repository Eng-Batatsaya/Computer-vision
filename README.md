# Computer Vision Course Projects

This repository contains two learning projects:

1. **K-Means Clustering** — creates a synthetic dataset, groups samples into four clusters, reports inertia and silhouette score, and visualizes the assignments and centroids.
2. **CNN Image Classification** — trains a custom convolutional neural network and an EfficientNetB0 transfer-learning model on TensorFlow's flower photos dataset, then compares validation metrics.

## Project structure

```text
Computer-vision/
├── CNN/
│   └── cnn_image_classification.py
├── K-Means/
│   └── kmeans_clustering.py
├── README.md
└── requirements.txt
```

## Setup

Use Python 3.10 or 3.11 in a virtual environment, then install:

```bash
pip install -r requirements.txt
```

Run the clustering example:

```bash
python K-Means/kmeans_clustering.py
```

Run the image-classification example:

```bash
python CNN/cnn_image_classification.py
```

The CNN script downloads the public flower photos dataset on its first run. EfficientNetB0 also downloads its pretrained ImageNet weights when needed.

## Notes

- Training accuracy and loss depend on the runtime, library versions, and hardware; no fixed score is guaranteed.
- The EfficientNetB0 feature extractor is frozen in this baseline implementation.
- Review and understand the implementation, and disclose any external references or assistance according to your course requirements.
