# CNN Image Classification

Compares a custom CNN with an EfficientNetB0 transfer-learning classifier using TensorFlow's flower photos dataset.

## Workflow

- Download and split the flower photos into training and validation subsets.
- Apply augmentation during custom CNN training.
- Train a custom convolutional network.
- Train a frozen EfficientNetB0 feature extractor with a new classification head.
- Evaluate both models and plot validation accuracy and loss.

Run from the repository root:

```bash
python CNN/cnn_image_classification.py
```

The first run requires internet access to download the dataset and pretrained weights.
