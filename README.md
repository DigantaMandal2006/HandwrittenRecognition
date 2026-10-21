# CodeAlpha_HandwrittenRecognition

**CodeAlpha Machine Learning Task 3 — Handwritten Character Recognition**  
**Author: Diganta Mandal**

Recognize handwritten digits **0–9** using image preprocessing and a Convolutional Neural Network (CNN), implemented in PyTorch. Uses MNIST, one of the datasets listed in the task brief. No separate frontend or backend.

## Dataset

- MNIST: 60,000 training and 10,000 official test images; 28 × 28 grayscale pixels.
- Documentation: https://keras.io/api/datasets/mnist/
- Original project: http://yann.lecun.com/exdb/mnist/
- Download: https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
- Attribution: Yann LeCun and Corinna Cortes; derived from NIST datasets. Dataset license: CC BY-SA 3.0, as stated in the Keras documentation. https://creativecommons.org/licenses/by-sa/3.0/
- The original NPZ dataset is included unchanged and its SHA-256 is verified by the loader.

## Setup and run

Use Python 3.11 or 3.12. Extract the ZIP and open a terminal in this folder.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For a smaller CPU-only PyTorch installation, install PyTorch first:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Review the included trained model and results:

```bash
jupyter lab Handwritten_Recognition.ipynb
python predict.py sample_digit.png
python verify.py
```

Retrain all five epochs and regenerate results:

```bash
python train.py --epochs 5
```

Training takes several minutes on CPU. The notebook reviews saved outputs; it does not retrain automatically. To rerun training from a notebook, use `from train import main; main(5)`.

## Method

1. Normalize pixels to [0,1]; add a single channel dimension.
2. Stratified split of official training data into 50,000 training and 10,000 validation images (seed 42).
3. CNN: Conv(16) → ReLU → MaxPool → Conv(32) → ReLU → MaxPool → Flatten → Dense(64) → ReLU → Dropout(0.3) → Dense(10).
4. Train with Adam and cross-entropy. Select checkpoint by minimum validation loss.
5. Evaluate the selected checkpoint once on the untouched official test set. Report accuracy, macro precision/recall/F1, per-class metrics and confusion matrix.

## Contents

- `model.py`: CNN definition.
- `train.py`: checksum-verified data loading, splitting, training, checkpoint selection and evaluation.
- `predict.py`: prediction for a single digit image; handles light/dark background, crops and centers the digit.
- `verify.py`: saved checkpoint and prediction checks.
- `Handwritten_Recognition.ipynb`: explained analysis and saved results.
- `outputs/`: checkpoint, metrics, learning curves, confusion matrix, correct/error examples and test predictions.
- `sample_digit.png`: an official test image for the prediction command.
- `RESULTS.md`: measured results and limitations.

## Limitations

MNIST contains isolated digits; this model does not recognize letters, full words or sentences. Word/sentence recognition with CRNN is an optional extension in the task brief and is not implemented. Photos, unusual handwriting and multiple digits may perform worse. Softmax probabilities are not calibrated confidence estimates. Custom image preprocessing differs from the fixed MNIST test preprocessing, so benchmark accuracy does not measure photo accuracy. The official split is used; no new writer-identity isolation claim is made.


