# Toxicity Detection in User–AI Conversations

**Machine Learning project** — Binary classification of toxic vs. non-toxic content in real user–LLM dialogue using a custom Transformer-based classifier on the [ToxicChat](https://huggingface.co/datasets/lmsys/toxic-chat) dataset.

---

## Overview

This project trains a **Transformer encoder classifier** in PyTorch to detect toxicity in conversational text from the ToxicChat dataset (LMSYS). The model takes concatenated user prompts and model replies, and predicts a binary toxicity label. The notebook covers data loading and exploration, model implementation, hyperparameter search, and evaluation with standard metrics and visualizations.

**Key results:** The classifier is evaluated on an imbalanced test set (~7% positive class) using accuracy, precision, recall, F1, and a confusion matrix. Training uses class-weighted cross-entropy and early stopping.

---

## Dataset

- **Source:** [ToxicChat (toxicchat0124)](https://huggingface.co/datasets/lmsys/toxic-chat) on Hugging Face  
- **Content:** 10,165 real user–model exchanges from the Vicuna demo, with human annotations  
- **Task:** Binary toxicity (0/1) from fields `user_input` and `model_output`  
- **Splits:** Train (80% of train split) / validation (20%) / test (official test set)  
- **Class balance:** ~92% non-toxic, ~8% toxic — metrics beyond accuracy (e.g. F1, precision/recall) are reported

---

## Approach

1. **Data:** Load ToxicChat, split train/val, build a word-level vocabulary and PyTorch `Dataset`/`DataLoader` with padding and attention masks.  
2. **Model:** Custom **ToxicTransformerClassifier** — embedding layer, sinusoidal/learned position embeddings, Transformer encoder (multi-head self-attention + FFN), mean pooling over non-padding tokens, then a linear classifier for 2 classes.  
3. **Training:** Adam optimizer, class-weighted cross-entropy (higher weight on toxic class), label smoothing, gradient clipping, and early stopping on validation accuracy.  
4. **Evaluation:** Test-set accuracy, classification report (precision, recall, F1), and confusion matrix.  
5. **Experiments:** Grid search over learning rate, class weight, weight decay; and over model size (d_model) and dropout; plus an ablation on input type (user-only, model-only, both).

---

## Repository structure

```
.
├── README.md                 # This file
├── requirements.txt           # Python dependencies
└── hw7-u1442515.ipynb         # Full pipeline: data, model, training, evaluation
```

---

## Setup and run

- **Environment:** Python 3.x with PyTorch, `datasets` (Hugging Face), `scikit-learn`, `pandas`, `matplotlib`.  
- **GPU:** Optional; code uses `cuda` if available.  
- **Run:** Open `hw7-u1442515.ipynb` and run all cells. The notebook downloads the dataset via the Hugging Face `datasets` API.

```bash
pip install torch datasets huggingface_hub scikit-learn pandas matplotlib
```

---

## Visualizations

The notebook includes:

1. **Class distribution** — Bar chart of toxic vs. non-toxic counts in the training set.  
2. **Text length distribution** — Histogram of combined (user + model) token counts.  
3. **Training curves** — Train/validation loss and accuracy over epochs.  
4. **Confusion matrix** — Test-set predictions vs. true labels (heatmap).  
5. **Classification report** — Precision, recall, F1 per class and macro average on the test set.

---

## Dataset reference

[ToxicChat (LMSYS)](https://huggingface.co/datasets/lmsys/toxic-chat) — Lin et al., *ToxicChat: Unveiling Hidden Challenges of Toxicity Detection in Real-World User–AI Conversations* (2023).

---

## Author

**Felipe Marin**
