# LingBot-Vision (ViT-Small) 5-Fold Patient-Independent Classification of Multi-Pitch RGB Mel Spectrograms

**Technical Reference for Springer Journal Manuscript Preparation**  
**Source Notebook:** `LingBotVision.ipynb`  
**Output Directory:** `runs/lingbot_vit_4class_5fold_v4/`  
**Hardware / Precision:** NVIDIA CUDA GPU with PyTorch Automatic Mixed Precision (`AMP = True`)  
**Random Seed:** `42` (base seed; fold-specific `42 + fold`)

---

## 1. Overview & Architectural Pipeline

`LingBotVision.ipynb` trains and evaluates a pretrained **LingBot-Vision (`vit_small`)** Vision Transformer for 4-class laryngeal pathology classification (`Chordektomie`, `Laryngitis`, `Rekurrensparese`, and `healthy`) using the **3,974** multi-pitch multi-vowel RGB Mel spectrogram images (`224 × 224`) from `SVD_MelSpectrograms_MultiPitch/`.

The modeling framework is built around **strict patient-level 5-fold stratified cross-validation** (`N_FOLDS = 5`, `267` unique patients), **two-phase progressive unfreezing**, **Exponential Moving Average (EMA)** weight stabilization, **SpecAugment + Mixup** regularization, and **patient-level logit averaging** across pitch conditions (`n`, `h`, `l`, `lhl`).

![LingBot-Vision Two-Phase Fine-Tuning & Evaluation Pipeline](figures_lingbot/fig1_lingbot_architecture.png)
*Figure 1: End-to-end LingBot-Vision (`vit_small`) 5-fold patient-independent training, EMA stabilization, and patient-level logit aggregation pipeline.*

---

## 2. Dataset Partitioning & Augmentation Protocol

### 2.1 Patient-Stratified 5-Fold Cross-Validation
All `267` unique patients (`3,974` RGB PNGs) are partitioned using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `(patient_id, target)`. For each fold:
- **Training Split:** Includes **both original and augmented** RGB Mel spectrogram images belonging to the fold's training patients (`~213–214` patients, `3,079–3,277` images per fold).
- **Validation Split:** Includes **only original (`~is_augmented`)** RGB Mel spectrogram images belonging to the fold's held-out validation patients (`53–54` patients, `210–216` images per fold).
- **Zero Patient Leakage:** Explicit `assert train_pids.isdisjoint(val_pids)` verification is enforced on every fold.

| Fold | Train Patients | Train Images (Orig + Aug) | Val Patients | Val Images (Orig Only) | Best Epoch (Phase 2) | Val Patient Acc | Val Patient Macro-F1 | Val Patient Macro-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 213 | 3,089 | 54 | 215 | 21 | 0.6852 | 0.6772 | 0.8376 |
| **Fold 2** | 213 | 3,277 | 54 | 216 | 11 | **0.8333** | **0.8210** | **0.9494** |
| **Fold 3** | 214 | 3,249 | 53 | 212 | 16 | 0.7547 | 0.7393 | 0.9023 |
| **Fold 4** | 214 | 3,202 | 53 | 210 | 17 | 0.6981 | 0.7047 | 0.8704 |
| **Fold 5** | 214 | 3,079 | 53 | 212 | 23 | 0.7736 | 0.7572 | 0.9294 |
| **Mean ± SD** | **213.6** | **3,179.2** | **53.4** | **213.0** | **17.6** | **0.7490 ± 0.0600** | **0.7399 ± 0.0549** | **0.8978 ± 0.0449** |

### 2.2 Spectrogram-Domain Transforms (`train_transform` vs. `eval_transform`)
- **Training Transforms:**
  - `Resize((224, 224))`
  - `ColorJitter(brightness=0.1, contrast=0.1)` (mild inter-channel intensity perturbation)
  - `ToTensor()` + ImageNet normalization ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$)
  - Custom `SpecAugmentTensor(freq_mask_max=24, time_mask_max=24, p=0.5)`: independently zeroes out a random frequency band $f \in [4, 24]$ pixels with probability $0.5$ and a random time band $t \in [4, 24]$ pixels with probability $0.5$.
- **Evaluation Transforms:** Deterministic `Resize((224, 224))` $\rightarrow$ `ToTensor()` $\rightarrow$ ImageNet normalization.

---

## 3. Model Architecture & Training Hyperparameters

### 3.1 LingBot-Vision (`vit_small`) Classifier
The classifier (`LingBotClassifier`) loads the pretrained `lbot_vision` `vit_small` backbone (`188` tensors loaded cleanly with `0` missing and `0` unexpected keys) and attaches a regularized linear head:
- **Backbone:** `vit_small` (`embed_dim = 384`, `12` Transformer blocks, `21,601,152` parameters).
- **Classification Head:** `LayerNorm(384)` $\rightarrow$ `Dropout(p = 0.35)` $\rightarrow$ `Linear(384, 4)` (`2,308` parameters).
- **Total Model Parameters:** `21,603,460`.

### 3.2 Two-Phase Progressive Fine-Tuning & Regularization
1. **Phase 1 — Head Warmup (`5` epochs):**
   - Backbone completely frozen (`2,308` trainable parameters, `0.011%`).
   - Optimizer: `AdamW(lr=3e-4, weight_decay=0.05)`, `CosineAnnealingLR(T_max=5)`.
   - Mixup disabled (`use_mixup=False`) to allow stable linear head initialization.
2. **Phase 2 — Partial Backbone Fine-Tuning (up to `30` epochs):**
   - Unfreezes the **last 8 Transformer blocks** (`blocks[-8:]`) plus final `norm` (`14,204,932` trainable parameters, `65.75%`), keeping the first 4 low-level patch/feature blocks frozen.
   - Differential learning rates: `HEAD_LR = 3e-4`, `BACKBONE_LR = 1.5e-5` (20× lower for pretrained blocks), `CosineAnnealingLR(T_max=30, eta_min=1e-6)`.
   - **Mixup:** Applied with probability `MIXUP_PROB = 0.35` and Beta parameter $\alpha = 0.3$ ($\lambda \sim \text{Beta}(0.3, 0.3)$).
3. **Loss Function & Imbalance Handling:**
   - Square-root inverse class-frequency weighted Cross-Entropy Loss with **label smoothing (`0.05`)**:
     $$w_c \propto \frac{1}{\sqrt{N_c}}, \quad \sum_{c=1}^{4} w_c = 4$$
4. **Optimization & Stabilization:**
   - **Batch Size:** `32`; **Gradient Clipping:** `max_norm = 1.0`.
   - **Model EMA:** Exponential Moving Average (`EMA_DECAY = 0.99`) updated every training step; **all validation evaluations and saved checkpoints (`best_lingbot_fold{k}.pt`) use `ema_model.ema`**.
   - **Early Stopping & Model Selection:** Monitored on composite patient-level score $S = \text{PatF1} + 0.25 \cdot \text{PatAcc}$ with `patience = 8` epochs (`min_delta = 1e-4`).

### 3.3 Patient-Level Logit Aggregation
Because each validation patient has up to four pitch-specific RGB Mel spectrograms (`n`, `h`, `l`, `lhl`), image-level logits $\mathbf{z}_{p, i} \in \mathbb{R}^4$ are averaged per patient prior to softmax and argmax:

$$\bar{\mathbf{z}}_p = \frac{1}{|I_p|} \sum_{i \in I_p} \mathbf{z}_{p, i}, \quad \hat{\mathbf{y}}_p = \operatorname{softmax}(\bar{\mathbf{z}}_p)$$

![5-Fold Training and Validation Learning Curves](figures_lingbot/fig2_lingbot_learning_curves.png)
*Figure 2: 5-fold training loss, EMA validation loss, and EMA validation patient Macro-F1 across Phase 1 (Epochs 1–5) and Phase 2 (Epochs 6+, dashed vertical line).*

---

## 4. Quantitative 5-Fold & Out-of-Fold (OOF) Results

### 4.1 Overall Cross-Validation & OOF Metrics (`n = 267` Patients)
- **5-Fold Mean ± SD:** Patient Accuracy = **0.7490 ± 0.0600** | Patient Macro-F1 = **0.7399 ± 0.0549** | Patient Macro-AUC = **0.8978 ± 0.0449**.
- **Pooled Out-of-Fold (OOF, 267 Patients):**
  - **OOF Patient Accuracy:** `0.7491` (`200 / 267` patients correctly classified)
  - **OOF Patient Macro-F1:** `0.7398`
  - **OOF Patient Weighted-F1:** `0.7477`
  - **OOF Patient Macro ROC-AUC (OvR):** `0.8918`

| Diagnostic Class | Support (Patients) | Precision | Recall | F1-Score | OOF ROC-AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Chordektomie** | 41 | **0.8387** | 0.6341 | 0.7222 | 0.8809 |
| **Laryngitis** | 53 | 0.6538 | 0.6415 | 0.6476 | 0.8819 |
| **Rekurrensparese** | 106 | 0.7257 | 0.7736 | 0.7489 | 0.8450 |
| **healthy** | 67 | 0.8169 | **0.8657** | **0.8406** | **0.9594** |
| **Macro Avg / OOF Total** | **267** | **0.7588** | **0.7287** | **0.7398** | **0.8918** |
| **Weighted Avg** | **267** | **0.7517** | **0.7491** | **0.7477** | — |

![Fold-by-Fold Performance Summary](figures_lingbot/fig3_lingbot_fold_comparison.png)
*Figure 3: Fold-by-fold patient accuracy, macro-F1, and macro-AUC across all 5 patient-stratified folds (`runs/lingbot_vit_4class_5fold_v4/cv_fold_summary.csv`).*

### 4.2 Confusion Matrix, ROC, and Precision-Recall Analysis
From the OOF confusion matrix (`fig4_oof_confusion_matrix.png`):
- `healthy` achieves the strongest separation (`86.57%` recall, `0.9594` AUC), confirming reliable discrimination between normophonic and pathological phonation.
- `Chordektomie` exhibits high precision (`83.87%`) with moderate recall (`63.41%`), as post-cordectomy glottal insufficiency shares acoustic breathiness with `Rekurrensparese`.
- `Laryngitis` (`64.76%` F1, `0.8819` AUC) and `Rekurrensparese` (`74.89%` F1, `0.8450` AUC) represent the primary inter-pathology confusion pair due to overlapping hoarseness and irregular vocal fold vibration.

![LingBot-ViT 5-Fold OOF Confusion Matrix](figures_lingbot/fig4_oof_confusion_matrix.png)
*Figure 4: 5-fold out-of-fold (OOF) patient-level confusion matrix across 267 patients (left: raw counts; right: row-normalized recall).*

![LingBot-ViT Per-Class Metrics, ROC Curves, and PR Curves](figures_lingbot/fig5_oof_metrics_roc_pr.png)
*Figure 5: Per-class precision/recall/F1 bars (left), one-vs-rest OOF ROC curves (center), and Precision-Recall curves (right).*

---

## 5. Reproducibility Artifacts & Key Points for Manuscript Drafting

### 5.1 Saved Artifacts (`runs/lingbot_vit_4class_5fold_v4/`)
- **Checkpoints:** `best_lingbot_fold1.pt` through `best_lingbot_fold5.pt` (EMA weights + metadata).
- **Metrics & Predictions:** `cv_metrics.json`, `cv_fold_summary.csv`, `cv_training_history.csv`, `oof_patient_predictions.csv`.
- **Figures:** `oof_confusion_matrix.png`, `oof_metrics_roc_pr.png`.

### 5.2 Concise Summary Points for the Springer Manuscript
1. **Backbone & Transfer Learning:** A pretrained LingBot-Vision `vit_small` backbone (`384`-d, `12` blocks, `21.60M` params) was adapted to 4-class laryngeal pathology classification using a 2-phase schedule (5-epoch head warmup at `3e-4`, followed by 8-block unfreezing at `1.5e-5`).
2. **Regularization & Stability:** Combined spectrogram-domain `SpecAugment` ($\le 24$ px), `ColorJitter`, `Mixup` ($\alpha=0.3, p=0.35$), label smoothing (`0.05`), sqrt-inverse class weighting, and `EMA` (`decay=0.99`).
3. **Patient-Level Decision Rule:** Multi-pitch RGB spectrograms (`n`, `h`, `l`, `lhl`) were aggregated via mean-logit pooling per patient, achieving **74.91% OOF patient accuracy**, **0.7398 Macro-F1**, and **0.8918 Macro ROC-AUC** across `267` unseen speakers (`0.9594` AUC for `healthy`).
