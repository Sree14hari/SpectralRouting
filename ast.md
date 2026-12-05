# Audio Spectrogram Transformer (AST) 5-Fold Patient-Independent Voice Pathology Classification

**Technical Reference for Springer Journal Manuscript Preparation**  
**Source Notebook:** `Train_AST_5Fold.ipynb`  
**Pretrained Backbone:** `MIT/ast-finetuned-audioset-10-10-0.4593`  
**Output Directory:** `runs/ast_4class_5fold_v4/`  
**Hardware / Precision:** NVIDIA CUDA GPU with PyTorch Automatic Mixed Precision (`AMP = True`)  
**Random Seed:** `42` (base seed; fold-specific `42 + fold`)

---

## 1. Overview & Architectural Pipeline

`Train_AST_5Fold.ipynb` implements an end-to-end audio-domain **Audio Spectrogram Transformer (AST)** pipeline for 4-class laryngeal pathology classification (`Chordektomie`, `Laryngitis`, `Rekurrensparese`, and `healthy`) directly from the preprocessed 16 kHz WAV recordings in `SVD_Split/`.

Unlike image-based spectrogram pipelines, AST operates on **all 268 curated patients** (`13,608` total WAVs; `3,739` original WAVs across sustained vowels `a, i, u` at four pitches, `iau`, and `sentence`), using **5-fold patient-stratified cross-validation**, **positional-embedding grid cropping** (`MAX_LENGTH = 256`), **two-phase layer-wise LR-decay fine-tuning**, **EMA (`0.999`)**, **patient-level probability pooling**, and **nested out-of-fold temperature + bias calibration**.

![AST 5-Fold Patient-Independent Pipeline](figures_ast/fig1_ast_architecture.png)
*Figure 1: End-to-end Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`) 5-fold patient-independent training, layer-decay fine-tuning, and OOF calibration pipeline.*

---

## 2. Dataset Partitioning & Acoustic Feature Extraction

### 2.1 Patient-Stratified 5-Fold Cross-Validation
All `268` unique patients (`Chordektomie`: `41`, `Laryngitis`: `53`, `Rekurrensparese`: `107`, `healthy`: `67`) are partitioned via `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. For each fold:
- **Training Split:** Uses **all original and augmented WAVs** (`is_augmented` $\in \{\text{True}, \text{False}\}$) from the training patients (`~214–215` patients, `~10,528–11,000+` WAVs per fold).
- **Validation Split:** Uses **only original WAVs (`~is_augmented`)** from the held-out validation patients (`53–54` patients, `~750` WAVs per fold).
- **Zero Patient Leakage:** `assert train_pids.isdisjoint(val_pids)` and `assert meta_df.groupby("patient_id")["label"].nunique().max() == 1` are enforced.

| Fold | Best Epoch (Phase 2) | Val Patient Acc | Val Patient Macro-F1 | Val Patient Macro-AUC |
| :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 11 | 0.5926 | 0.5831 | 0.8605 |
| **Fold 2** | 17 | 0.7407 | 0.7435 | 0.9202 |
| **Fold 3** | 19 | 0.7037 | 0.6834 | 0.9014 |
| **Fold 4** | 13 | **0.7925** | **0.7986** | **0.9429** |
| **Fold 5** | 25 | 0.7547 | 0.7344 | 0.9028 |
| **Mean ± SD** | **17.0** | **0.7168 ± 0.0764** | **0.7086 ± 0.0812** | **0.9056 ± 0.0302** |

### 2.2 AST Filterbank Extraction & Audio-Domain SpecAugment
- **Feature Extractor:** `AutoFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")` at `SAMPLE_RATE = 16,000 Hz`, `128` Mel bins, truncated/padded to `MAX_LENGTH = 256` frames (`2.56 s`), cached via `@lru_cache(maxsize=4096)`.
- **Training SpecAugment:** Applied stochastically (`p = 0.75`) with `num_masks = 2` frequency masks ($f \in [0, 24]$ bins) and `2` time masks ($t \in [0, 32]$ frames) zeroed out per spectrogram.

---

## 3. Model Architecture & Two-Phase Layer-Decay Training

### 3.1 ASTClassifier & Positional Embedding Cropping
`ASTClassifier` loads `ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")` (`hidden_size = 768`, `12` Transformer blocks, `86,187,264` base backbone parameters) and attaches `LayerNorm(768)` $\rightarrow$ `Dropout(0.45)` $\rightarrow$ `Linear(768, 4)` (`4,612` head parameters) on top of `pooler_output`.

Because AudioSet pretraining uses `max_length = 1024`, `ASTClassifier` dynamically adapts the 2D positional embedding grid to `MAX_LENGTH = 256` without losing spatial alignment:
- Preserves the first `2` special tokens (`[CLS]` and `[DISTILL]`).
- Reshapes the remaining patch positional embeddings into `(1, f_patches, t_orig, 768)`, slices along time to `t_new = (256 - patch_size) // time_stride + 1`, and concatenates `[prefix, cropped_grid]`.

### 3.2 Two-Phase Progressive Unfreezing & Layer-Wise LR Decay
1. **Phase 1 — Head Warmup (`4` epochs):**
   - Entire AST backbone frozen (`4,612` trainable head parameters).
   - `AdamW(lr=2e-4, weight_decay=0.08)`, `CosineAnnealingLR(T_max=4)`, Mixup disabled.
2. **Phase 2 — Partial Unfreezing with Layer-Wise LR Decay (up to `22` epochs):**
   - Unfreezes the **last 3 Transformer blocks** (`blocks[-3:]`) and final `layernorm` (`21,265,152` backbone params + `4,612` head params = `21,269,764` trainable).
   - **Differential & Layer-Decayed LRs:** Head LR reduced to `0.35 × 2e-4 = 7e-5`; unfrozen blocks assigned exponentially decaying learning rates from top to bottom:
     $$\text{lr}_i = 1.5 \times 10^{-5} \times 0.8^i, \quad i \in \{0, 1, 2\}$$
   - **Gradient Accumulation & Batching:** `BATCH_SIZE = 16` with `GRAD_ACCUM_STEPS = 2` (effective batch size `32`), gradient norm clipped to `1.0`.
   - **Regularization & Loss:** **Mixup** ($\alpha = 0.4$ applied every training batch in Phase 2), **Label Smoothing (`0.10`)**, and square-root inverse class-frequency weighted Cross-Entropy Loss.
   - **Model EMA & Early Stopping:** `EMA_DECAY = 0.999` updated every optimizer step; early stopping (`patience = 6`, `min_delta = 1e-4`) monitors $S = \text{PatF1} + 0.25 \cdot \text{PatAcc}$.

### 3.3 Patient-Level Probability Pooling & Nested OOF Calibration
For each validation patient, recording-level softmax probabilities $\mathbf{p}_{p, i} \in \mathbb{R}^4$ are averaged across all original recordings of that patient:

$$\bar{\mathbf{p}}_p = \frac{1}{|R_p|} \sum_{i \in R_p} \operatorname{softmax}(\mathbf{z}_{p, i})$$

In Cell 4, a **nested 5-fold post-hoc calibration** (`AdamW`, 250 steps) fits a scalar temperature $T \ge 0.2$ and 4-class bias $\mathbf{b}$ on the out-of-fold log-probabilities $\log(\bar{\mathbf{p}}_p)$: $\tilde{\mathbf{p}}_p = \operatorname{softmax}(\log \bar{\mathbf{p}}_p / T + \mathbf{b})$.

---

## 4. Quantitative 5-Fold & Out-of-Fold (OOF) Results

### 4.1 Raw vs. Calibrated OOF Performance (`n = 268` Patients)
- **5-Fold Mean ± SD:** Patient Accuracy = **0.7168 ± 0.0764** | Patient Macro-F1 = **0.7086 ± 0.0812** | Patient Macro-AUC = **0.9056 ± 0.0302**.
- **Raw OOF (`268` Patients):** Accuracy = **0.7164** (`192/268`), Balanced Accuracy = **0.7211**, Macro-F1 = **0.7075**, Weighted-F1 = **0.7165**, Macro ROC-AUC = **0.9002**.
- **Calibrated OOF (`268` Patients):** Accuracy = `0.7052`, Balanced Accuracy = `0.6857`, Macro-F1 = `0.6881`, Macro ROC-AUC = `0.8972`, MCC = `0.5869`, Cohen's $\kappa = 0.5867$. *(Note: Raw probability pooling outperformed post-hoc temperature/bias calibration on this cohort.)*

| Diagnostic Class | Support | Raw Precision | Raw Recall | Raw F1 | Raw OOF AUC | Calibrated F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chordektomie** | 41 | 0.6585 | 0.6585 | 0.6585 | **0.9188** | 0.6154 |
| **Laryngitis** | 53 | 0.6094 | 0.7358 | 0.6667 | 0.8706 | 0.6346 |
| **Rekurrensparese** | 107 | **0.8046** | 0.6542 | 0.7216 | 0.8553 | 0.7256 |
| **healthy** | 67 | 0.7368 | **0.8358** | **0.7832** | **0.9563** | 0.7770 |
| **Macro Avg / Total** | **268** | **0.7023** | **0.7211** | **0.7075** | **0.9002** | **0.6881** |

![AST Fold-by-Fold Performance](figures_ast/fig2_ast_fold_comparison.png)
*Figure 2: Fold-by-fold patient accuracy, macro-F1, and macro-AUC across all 5 patient-stratified folds (`runs/ast_4class_5fold_v4/cv_fold_summary.csv`).*

![AST Raw OOF Confusion Matrix and ROC Curves](figures_ast/fig3_ast_roc_and_raw_cm.png)
*Figure 3: Raw OOF patient confusion matrix (left, `268` patients) and one-vs-rest ROC curves (right, Macro AUC = `0.9002`).*

![AST Mean Training Dynamics and Calibrated Confusion Matrix](figures_ast/fig4_ast_cv_summary.png)
*Figure 4: Notebook summary plot (`ast_cv_summary.png`) showing 5-fold mean training/validation dynamics (left) and calibrated OOF normalized confusion matrix (right).*

---

## 5. Reproducibility Artifacts & Key Points for Manuscript Drafting

### 5.1 Saved Artifacts (`runs/ast_4class_5fold_v4/`)
- **Checkpoints:** `best_ast_fold1.pt` through `best_ast_fold5.pt` (EMA weights + fold metrics).
- **Metrics & Predictions:** `cv_fold_summary.csv`, `cv_training_history.csv`, `oof_patient_predictions.csv`, `ast_cv_summary.png`.

### 5.2 Concise Summary Points for the Springer Manuscript
1. **Audio-Domain Transfer Learning:** AudioSet-pretrained `ASTModel` (`768`-d, `12` blocks, `86.19M` base params) was adapted to 16 kHz voice pathology recordings via 2D positional embedding cropping (`MAX_LENGTH=256`) and 2-phase layer-decay fine-tuning (last 3 blocks unfrozen, `LAYER_DECAY=0.8`).
2. **Strong Discrimination (Macro-AUC = 0.9002):** Across all `268` speakers, AST achieved **71.64% raw OOF accuracy**, **0.7211 balanced accuracy**, and **0.9002 Macro ROC-AUC** (`0.9563` AUC for `healthy`, `0.9188` for `Chordektomie`), providing strong acoustic complementarity to the vision-based `LingBot-ViT` branch.
