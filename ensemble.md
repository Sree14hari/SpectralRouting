# Multimodal Ensemble Fusion & Dual-Backbone Spectral Routing (SHR) Flow Trends

**Technical Reference for Springer Journal Manuscript Preparation**  
**Source Notebook:** `Ensemble_SHR_Flow_Trends.ipynb`  
**Component Branches:** `LingBot-ViT` (`vit_small`) and `AST AudioSet` (`MIT/ast-finetuned-audioset-10-10-0.4593`)  
**Output Directory:** `runs/ensemble_shr_flow/`  
**Random Seed:** `42` | **Fold Analyzed for 24-Layer SHR:** `Fold 2` (`120` paired samples)

---

## 1. Overview & Multimodal Ensemble Architecture

`Ensemble_SHR_Flow_Trends.ipynb` investigates **patient-level multimodal ensembling** across two complementary Transformer representations of laryngeal pathology—2D Multi-Pitch RGB Mel Spectrograms (`LingBot-ViT`) and 16 kHz audio FBank spectrograms (`AST AudioSet`)—and introduces a unified **24-layer Dual-Backbone Spectral Head Routing (SHR)** analysis (`DualBackboneEnsemble`) to quantify how different fusion rules shift internal causal routing between vision (`L0–L11`) and audio (`L12–L23`) Transformer layers.

### 1.1 Matched Leak-Free 5-Fold OOF Evaluation (`n = 267` Patients)
Patient-level logits and softmax probabilities are collected strictly out-of-fold from the saved 5-fold checkpoints (`best_lingbot_fold{1..5}.pt` and `best_ast_fold{1..5}.pt`) and merged on `(patient_id, target)` across all **`267` matched patients**.

### 1.2 Fusion Formulations
Given patient-level log-probabilities $\ell_{\text{ling}} = \log \mathbf{p}_{\text{ling}}$ and $\ell_{\text{ast}} = \log \mathbf{p}_{\text{ast}}$:
1. **Bagging (Equal Probability Averaging):**
   $$\mathbf{p}_{\text{bag}} = 0.5\,\mathbf{p}_{\text{ling}} + 0.5\,\mathbf{p}_{\text{ast}}, \quad \mathbf{z}_{\text{bag}} = \log \operatorname{clamp}(\mathbf{p}_{\text{bag}}, 10^{-7})$$
2. **Boosting (Nested Log-Linear Weighting):** Per outer fold $k$, non-negative weights $(w_{\text{ling}}, w_{\text{ast}}) \ge 0$ are optimized on the other 4 folds (`AdamW`, `250` steps, `lr=0.05`, `wd=1e-2`) minimizing Cross-Entropy of $w_{\text{ling}}\ell_{\text{ling}} + w_{\text{ast}}\ell_{\text{ast}}$.
3. **Stacking (Nested Linear Meta-Learner):** Per outer fold $k$, a regularized linear meta-classifier `Linear(8, 4)` initialized at $[0.5 I_4, 0.5 I_4]$ is trained on $[\ell_{\text{ling}}, \ell_{\text{ast}}] \in \mathbb{R}^8$ (`AdamW`, `200` steps, `lr=0.02`, `weight_decay=1.0`).

---

## 2. Quantitative Single-Model vs. Ensemble Performance (`n = 267` Patients)

| Model / Ensemble Strategy | Patient Accuracy | Balanced Accuracy | Macro-F1 | Macro ROC-AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: |
| **LingBot-ViT (Single)** | **0.7453** | **0.7240** | **0.7351** | 0.8921 |
| **AST AudioSet (Single)** | 0.7079 | 0.7081 | 0.6981 | 0.9062 |
| **Bagging (LingBot + AST)** | 0.7303 | 0.7114 | 0.7174 | **0.9189** |
| **Boosting (LingBot + AST)** | 0.7228 | 0.7057 | 0.7073 | 0.9138 |
| **Stacking (LingBot + AST)** | 0.7228 | 0.7034 | 0.7086 | 0.9028 |

**Key Predictive Findings:**
- **Highest Calibration / Ranking (Macro-AUC = `0.9189`):** `Bagging (Ling + AST)` improves Macro ROC-AUC by **+2.68 percentage points** over `LingBot-ViT` (`0.8921`) and **+1.27 percentage points** over `AST AudioSet` (`0.9062`), demonstrating strong probability complementarity across vision and audio modalities.
- **Accuracy vs. Ranking Trade-off:** `LingBot-ViT` retains the highest single-model top-1 accuracy (`0.7453`) and Macro-F1 (`0.7351`), whereas all three dual-backbone ensembles (`Bagging`, `Boosting`, `Stacking`) outperform `AST` alone in accuracy (`0.7228–0.7303` vs. `0.7079`) while achieving higher or comparable Macro-AUC (`0.9028–0.9189`).

![Single Models vs. Dual-Backbone Ensembles](figures_ensemble/fig7_ensemble_accuracy.png)
*Figure 1: Patient accuracy, Macro-F1, and Macro-AUC across single models (`LingBot-ViT`, `AST AudioSet`) and dual-backbone ensembles (`Bagging`, `Boosting`, `Stacking`) on 267 matched OOF patients.*

---

## 3. Dual-Backbone 24-Layer SHR & Signal Flow Trends (Fold 2)

Using `PairedEnsembleDataset` (packing each Fold-2 validation patient's `224 × 224` RGB image and `256 × 128` AST Mel spectrogram into a `(4, 256, 224)` tensor), `UniversalSHRAnalyzer` inspects all **24 Transformer blocks simultaneously** (`L0–L11` = LingBot-ViT; `L12–L23` = AST AudioSet).

| Ensemble Mode | Top-2 Layers | Top-2 Mass | LingBot (`L0–L11`) Mass | AST (`L12–L23`) Mass | Optimal $K$ | Silhouette | Attn Share | MLP Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bagging** | `[0, 12]` | 0.2619 | **0.5348** (53.5%) | 0.4652 (46.5%) | 2 | 0.4218 | 0.5500 | 0.4500 |
| **Boosting** | `[12, 13]` | **0.2627** | 0.3840 (38.4%) | **0.6160** (61.6%) | 2 | **0.5358** | 0.5480 | 0.4520 |
| **Stacking** | `[0, 12]` | 0.2549 | 0.4898 (49.0%) | 0.5102 (51.0%) | 2 | 0.4494 | **0.5508** | 0.4492 |

### 3.1 Mechanistic Routing Shift Across Fusion Rules
- **Bagging (`[L0, L12]` Dual Bottleneck):** Preserves a balanced dual-entry bottleneck (`L0` = `0.147`, `L12` = `0.115`, `26.2%` Top-2 mass), slightly favoring LingBot (`53.48%` vs. `46.52%`) with functional patch clusters at `~4,566 Hz` ($n=96$, energy `0.496`) and `~4,071 Hz` ($n=35$, energy `0.179`).
- **Boosting (`[L12, L13]` Audio-Dominant Shift):** Nested log-linear optimization amplifies the higher-AUC AST branch, shifting **61.60%** of causal routing mass into AST layers `L12–L23` and tightening cluster separation (Silhouette rises from `0.4218` to **`0.5358`**).
- **Stacking (`[L0, L12]` Near-Symmetric Fusion):** Regularized meta-learning (`weight_decay=1.0`) balances total mass almost evenly (`48.98%` LingBot vs. `51.02%` AST).
- **Invariant Attention/MLP Ratio:** Across all three ensemble paradigms, the causal Attention-to-MLP share remains remarkably invariant at **`~55.0%` Attention / `~45.0%` MLP**.

![24-Layer Routing Shift Across Ensembles](figures_ensemble/fig8_routing_shift.png)
*Figure 2: 24-layer SHR routing shift (`L0–L11` LingBot-ViT vs. `L12–L23` AST AudioSet) across Bagging, Boosting, and Stacking.*

![Bagging ACFG](figures_ensemble/fig1_acfg_bagging.png)
*Figure 3: Dual-backbone 24-layer ACFG for `Bagging` (`Fold 2`), showing the `[L0, L12]` cross-modal bottleneck (26.2% Top-2 mass).*

![Bagging Signal Flow Decomposition](figures_ensemble/fig2_flow_bagging.png)
*Figure 4: `Bagging` cluster-to-layer propagation, 24-layer causal signal flow, and Attention (55.0%) vs. MLP (45.0%) decomposition.*

![Boosting ACFG](figures_ensemble/fig3_acfg_boosting.png)
*Figure 5: Dual-backbone 24-layer ACFG for `Boosting` (`Fold 2`), illustrating the routing shift to AST layers `[L12, L13]` (61.6% AST mass).*

![Stacking ACFG](figures_ensemble/fig5_acfg_stacking.png)
*Figure 6: Dual-backbone 24-layer ACFG for `Stacking` (`Fold 2`), showing near-even 49.0% / 51.0% cross-modal routing.*

---

## 4. Key Takeaways for Springer Manuscript Drafting

1. **Complementary Multimodal Discrimination:** Fusing `LingBot-ViT` (highest single-model accuracy: `74.53%`) and `AST AudioSet` (highest single-model AUC: `0.9062`) via equal-weight Bagging achieves a **0.9189 Macro ROC-AUC** (`+2.68` pp over LingBot-ViT alone, `+1.27` pp over AST alone).
2. **Cross-Modal Routing Dynamics:** Extending SHR to a 24-layer dual-backbone graph reveals that Bagging and Stacking anchor on a cross-modal `[L0, L12]` bottleneck (`~49–53%` LingBot / `~47–51%` AST), whereas Boosting shifts `61.60%` of causal mass to AST (`[L12, L13]`) with higher cluster silhouette (`0.5358`).
