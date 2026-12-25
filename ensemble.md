# Multimodal Ensemble Fusion & Fusion-Aware Spectral Harmonic Routing (SHR v0.2.0)

**Technical Reference for Springer Journal Manuscript Preparation**  
**Source Notebook:** `Ensemble_SHR_Flow_Trends.ipynb`  
**Component Branches:** `LingBot-ViT` (`vit_small`) and `AST AudioSet` (`MIT/ast-finetuned-audioset-10-10-0.4593`)  
**Framework:** `shr` (`v0.2.0`, `SpectralHarmonicRouting` — Joint Branch-Layer Distribution, Jensen–Shannon Divergence, Chain-Rule Fusion-Weight Sweep, Branch Removal, Depth-Normalized Entropy)  
**Output Directory:** `runs/ensemble_shr_flow/`  
**Random Seed:** `42` | **Fold Analyzed for 24-Layer SHR:** `Fold 2`

---

## 1. Overview & Multimodal Ensemble Architecture

`Ensemble_SHR_Flow_Trends.ipynb` investigates **patient-level multimodal ensembling** across two complementary Transformer representations of laryngeal pathology—2D Multi-Pitch RGB Mel Spectrograms (`LingBot-ViT`) and 16 kHz audio FBank spectrograms (`AST AudioSet`)—and applies **24-layer Fusion-Aware Spectral Harmonic Routing (SHR v0.2.0)** (`DualBackboneEnsemble`) to separate simple gradient rescaling from genuine cross-modal routing shifts between vision (`L0–L11`) and audio (`L12–L23`) layers.

### 1.1 Matched Leak-Free 5-Fold OOF Evaluation (`n = 267` Patients)
Patient-level logits and softmax probabilities are collected strictly out-of-fold from the saved 5-fold checkpoints (`best_lingbot_fold{1..5}.pt` and `best_ast_fold{1..5}.pt`) and merged on `(patient_id, target)` across all **`267` matched patients**.

### 1.2 Fusion Formulations
Given patient-level log-probabilities `ℓ_ling = log p_ling` and `ℓ_ast = log p_ast`:
1. **Bagging (Equal Probability Averaging):** `p_bag = 0.5 · p_ling + 0.5 · p_ast`, `z_bag = log clamp(p_bag, 1e-7)`.
2. **Boosting (Nested Log-Linear Weighting):** Per outer fold `k`, non-negative weights `(w_ling, w_ast) ≥ 0` are optimized on the other 4 folds minimizing Cross-Entropy of `w_ling · ℓ_ling + w_ast · ℓ_ast`.
3. **Stacking (Nested Linear Meta-Learner):** Per outer fold `k`, a regularized linear meta-classifier `Linear(8, 4)` initialized at `[0.5 I_4, 0.5 I_4]` is trained on `[ℓ_ling, ℓ_ast]`.

---

## 2. Quantitative Single-Model vs. Ensemble Performance (`n = 267` Patients)

| Model / Ensemble Strategy | Patient Accuracy | Balanced Accuracy | Macro-F1 | Macro ROC-AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: |
| **LingBot-ViT (Single)** | **0.7453** | **0.7240** | **0.7351** | 0.8921 |
| **AST AudioSet (Single)** | 0.7079 | 0.7081 | 0.6981 | 0.9062 |
| **Bagging (LingBot + AST)** | 0.7303 | 0.7114 | 0.7174 | **0.9189** |
| **Boosting (LingBot + AST)** | 0.7228 | 0.7057 | 0.7073 | 0.9138 |
| **Stacking (LingBot + AST)** | 0.7228 | 0.7034 | 0.7086 | 0.9028 |

- **Highest Calibration / Ranking (Macro-AUC = `0.9189`):** `Bagging (Ling + AST)` improves Macro ROC-AUC by **+2.68 pp** over `LingBot-ViT` (`0.8921`) and **+1.27 pp** over `AST AudioSet` (`0.9062`).

![Single Models vs. Dual-Backbone Ensembles](figures_ensemble/fig7_ensemble_accuracy.png)
*Figure 1: Patient accuracy, Macro-F1, and Macro-AUC across single models (`LingBot-ViT`, `AST AudioSet`) and dual-backbone ensembles on 267 matched OOF patients.*

---

## 3. Fusion-Aware 24-Layer SHR v0.2.0 Analysis (Fold 2)

### 3.1 Joint Branch-Layer Mass, Depth-Normalized Entropy & Flow Trends

| Ensemble Mode | Top-2 Layers | Top-2 Mass | LingBot (`L0–L11`) | AST (`L12–L23`) | `Entropy` (bits) | `H_norm` | `D_eff` (/24) | Optimal `K` / Sil | Attn / MLP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bagging** | `[0, 12]` | `0.2619` | **`53.48%`** | `46.52%` | `3.9479` | `0.8611` | `15.43` | `2` / `0.4170` | `54.5% / 45.5%` |
| **Boosting** | `[12, 13]` | **`0.2627`** | `38.40%` | **`61.60%`** | `3.9448` | `0.8604` | `15.40` | `2` / **`0.5418`** | `54.2% / 45.8%` |
| **Stacking** | `[0, 12]` | `0.2549` | `48.98%` | `51.02%` | `3.9635` | `0.8644` | `15.60` | `2` / `0.4438` | `54.7% / 45.3%` |

- **Invariant Depth & Stream Split:** Across all three fusion strategies, `H_norm` (`0.860–0.864`), effective routing depth (`D_eff = 15.40–15.60` of 24 layers), and Attention/MLP split (`~54.5% / 45.5%`) remain remarkably constant. Fusion primarily shifts **where the bottleneck anchors**: `[0, 12]` (Bagging/Stacking) vs. **`[12, 13]`** (Boosting, AST-dominant with sharper cluster silhouette `0.5418`).

### 3.2 Branch Removal Predictive Dependence (`evaluate_branch_removal`)

| Ensemble Mode | Baseline Acc (`n = 96`) | Remove LingBot Drop | Remove AST Drop |
| :--- | :---: | :---: | :---: |
| **Bagging** | `0.7083` | `0.0313` | `0.0313` |
| **Boosting** | **`0.7604`** | `0.0833` | `0.0833` |
| **Stacking** | `0.7500` | **`0.2083`** | `0.0938` |

- **Attribution vs. Intervention Mismatch in Stacking:** Although Stacking's raw branch attribution mass appears nearly balanced (`48.98%` LingBot / `51.02%` AST), **removing LingBot causes a 2.2× larger accuracy drop (`0.2083`) than removing AST (`0.0938`)**. Bagging is the most redundant/fault-tolerant (`0.0313` drop for either branch).

### 3.3 Pairwise Jensen–Shannon Divergence (`compare_fusion_distributions`)

| Comparison Pair | JSD (bits) | LingBot Mass Δ | AST Mass Δ |
| :--- | :---: | :---: | :---: |
| **Bagging vs. Boosting** | **`0.0166`** | `-15.08 pp` | `+15.08 pp` |
| **Boosting vs. Stacking** | `0.0084` | `+10.58 pp` | `-10.58 pp` |
| **Bagging vs. Stacking** | `0.0017` | `-4.50 pp` | `+4.50 pp` |

- Boosting induces a **10× larger** distributional divergence from Bagging (`0.0166` bits) than Stacking (`0.0017` bits).

### 3.4 Observed vs. Chain-Rule Control Fusion-Weight Sweep (`sweep_fusion_weights`)

Comparing observed LingBot attribution shares (log-linear sweep `w · ℓ_ling + (1 - w) · ℓ_ast`) against the expected chain-rule rescaling control `M_V(w) = (0.5348 · w) / (0.5348 · w + 0.4652 · (1 - w))`:

| Weight `w` (LingBot) | Expected `M_V(w)` | Observed LingBot | Observed AST | Residual (`Obs - Exp`) |
| :---: | :---: | :---: | :---: | :---: |
| `0.00` | `0.0000` | `0.0000` | `1.0000` | `0.0000` |
| `0.10` | `0.1133` | `0.1356` | `0.8644` | `+0.0224` |
| `0.25` | `0.2770` | `0.3200` | `0.6800` | `+0.0430` |
| `0.50` | `0.5348` | **`0.5854`** | `0.4146` | **`+0.0506`** |
| `0.75` | `0.7752` | `0.8090` | `0.1910` | `+0.0338` |
| `0.90` | `0.9119` | `0.9270` | `0.0730` | `+0.0152` |
| `1.00` | `1.0000` | `1.0000` | `0.0000` | `0.0000` |

- The observed share tracks the chain-rule curve closely—demonstrating that **gradient rescaling explains the majority of the shift**—while remaining consistently **`+1.5` to `+5.1` pp above** expected at every interior weight (`0 < w < 1`), peaking at `w = 0.50` (`+0.0506`). *(Note: baseline masses were taken from Bagging probability averaging while the sweep uses log-linear Boosting-mode weighting.)*

---

## 4. Updated Dual-Backbone Visualizations

![SHR v0.2.0 Fusion Diagnostics](figures_ensemble/fig9_fusion_v02_diagnostics.png)
*Figure 2: Fusion-aware SHR v0.2.0 diagnostics (`ensemble_shr_v02_fusion_diagnostics.png`): (left) observed vs. expected chain-rule fusion-weight sweep; (center) branch removal predictive dependence; (right) 24-layer effective routing depth (`D_eff`) across Bagging, Boosting, and Stacking.*

![24-Layer Routing Shift Across Ensembles](figures_ensemble/fig8_routing_shift.png)
*Figure 3: 24-layer SHR routing shift (`L0–L11` LingBot-ViT vs. `L12–L23` AST AudioSet) across Bagging, Boosting, and Stacking.*

![Bagging ACFG](figures_ensemble/fig1_acfg_bagging.png)
*Figure 4: Dual-backbone 24-layer ACFG for `Bagging` (`Fold 2`), showing the `[L0, L12]` cross-modal bottleneck.*

![Bagging Signal Flow Decomposition](figures_ensemble/fig2_flow_bagging.png)
*Figure 5: `Bagging` cluster-to-layer propagation, 24-layer causal signal flow, and Attention vs. MLP decomposition.*

![Boosting ACFG](figures_ensemble/fig3_acfg_boosting.png)
*Figure 6: Dual-backbone 24-layer ACFG for `Boosting` (`Fold 2`), showing the routing shift to AST layers `[L12, L13]` (`61.6%` AST mass).*

![Boosting Signal Flow Decomposition](figures_ensemble/fig4_flow_boosting.png)
*Figure 7: `Boosting` cluster-to-layer propagation, 24-layer causal signal flow, and Attention vs. MLP decomposition.*

![Stacking ACFG](figures_ensemble/fig5_acfg_stacking.png)
*Figure 8: Dual-backbone 24-layer ACFG for `Stacking` (`Fold 2`), showing near-symmetric `49.0% / 51.0%` cross-modal attribution.*

![Stacking Signal Flow Decomposition](figures_ensemble/fig6_flow_stacking.png)
*Figure 9: `Stacking` cluster-to-layer propagation, 24-layer causal signal flow, and Attention vs. MLP decomposition.*

---

## 5. Key Takeaways for Springer Manuscript Drafting

1. **Complementary Multimodal Discrimination:** Equal-weight Bagging achieves **`0.9189` Macro ROC-AUC** (`+2.68` pp over LingBot-ViT; `+1.27` pp over AST).
2. **Separating Scaling from True Redistribution:** The scalar fusion-weight sweep proves that gradient rescaling drives the gross trend, while a persistent **`+1.5`–`+5.1` pp** residual favors `LingBot-ViT` across all interior weights.
3. **Interventions Reveal Hidden Dependence:** Despite Stacking's ~50/50 attribution mass, branch removal shows **`2.2×` stronger predictive dependence on `LingBot-ViT`** (`0.2083` vs. `0.0938` accuracy drop), validating the need for intervention-backed fusion interpretability.
