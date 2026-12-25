# Spectral Harmonic Routing (SHR v0.2.0) & Acoustic Causal Flow Benchmark Across Vision and Audio Transformers

**Technical Reference for Springer Journal Manuscript Preparation**  
**Source Notebook:** `SHR_Benchmark_AllModels.ipynb`  
**Framework:** `shr` (`v0.2.0`, `SpectralHarmonicRouting` — `UniversalSHRAnalyzer`, IVSR, Biomarker-Conditioned Routing, Sub-Module Edge-Level Causal ACFG, Depth-Normalized Entropy, Signal Flow, Causal Ablation, Faithfulness)  
**Output Directory:** `runs/shr_flow_benchmark/`  
**Frequency Range:** `20.0–8,000.0 Hz` | **Random Seed:** `42`

---

## 1. Overview & Mechanistic Interpretability Protocol

`SHR_Benchmark_AllModels.ipynb` evaluates **Spectral Harmonic Routing (SHR v0.2.0)**—a biomarker-conditioned, intervention-validated mechanistic interpretability framework—on the best patient-independent cross-validation checkpoints of two distinct 12-layer Transformer architectures:
1. **`lingbot_vit_fold2`** (`runs/lingbot_vit_4class_5fold_v4/best_lingbot_fold2.pt`): Vision Transformer (`vit_small`, `embed_dim = 384`, `196` spatial patches on `224 × 224` Multi-Pitch RGB Mel spectrograms; `14 × 14` token grid).
2. **`ast_audioset_fold4`** (`runs/ast_4class_5fold_v4/best_ast_fold4.pt`): Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`, `hidden_size = 768`, `12 × 25 = 300` patch grid on 16 kHz FBank spectrograms).

Best folds are selected automatically via `S = PatF1 + 0.25 · PatAcc` (`select_best_fold`). For each model, the benchmark executes:
1. **Layerwise & Patch-Level SHR Attribution** (`compute_patch_routing_scores`, global and class-conditional).
2. **Depth-Normalized Routing Entropy & Effective Depth** (`H_norm = H / log2(L)`, `D_eff = 2^H`).
3. **Intervention-Validated Spectral Routing (IVSR):** Combines attribution `S_l` with per-layer target-class logit intervention effect `C_l(x) = |z_q(x) - z_q^(-l)(x)|` into `R_l* = (S_l · C_l) / Σ_j (S_j · C_j)` (with explicit zero-denominator handling and `product` / `geometric` / `sum` comparisons).
4. **Biomarker-Conditioned Spectral Routing & Matched-Energy Noise Control:** Maps `F0`, `harmonics`, `formants`, and `noise` masks `B_{k,p}` to the model's exact token grid, reporting both raw and **band-width-normalized (per-patch)** attribution `R_{k,l} / |B_k|`, validated against `zero` vs. `matched_energy_noise` perturbations (`n = 32` samples).
5. **Sub-Module Edge-Level Causal ACFG (`compute_submodule_edge_effects`):** Measures causal edge intervention effect `E_e = E_x[z_q(x) - z_q(x; do(e ← e'))]` independently on each layer's `attn` and `mlp` residual output edges.
6. **Data-Driven Acoustic Patch Clustering, Signal Flow, Causal Ablation & Faithfulness Benchmark** (`n = 15` validation samples against `Vanilla Grad`, `Integrated Gradients (20 steps)`, `Grad-CAM`, and `Grad-CAM++`).

---

## 2. Cross-Model SHR v0.2.0, IVSR & Causal Ablation Summary

Both 12-layer Transformers exhibit strong **early-layer spectral routing bottlenecks**, while **IVSR** refines layer ranking by incorporating measured causal logit sensitivity:

| Metric | `lingbot_vit_fold2` | `ast_audioset_fold4` |
| :--- | :---: | :---: |
| **Transformer Layers (`L`)** | 12 | 12 |
| **Raw SHR Top-2 Layers / Mass** | `[0, 1]` / **0.4884** (48.8%) | `[0, 1]` / **0.4478** (44.8%) |
| **IVSR (`product`) Top-2 Layers / Mass** | `[0, 1]` / **0.4988** (49.9%) | **`[1, 0]` / 0.5813 (58.1%)** |
| **Raw SHR Entropy `H` / `H_norm` / `D_eff`** | `2.8591` / `0.7975` / `7.26` | `3.0098` / `0.8396` / `8.05` |
| **IVSR `H_norm` / `D_eff`** | `0.7832` / `7.00` | **`0.7461` / `6.38`** |
| **Spearman ρ(`S_l`, `C_l`)** | `0.3427` | **`0.5315`** |
| **IVSR Zero Denominator** | `False` | `False` |
| **Optimal Patch Clusters (`K`) / Silhouette** | `2` / `0.5013` | `2` / **`0.6816`** |
| **Outlier Patches** | 25 (of 196) | 63 (of 300) |
| **Baseline Accuracy (`n = 160` samples)** | 0.7063 | 0.6625 |
| **Top-2 Layer Ablation Drop** | **0.6063** | **0.6625** (total collapse) |
| **Bottom-2 Layer Ablation Drop** | 0.5313 | **0.0688** |
| **Random-2 Control Drop (3 trials)** | 0.5396 | 0.2271 |
| **Max Activation Patching Effect (Layer)** | `1.0753` (`L0`) | **`1.7495`** (`L0`) |
| **Max Single-Layer Bypass Drop (Layer)** | `0.6063` (`L0`) | **`0.6375` (`L1`)** |
| **Max Sub-Module Edge (`E_e`)** | **`L11.attn → L11.resid` (`2.9121`)** | **`L0.mlp → L0.resid` (`2.0893`)** |
| **Attention / MLP Causal Share** | `0.5502` / `0.4498` | `0.5419` / `0.4581` |
| **SHR Runtime (sec / sample)** | **0.0073 s** (**61.3× faster** than IG20) | **0.0283 s** (**22.2× faster** than IG20) |
| **Integrated Gradients (20-step) Runtime** | 0.4480 s | 0.6292 s |

**Key IVSR Finding (AST):** Raw SHR ranked `L0` (`0.263`) above `L1` (`0.185`), even though `L1` has **2× the causal logit intervention effect** (`C_1 = 1.801` vs. `C_0 = 0.894`) and matches `Bypass_Max_Layer = 1` (`0.6375` drop). IVSR corrects the bottleneck ordering to **`[1, 0]`**, increases Top-2 mass from **`0.4478` → `0.5813`**, and sharpens effective routing depth from **`8.05` → `6.38` layers**.

---

## 3. Biomarker-Conditioned Routing & Controlled Perturbation (`v0.2.0`)

### 3.1 Per-Patch Normalized Biomarker Attribution (`R_{k,l} / |B_k|`)
Normalizing by active patch count (`n_patches`) eliminates band-width confounding from wider regions (e.g., `formants` covering `112`–`175` patches vs. `F0` covering `14`–`25`). **Both architectures identically rank `F0` #1 and `harmonics` #2 at `L0`**:

| Biomarker | `lingbot_vit_fold2` (`n_patches`) | `L0` Share | `L1` Share | `ast_audioset_fold4` (`n_patches`) | `L0` Share | `L1` Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F0`** | 14 | **`0.0804`** | `0.0561` | 25 | **`0.0594`** | `0.0400` |
| **`harmonics`** | 28 | `0.0481` | `0.0373` | 25 | `0.0506` | `0.0343` |
| **`formants`** | 112 | `0.0412` | `0.0323` | 175 | `0.0454` | `0.0309` |
| **`noise`** | 42 | `0.0322` | `0.0264` | 50 | `0.0456` | `0.0310` |

- On `ast_audioset_fold4`, **`F0` and `harmonics` persist deeper (`L0–L9`)**, whereas `noise` decays sharply after `L3`.
- On `lingbot_vit_fold2`, all four bands decay smoothly from `L0` to `L10`.

### 3.2 Multi-Sample Perturbation Control (`zero` vs. `matched_energy_noise`, `n = 32`)

| Biomarker | Model | `zero_drop` (mean ± std) | `matched_energy_noise` (mean ± std) | `specificity_delta` |
| :--- | :--- | :---: | :---: | :---: |
| **`F0`** | `lingbot_vit_fold2` | `0.670 ± 0.459` | `0.599 ± 0.359` | **`+0.071`** |
| **`harmonics`** | `lingbot_vit_fold2` | `0.563 ± 0.444` | `0.455 ± 0.375` | **`+0.108`** |
| **`noise`** | `lingbot_vit_fold2` | `0.529 ± 0.454` | `0.733 ± 0.456` | `-0.204` |
| **`formants`** | `lingbot_vit_fold2` | `1.481 ± 1.045` | `1.842 ± 0.984` | `-0.361` |
| **`F0`** | `ast_audioset_fold4` | `0.282 ± 0.370` | `0.477 ± 0.344` | `-0.195` |
| **`harmonics`** | `ast_audioset_fold4` | `0.322 ± 0.302` | `0.431 ± 0.341` | `-0.108` |
| **`noise`** | `ast_audioset_fold4` | `0.122 ± 0.203` | `0.437 ± 0.290` | `-0.315` |
| **`formants`** | `ast_audioset_fold4` | `0.900 ± 0.686` | `0.894 ± 0.629` | `+0.006` |

- On `lingbot_vit_fold2`, **`harmonics` (`+0.108`)** and **`F0` (`+0.071`)** exhibit positive specificity (zeroing degrades target logits more than energy-matched noise). On `ast_audioset_fold4`, injected matched-energy noise disrupts predictions more than zeroing across `F0`, `harmonics`, and `noise`.

---

## 4. Sub-Module Edge-Level Causal Flow & ACFG Visualizations

Intervening independently on each block's `attn` and `mlp` residual output edges reveals **distinct architectural regimes**:
- **`ast_audioset_fold4` (Front-Loaded Audio Pathway):** Dominated by **`L0.mlp` (`2.089`)** and **`L2.attn` (`1.297`)**, decaying rapidly across `L3–L11` (`≤ 0.59`).
- **`lingbot_vit_fold2` (Dual-Stage Vision Pathway):** Early **`L0.mlp`**, followed by a strong second wave in **deep attention edges** peaking at **`L11.attn` (`2.912`)**, `L10.attn`, `L5.attn`, and `L7.attn`.

![SHR v0.2.0 Diagnostics: IVSR, Per-Patch Biomarker Heatmap, and Sub-Module Edge Effects](figures_shr/fig6_shr_v02_diagnostics.png)
*Figure 1: Cross-model SHR v0.2.0 diagnostics (`shr_v02_diagnostic_plots.png`): (left) Raw SHR (`S_l`) vs. normalized intervention effect (`C_l`) vs. IVSR (`R_l*`); (center) band-width-normalized biomarker-by-layer matrix (`R_{k,l} / |B_k|`); (right) sub-module `Attn` vs. `MLP` causal edge effects (`E_e`).*

![Effective Routing Depth and Fusion-Weight Chain-Rule Control](figures_shr/fig7_shr_v02_entropy_fusion.png)
*Figure 2: Effective routing depth (`D_eff = 2^H`) comparing raw SHR vs. IVSR (left), and the illustrative scalar fusion-weight chain-rule control curve `M_V(w)` anchored at `0.5348 / 0.4652` (right).*

![ACFG for LingBot-ViT Fold 2](figures_shr/fig1_acfg_lingbot.png)
*Figure 3: Acoustic Causal Flow Graph (ACFG) and layerwise SHR attribution for `lingbot_vit_fold2`.*

![Signal Flow for LingBot-ViT Fold 2](figures_shr/fig2_signal_flow_lingbot.png)
*Figure 4: `lingbot_vit_fold2` cluster-to-layer signal propagation, layer-to-layer causal flow, and Attention vs. MLP decomposition.*

![ACFG for AST AudioSet Fold 4](figures_shr/fig3_acfg_ast.png)
*Figure 5: Acoustic Causal Flow Graph (ACFG) and layerwise SHR attribution for `ast_audioset_fold4`.*

![Signal Flow for AST AudioSet Fold 4](figures_shr/fig4_signal_flow_ast.png)
*Figure 6: `ast_audioset_fold4` cluster-to-layer propagation, layer-to-layer causal flow, and Attention vs. MLP decomposition.*

---

## 5. Faithfulness Benchmark & Cross-Model Causal Sweeps

Over `N = 15` validation samples per model, **SHR achieves the highest Faithfulness Gap (`Insertion AUC - Deletion AUC`) on both architectures**:

| Attribution Method | `lingbot_vit_fold2` Del (↓) | `lingbot_vit_fold2` Ins (↑) | `lingbot_vit_fold2` Gap (↑) | `ast_audioset_fold4` Del (↓) | `ast_audioset_fold4` Ins (↑) | `ast_audioset_fold4` Gap (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SHR (Ours)** | 0.2666 ± 0.1470 | 0.3652 ± 0.1480 | **+0.0987** | **0.3902 ± 0.1128** | **0.4067 ± 0.1284** | **+0.0165** |
| **Grad-CAM** | **0.2390 ± 0.1850** | 0.3208 ± 0.2561 | +0.0818 | 0.5041 ± 0.1096 | 0.3189 ± 0.1764 | -0.1852 |
| **Grad-CAM++** | **0.2390 ± 0.1850** | 0.3208 ± 0.2561 | +0.0818 | 0.5041 ± 0.1096 | 0.3189 ± 0.1764 | -0.1852 |
| **Vanilla Grad** | 0.3532 ± 0.2292 | **0.3700 ± 0.1972** | +0.0168 | 0.5117 ± 0.0838 | 0.2888 ± 0.1478 | -0.2229 |
| **Integrated Grad** | 0.4049 ± 0.2245 | 0.3363 ± 0.1936 | -0.0686 | 0.5004 ± 0.0904 | 0.3192 ± 0.1318 | -0.1812 |

![Cross-Model SHR Causal Ablation, Faithfulness, and Sweep Benchmarks](figures_shr/fig5_shr_benchmark_plots.png)
*Figure 7: Cross-model SHR benchmark: (top-left) Top-2 vs. Bottom-2 vs. Random-2 causal layer ablation; (top-right) Faithfulness Gap comparison; (bottom-left) Activation patching mediation sweep; (bottom-right) Single-layer bypass ablation sweep.*

---

## 6. Key Takeaways for Springer Manuscript Drafting

1. **IVSR Sharpens Causal Bottlenecks:** Combining attribution `S_l` with measured intervention sensitivity `C_l` re-ranks AST's bottleneck to `[L1, L0]` (matching single-layer bypass), boosting Top-2 mass from `0.448` to `0.581` and reducing effective routing depth from `8.05` to `6.38` layers.
2. **Per-Patch Biomarker Convergence:** After band-width normalization, both vision (`lingbot_vit_fold2`, `0.0804`) and audio (`ast_audioset_fold4`, `0.0594`) Transformers prioritize **`F0`** and **`harmonics`** at `L0`, with `F0`/harmonics persisting deeper in AST (`L0–L9`).
3. **Distinct Sub-Module Edge Regimes:** Sub-module edge patching distinguishes front-loaded AST processing (`L0.mlp` = `2.089`, `L2.attn` = `1.297`) from dual-stage LingBot processing (early `L0.mlp` plus deep `L11.attn` = `2.912`).
4. **Superior Faithfulness & Speed:** SHR achieves the highest Insertion–Deletion Faithfulness Gap (`+0.0987` on LingBot-ViT; `+0.0165` on AST) while running **22.2× to 61.3× faster** than 20-step Integrated Gradients.
