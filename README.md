# Spectral Harmonic Routing (SHR) — Voice Pathology Classification & Mechanistic Auditing

<p align="center">
  <img src="assets/spectral_routing_banner.svg" alt="Spectral Harmonic Routing (SHR v0.2.0) Pipeline" width="100%"/>
</p>

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B%20(CUDA%2012.6)-ee4c2c.svg)](pyproject.toml)
[![SHR Package](https://img.shields.io/pypi/v/SpectralHarmonicRouting?label=shr)](https://pypi.org/project/SpectralHarmonicRouting/)

Official experiment repository accompanying the manuscript:

> **Spectral Harmonic Routing for interpretable voice pathology classification: Intervention-validated attribution, causal flow graphs, and multimodal Transformer auditing**

This repository provides the full reproducible pipeline for four-class laryngeal pathology classification (`Chordektomie`, `Laryngitis`, `Rekurrensparese`, and `healthy`) from sustained-vowel microphone recordings in the Saarbrücken Voice Database (SVD), dual-backbone evaluation across Vision (`LingBot-ViT`) and Audio (`AST`) Transformers, multimodal ensemble fusion, and mechanistic interpretability auditing using **`shr v0.2.0`** ([PyPI](https://pypi.org/project/SpectralHarmonicRouting/) | [GitHub](https://github.com/Sree14hari/shr-python)).

---

## Repository Structure

```text
SpectralRouting/
├── Data.ipynb                        # Stage 1–4: deduplication, conditioning, augmentation, RGB Mel PNGs
├── LingBotVision.ipynb               # 5-fold patient-stratified training for LingBot-ViT (vit_small)
├── Train_AST_5Fold.ipynb             # 5-fold patient-stratified training for AST (AudioSet-pretrained)
├── Acoustic_FCSMOTE_Boosting.ipynb   # Auxiliary tabular acoustic baseline (FC-SMOTE)
├── SHR_Benchmark_AllModels.ipynb     # SHR v0.2.0: IVSR, biomarkers, edge causal ACFG, faithfulness & latency
├── Ensemble_SHR_Flow_Trends.ipynb    # Multimodal ensembles & 24-layer fusion-aware SHR v0.2.0 auditing
├── packages/shr/                     # Local copy of the SpectralHarmonicRouting (shr v0.2.0) package
├── runs/                             # Saved CSV/JSON metrics, OOF predictions, and benchmark outputs
├── figures*/                         # Generated publication and diagnostic figures
├── pyproject.toml                    # Environment dependencies (managed with uv)
└── uv.lock                           # Locked dependency versions for exact reproduction
```

Raw datasets (`Data/`), generated splits/spectrograms (`SVD_Split/`, `SVD_MelSpectrograms_MultiPitch/`), and model checkpoints (`*.pt`) are excluded via `.gitignore`.

---

## Environment Setup

This project uses [`uv`](https://docs.astral.sh/uv/) with Python `3.11–3.12` and CUDA 12.6 PyTorch wheels:

```bash
git clone https://github.com/Sree14hari/SpectralRouting.git
cd SpectralRouting
uv sync
```

Install the standalone `shr` library independently if needed:

```bash
pip install SpectralHarmonicRouting==0.2.0
```

**Reference hardware / environment used for reported runs:** NVIDIA GeForce RTX 4050 Laptop GPU, Python `3.11.14`, PyTorch `2.14.1+cu126`, `transformers 5.26.0`, `librosa 0.11.0`, `soundfile 0.14.0`, `scikit-learn 1.9.1`.

---

## Dataset Preparation

1. Download the publicly available **Saarbrücken Voice Database (SVD)** from Saarland University:  
   https://stimmdatenbank.coli.uni-saarland.de/
2. Place speech WAV recordings for the four target classes under:
   ```text
   Data/
   ├── healthy/<patient_id>/speech/*.wav
   ├── Chordektomie/<patient_id>/speech/*.wav
   ├── Laryngitis/<patient_id>/speech/*.wav
   └── Rekurrensparese/<patient_id>/speech/*.wav
   ```
   Electroglottography (EGG) files are automatically excluded at ingestion.

---

## Reproducing the Experiments

All random seeds are fixed to `seed = 42` (`42 + fold` for fold-level training). Run the notebooks in order:

1. **`Data.ipynb`** — Performs SHA-256 audio deduplication (Union-Find) and label-conflict removal (`351` eligible patients), undersamples `healthy` controls (`150 → 67`; `268` curated patients, `3,743` WAVs), creates a leak-free 70:15:15 patient split, conditions waveforms (`16 kHz`, 30 Hz high-pass, `-45 dB` trim, `-23 dBFS` RMS normalization; `3,739` succeeded, 4 short `/i/` files excluded for `P000596`), applies training-only augmentation (`9,869` WAVs → `12,492` train WAVs), and builds `3,974` multi-pitch three-channel RGB Mel spectrograms (`267` active patients).
2. **`LingBotVision.ipynb`** — Trains `LingBot-ViT` (`vit_small`, 12 blocks, `14 × 14` patches) under patient-stratified 5-fold cross-validation with two-phase fine-tuning, Mixup, SpecAugment, and EMA (`decay = 0.99`).
3. **`Train_AST_5Fold.ipynb`** — Trains `MIT/ast-finetuned-audioset-10-10-0.4593` (12 blocks, positional embeddings cropped to `256` frames / `12 × 25` patches) under patient-stratified 5-fold cross-validation with layer-wise LR decay (`0.8`), Mixup, SpecAugment, and EMA (`decay = 0.999`).
4. **`Acoustic_FCSMOTE_Boosting.ipynb`** *(optional baseline)* — Trains the auxiliary tabular acoustic model used in the three-way ensemble comparison.
5. **`SHR_Benchmark_AllModels.ipynb`** — Runs `shr v0.2.0` on the best checkpoints (`lingbot_vit_fold2` and `ast_audioset_fold4`): layerwise/patch SHR, IVSR, band-width-normalized biomarker attribution + matched-energy noise controls, sub-module edge-level causal ACFG, layer ablations, activation patching, faithfulness AUC, and runtime benchmarking.
6. **`Ensemble_SHR_Flow_Trends.ipynb`** — Evaluates matched 5-fold OOF ensembles (`n = 267` speakers) and runs 24-layer fusion-aware SHR v0.2.0 auditing (JSD, chain-rule fusion-weight sweep, and branch-removal dependence on `Fold 2`).

---

## Key Verified Results

All numbers below come directly from the saved CSV/JSON outputs in `runs/`.

### Single-Backbone & Multimodal Ensemble Performance

| Model / Ensemble | Evaluation Set | Patient Acc | Macro-F1 | Macro ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| `LingBot-ViT` (mean-logit pooling) | OOF (`n = 267`) | `0.7491` | `0.7398` | `0.8918` |
| `AST` raw (mean-probability pooling) | OOF (`n = 268`) | `0.7164` | `0.7075` | `0.9002` |
| `LingBot-ViT` (single, matched) | OOF (`n = 267`) | `0.7453` | `0.7351` | `0.8921` |
| `AST` AudioSet (single, matched) | OOF (`n = 267`) | `0.7079` | `0.6981` | `0.9062` |
| **Bagging (`LingBot + AST`)** | OOF (`n = 267`) | `0.7303` | `0.7174` | **`0.9189`** |
| Boosting (`LingBot + AST`) | OOF (`n = 267`) | `0.7228` | `0.7073` | `0.9138` |
| Stacking (`LingBot + AST`) | OOF (`n = 267`) | `0.7228` | `0.7086` | `0.9028` |

### SHR v0.2.0 Mechanistic Auditing & Faithfulness (`N = 15`)

| Metric | `lingbot_vit_fold2` | `ast_audioset_fold4` |
| :--- | :---: | :---: |
| Raw SHR top-2 layers (mass) | `[0, 1]` (`0.4884`) | `[0, 1]` (`0.4478`) |
| IVSR (`product`) top-2 layers (mass) | `[0, 1]` (`0.4988`) | **`[1, 0]` (`0.5813`)** |
| Effective depth $D_{\text{eff}}$ (raw → IVSR) | `7.26` → `7.00` | `8.05` → **`6.38`** |
| Top-2 biomarker ranks at `L0` (per-patch) | `F0` (`0.0804`), `harmonics` (`0.0481`) | `F0` (`0.0594`), `harmonics` (`0.0506`) |
| Dominant sub-module edge ($E_e$) | `L11.attn -> L11.resid` (`2.9121`) | `L0.mlp -> L0.resid` (`2.0893`) |
| Faithfulness Gap (`Ins - Del`, SHR) | **`+0.0976`** | **`+0.0165`** |
| Runtime speedup vs. 20-step IG | **`61.3×`** (`0.0073 s`) | **`22.2×`** (`0.0283 s`) |

In `Fold 2` ensemble auditing, branch removal in **Stacking** caused a **`2.2×` larger** accuracy drop when removing `LingBot-ViT` (`0.2083`) than `AST` (`0.0938`), despite nearly balanced raw attribution (`48.98%` vs. `51.02%`).

---

## Companion Package & Saved Outputs

- **Standalone package:** `SpectralHarmonicRouting` (`shr v0.2.0`) — https://github.com/Sree14hari/shr-python | https://pypi.org/project/SpectralHarmonicRouting/
- **Saved result CSVs:** Located under `runs/lingbot_vit_4class_5fold_v4/`, `runs/ast_4class_5fold_v4/`, `runs/shr_flow_benchmark/`, and `runs/ensemble_shr_flow/`.

---

## Citation

If you use this repository or the `shr` library in your research, please cite the accompanying manuscript (full bibliographic details will be updated upon publication) and the `SpectralHarmonicRouting` package (`v0.2.0`).

---

## Acknowledgments

We gratefully acknowledge the Institute of Phonetics at Saarland University for providing public access to the Saarbrücken Voice Database (SVD).
