# SpectralRouting Data Curation, Preprocessing, Augmentation, and Multi-Pitch RGB Mel Spectrogram Pipeline

**Technical Reference for Springer Journal Manuscript Preparation**  
**Source Notebook:** `Data.ipynb`  
**Random Seed:** `42` (deterministic across undersampling, patient splitting, augmentation, and spectrogram pairing)

---

## 1. Overview & End-to-End Pipeline Architecture

The `Data.ipynb` notebook implements a four-stage, strictly **patient-independent** data preparation pipeline for automated laryngeal pathology classification from sustained vowel acoustics. The pipeline transforms raw multi-utterance recordings from four diagnostic categories (`healthy`, `Chordektomie`, `Laryngitis`, and `Rekurrensparese`) into leak-free, class-balanced, 224 × 224 3-channel RGB Mel spectrogram images (`SVD_MelSpectrograms_MultiPitch/`).

Every stage enforces explicit integrity assertions—covering SHA-256 audio deduplication, zero patient-ID overlap across splits, training-only augmentation isolation, and cross-split image hash verification—ensuring that downstream deep learning models are evaluated strictly on unseen speakers.

![SpectralRouting End-to-End Data Preparation Pipeline](figures/fig1_pipeline_architecture.png)
*Figure 1: Four-stage patient-independent data preparation pipeline implemented in `Data.ipynb`, showing cohort filtering, acoustic standardization, training-only augmentation, and multi-pitch RGB Mel spectrogram synthesis.*

---

## 2. Stage 1: Cohort Curation & Patient-Independent Splitting

### 2.1 Raw Data Ingestion & EGG Exclusion
Raw recordings are ingested from `Data/<class>/<patient_id>/speech/*.wav` across four target classes:
- `healthy` (normophonic control speakers)
- `Chordektomie` (post-cordectomy vocal fold resection)
- `Laryngitis` (inflammatory laryngeal pathology)
- `Rekurrensparese` (recurrent laryngeal nerve paralysis / vocal fold paresis)

Electroglottography (EGG) recordings (files containing `egg` in the filename stem, case-insensitive) are excluded so that only acoustic microphone speech signals enter the pipeline. Each retained WAV file is read in `float32` format and hashed via SHA-256 over `(sample_rate, shape, raw_pcm_bytes)`.

### 2.2 Hash-Based Deduplication & Conflict Resolution
To prevent implicit speaker leakage caused by duplicate patient folders or patients recorded under multiple diagnostic labels:
1. **Duplicate Folder Merging (Union-Find):** Folders sharing identical SHA-256 audio hashes are merged using a disjoint-set (Union-Find) structure. This merged **1 duplicate folder link**, reducing the raw cohort from 353 to 352 unique patient identities:
   - `healthy`: 150 patients (2,100 recordings)
   - `Rekurrensparese`: 108 patients (1,503 recordings)
   - `Laryngitis`: 54 patients (756 recordings)
   - `Chordektomie`: 41 patients (574 recordings)
2. **Multi-Label Conflict Removal:** Patients appearing under more than one diagnostic label are identified and removed. **1 conflicting patient** was removed, leaving **351 eligible patients** (`healthy`: 150, `Rekurrensparese`: 107, `Laryngitis`: 53, `Chordektomie`: 41).

### 2.3 Healthy Class Undersampling & Stratified 70:15:15 Split
Because healthy speakers substantially outnumber individual pathology cohorts (150 vs. 41–107), `healthy` is randomly undersampled (`SEED = 42`) to the rounded mean patient count of the three pathological classes:

$$\text{Target}_{\text{healthy}} = \operatorname{round}\left(\frac{41 + 53 + 107}{3}\right) = \operatorname{round}(67.00) = 67 \text{ patients}$$

This yields a curated cohort of **268 patients** and **3,743 acoustic recordings** (14 utterances per patient on average: 12 sustained vowel-pitch tasks `{a, i, u} × {n, h, l, lhl}`, plus `iau` and `sentence`). Within each class, patient IDs are shuffled (`np.random.default_rng(42)`) and partitioned **70% train / 15% validation / 15% test** at the patient level, assigning all recordings of a given patient exclusively to one split.

| Class | Eligible Patients (Pre-Undersample) | Curated Patients | Train Patients (70%) | Val Patients (15%) | Test Patients (15%) | Train WAVs | Val WAVs | Test WAVs | Total WAVs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **healthy** | 150 | 67 | 47 | 10 | 10 | 658 | 140 | 140 | 938 |
| **Chordektomie** | 41 | 41 | 29 | 6 | 6 | 406 | 84 | 84 | 574 |
| **Laryngitis** | 53 | 53 | 37 | 8 | 8 | 518 | 112 | 112 | 742 |
| **Rekurrensparese** | 107 | 107 | 75 | 16 | 16 | 1,041 | 224 | 224 | 1,489 |
| **Total** | **351** | **268** | **188** | **40** | **40** | **2,623** | **560** | **560** | **3,743** |

**Leakage Verification:** Set-disjointness assertions confirm **0 patient overlap** across Train–Val, Train–Test, and Val–Test boundaries.

![Cohort Undersampling, Patient Split, and Training-Only Balancing](figures/fig2_cohort_and_split_distribution.png)
*Figure 2: (a) Patient cohort counts before and after healthy undersampling; (b) Patient-independent 70:15:15 split across all four classes; (c) Training-only recording expansion from 2,623 to 12,492 WAV files while keeping validation and test splits untouched.*

---

## 3. Stage 2: Acoustic Signal Preprocessing

All 3,743 WAV files in `SVD_Split/` are backed up verbatim to `SVD_Raw_Backup/` before undergoing a standardized, deterministic 8-step acoustic conditioning pipeline and being written atomically as 24-bit PCM mono WAVs (`PCM_24`):

1. **Mono Conversion & Initial Validation:** Multi-channel signals (if any) are averaged to mono `float32`. Signals are validated for positive sample rate, non-empty finite values, minimum duration ($\ge 0.25\text{ s}$), and non-silence ($\max |y| \ge 10^{-7}$).
2. **DC Offset Removal (Primary):** Mean subtraction ($y \leftarrow y - \bar{y}$) eliminates hardware bias.
3. **High-Quality Resampling:** All recordings (100% originally sampled at **50,000 Hz**, 1 channel) are resampled to **16,000 Hz** using `librosa.resample(..., res_type="soxr_hq")`.
4. **Zero-Phase High-Pass Filtering:** A 4th-order Butterworth high-pass filter with cutoff $f_c = 30\text{ Hz}$ (`scipy.signal.butter(..., output="sos")` + `sosfiltfilt`) removes sub-glottal rumble, breath pops, and low-frequency electrical hum without phase distortion.
5. **Boundary Silence Trimming:** Leading and trailing silence is trimmed at `-45 dB` (`librosa.effects.trim(..., top_db=45, frame_length=512, hop_length=128)`) with a **0.10 s** (`1,600` samples) safety margin preserved on both ends. If trimming reduces duration below `0.25 s`, the untrimmed signal is retained.
6. **DC Offset Removal (Secondary):** Re-centering after filtering and trimming.
7. **Peak-Safe RMS Normalization:** Signals are normalized to **$-23.0\text{ dBFS}$** target RMS ($\text{RMS}_{\text{target}} = 10^{-23/20} \approx 0.07079$), bounded by a hard peak ceiling of **$0.98$** ($\text{gain} = \min(\text{desired\_gain}, 0.98 / \max|y|)$) to guarantee zero clipping.
8. **Post-Write Verification:** Each temporary file is re-read and validated before replacing the target WAV.

### 3.1 Preprocessing Outcome & Quantitative Impact
- **Success Rate:** **3,739 / 3,743** recordings succeeded (`99.89%`).
- **Excluded Recordings (4 failures):** All 4 failures belonged to validation patient `P000596` (`Rekurrensparese`: `P000596_i_h.wav`, `P000596_i_l.wav`, `P000596_i_lhl.wav`, `P000596_i_n.wav`), each failing with `"Recording too short"` ($< 0.25\text{ s}$). These were removed from `SVD_Split/metadata.csv` and logged in `preprocessing_errors.csv`, leaving **2,623 train**, **556 val**, and **560 test** recordings.
- **Cross-Split Audio Duplicate Audit:** Post-preprocessing SHA-256 verification on `SVD_Raw_Backup/` confirmed **0 duplicate recordings across splits**.

| Acoustic Metric (`n = 3,739`) | Before Preprocessing (Mean ± SD) | Before (Median [Min, Max]) | After Preprocessing (Mean ± SD) | After (Median [Min, Max]) |
| :--- | :---: | :---: | :---: | :---: |
| **Sampling Rate (Hz)** | 50,000 ± 0 | 50,000 [50,000, 50,000] | **16,000 ± 0** | 16,000 [16,000, 16,000] |
| **Duration (s)** | 3.427 ± 8.534 | 1.088 [0.252, 65.056] | **3.405 ± 8.458** | 1.088 [0.252, 65.056] |
| **RMS Level (dBFS)** | -16.302 ± 3.741 | -16.213 [-35.893, -5.599] | **-23.005 ± 0.106** | -23.000 [-27.332, -23.000] |
| **Peak Amplitude (dBFS)** | -6.018 ± 3.659 | -6.018 [-22.343, 0.000] | **-12.488 ± 3.349** | -13.185 [-18.623, -0.176] |
| **DC Offset** | -0.0004 ± 0.0079 | 0.0001 [-0.0919, 0.0058] | **0.0000 ± 0.0000** | 0.0000 [-0.0000, 0.0000] |
| **Clipping (%)** | 0.0019 ± 0.0343 | 0.0000 [0.0000, 1.8244] | **0.0000 ± 0.0000** | 0.0000 [0.0000, 0.0000] |
| **Crest Factor (dB)** | 10.284 ± 3.455 | 9.579 [4.125, 27.078] | **10.517 ± 3.368** | 9.816 [4.377, 27.157] |

![Acoustic Preprocessing Impact](figures/fig3_preprocessing_impact.png)
*Figure 3: Quantitative acoustic normalization across all 3,739 recordings: (a) RMS stabilization at -23.0 dBFS; (b) Peak attenuation below the 0.98 ceiling eliminating all clipping; (c) Preservation of dynamic range (crest factor).*

---

## 4. Stage 3: Training-Only Audio Augmentation & Class Balancing

To mitigate class imbalance and improve generalization to microphone and ambient recording variations without contaminating evaluation metrics, audio augmentation is applied **exclusively to `SVD_Split/train/`**. Validation (`n = 556`) and test (`n = 560`) splits remain completely untouched.

### 4.1 Class-Balancing Target
With `MIN_AUGMENTATIONS = 2` and `BALANCE_CLASSES = True`, the per-class training target is derived from the largest original training class (`Rekurrensparese`: 1,041 recordings):

$$N_{\text{target}} = \max_c(N_{\text{train}, c}) \times (2 + 1) = 1,041 \times 3 = 3,123 \text{ recordings per class}$$

This generates **9,869 new augmented WAV files** (24-bit PCM, 16 kHz, peak-limited to $\le 0.98$), bringing the training split from 2,623 to **12,492 recordings** (3,123 per class) and the total audio corpus to **13,608 recordings**.

### 4.2 Acoustic Perturbation Suite
Each original training recording cycles through random permutations of six physically grounded acoustic perturbations:

| Augmentation Method | Physical / Acoustic Formulation | Parameter Range |
| :--- | :--- | :--- |
| **`gaussian_noise`** | Additive white Gaussian noise scaled to target SNR | $\text{SNR} \sim \mathcal{U}(25, 35)\text{ dB}$ |
| **`pink_noise`** | $1/\sqrt{f}$ spectral-shaped noise via RFFT/IRFFT scaled to target SNR | $\text{SNR} \sim \mathcal{U}(25, 35)\text{ dB}$ |
| **`random_gain`** | Uniform amplitude scaling $y \cdot 10^{g/20}$ | $g \sim \mathcal{U}(-3.0, +3.0)\text{ dB}$ |
| **`microphone_response`** | 2nd-order Butterworth high-shelf emphasis $y + (10^{g/20} - 1)\cdot \text{HPF}(y)$ | $f_c \sim \mathcal{U}(2000, 5000)\text{ Hz}$, $g \sim \mathcal{U}(-1.5, +1.5)\text{ dB}$ |
| **`temporal_shift`** | Left/right boundary crop up to $\min(20\text{ ms}, 1\%\text{ length})$ | $\Delta t \in [1\text{ sample}, 20\text{ ms}]$, dir $\in \{\text{left}, \text{right}\}$ |
| **`combined_noise_gain`** | Sequential `random_gain` followed by `gaussian_noise` | $g \sim \mathcal{U}(-3, +3)\text{ dB}$, $\text{SNR} \sim \mathcal{U}(25, 35)\text{ dB}$ |

### 4.3 Augmentation Distribution by Class & Method

| Class | Orig. Train | `combined_noise_gain` | `gaussian_noise` | `microphone_response` | `pink_noise` | `random_gain` | `temporal_shift` | Total Aug. | Final Train |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **healthy** | 658 | 421 | 394 | 406 | 412 | 413 | 419 | 2,465 | **3,123** |
| **Chordektomie** | 406 | 456 | 454 | 460 | 452 | 447 | 448 | 2,717 | **3,123** |
| **Laryngitis** | 518 | 422 | 444 | 429 | 437 | 440 | 433 | 2,605 | **3,123** |
| **Rekurrensparese** | 1,041 | 332 | 333 | 364 | 326 | 359 | 368 | 2,082 | **3,123** |
| **Total** | **2,623** | **1,631** | **1,625** | **1,659** | **1,627** | **1,659** | **1,668** | **9,869** | **12,492** |

---

## 5. Stage 4: Multi-Pitch Multi-Vowel 3-Channel RGB Mel Spectrograms

### 5.1 Phonetic Channel Mapping
To capture glottal and vocal-tract articulatory complementarity across sustained phonation, Stage 4 filters `metadata.csv` to the **12 sustained vowel-pitch utterances** (`11,662` recordings across `a`, `i`, `u` $\times$ `n`, `h`, `l`, `lhl`, excluding `iau` and `sentence`). Recordings are grouped by `(split, label, patient_id, pitch)`, and each pitch condition (`n` = normal, `h` = high, `l` = low, `lhl` = rising-falling) is encoded into a single **3-channel RGB image**:
- **Red Channel (R):** Vowel `/a/` (`a_<pitch>`) — open-jaw pharyngeal resonance
- **Green Channel (G):** Vowel `/i/` (`i_<pitch>`) — high-front palatal constriction
- **Blue Channel (B):** Vowel `/u/` (`u_<pitch>`) — high-back lip-rounded vocal tract

For each `(patient_id, pitch)` in `train`, the original vowel triplet produces one `"orig"` RGB image, and augmented vowel recordings are shuffled and cycled (`itertools.cycle`) up to `max_aug = max(|aug_a|, |aug_i|, |aug_u|)` to synthesize augmented RGB triplets without cross-patient or cross-pitch mixing.

### 5.2 Spectral Extraction & Image Synthesis Parameters
Each vowel channel is transformed independently using identical time-frequency parameters (`spectrogram_config.json`):
- **Sample Rate:** `16,000 Hz` (mono, minimum duration `0.25 s`)
- **STFT:** `n_fft = 512`, `win_length = 400` (`25 ms`), `hop_length = 160` (`10 ms`), `Hann` window, `center = True`
- **Mel Filterbank:** `n_mels = 128`, `fmin = 20 Hz`, `fmax = 8,000 Hz`, `power = 2.0`, `norm = "slaney"`
- **Dynamic Range Compression:** Power-to-dB (`ref = np.max`, `top_db = 80`), min-max normalized to $[0, 1]$ via $\operatorname{clip}((\text{Mel}_{\text{dB}} + 80)/80, 0, 1)$
- **Spatial Formatting:** Vertically flipped (`np.flipud`, placing low frequencies at the bottom), bilinearly resized (`Image.Resampling.BILINEAR`) to **224 × 224**, quantized to `uint8` ($[0, 255]$), stacked as `[R, G, B]`, and saved as lossless `PNG`.

### 5.3 Final Spectrogram Dataset Distribution & Integrity Audit
- **Total RGB Images Generated:** **3,974** (`train`: 3,658 | `val`: 156 | `test`: 160)
- **Pitch Coverage:** `n`: 994 | `h`: 999 | `l`: 992 | `lhl`: 989 (40 per pitch in `test`; 39 per pitch in `val`)
- **Missing-Vowel Errors (4):** Patient `P000596` (`val`, `Rekurrensparese`) could not form RGB triplets at pitches `n, h, l, lhl` due to the 4 short `/i/` recordings excluded in Stage 2, reducing `val` patients from 40 to 39 (total active patients in `SVD_MelSpectrograms_MultiPitch`: **267**).
- **Cross-Split Duplicate Image Check:** SHA-256 hashing of raw image bytes confirmed **0 cross-split duplicate images**.

| Class | Class Index (`class_mapping.json`) | Train (Orig / Aug / Total) | Val (Orig) | Test (Orig) | Total RGB Images | Active Patients (Train / Val / Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chordektomie** | `0` | 116 / 811 / **927** | **24** | **24** | **975** | 29 / 6 / 6 (41) |
| **Laryngitis** | `1` | 148 / 755 / **903** | **32** | **32** | **967** | 37 / 8 / 8 (53) |
| **Rekurrensparese** | `2` | 297 / 594 / **891** | **60** | **64** | **1,015** | 75 / 15 / 16 (106) |
| **healthy** | `3` | 188 / 749 / **937** | **40** | **40** | **1,017** | 47 / 10 / 10 (67) |
| **Total** | — | **749 / 2,909 / 3,658** | **156** | **160** | **3,974** | **188 / 39 / 40 (267)** |

![Training Augmentation Breakdown and Multi-Pitch RGB Distribution](figures/fig4_augmentation_and_multipitch_dist.png)
*Figure 4: (a) Breakdown of the 9,869 augmented training WAV recordings across the six perturbation strategies; (b) Final class-balanced distribution of the 3,974 224×224 RGB Mel spectrogram images across `train`, `val`, and `test`.*

![Sample Multi-Pitch Multi-Vowel RGB Mel Spectrograms](figures/fig5_rgb_mel_spectrograms.png)
*Figure 5: Actual 224 × 224 Multi-Pitch Multi-Vowel RGB Mel Spectrograms from the `test` split (normal pitch `n`) for all four classes, showing the composite RGB representation alongside individual R (`/a/`), G (`/i/`), and B (`/u/`) harmonic-formant channels.*

---

## 6. Reproducibility Artifacts & Key Points for Manuscript Drafting

### 6.1 Generated Output Artifacts
- `SVD_Split/`: `metadata.csv`, `metadata_before_augmentation.csv`, `patient_splits.csv`, `preprocessing_report.csv`, `preprocessing_errors.csv`, `augmented_metadata.csv`, `augmentation_errors.csv`, `cross_split_duplicates.csv`.
- `SVD_Raw_Backup/`: Unmodified 50 kHz raw WAV backups of all 3,743 split recordings.
- `SVD_MelSpectrograms_MultiPitch/`: `train/`, `val/`, `test/` PNG directories, `metadata.csv`, `errors.csv`, `cross_split_duplicates.csv`, `spectrogram_config.json`, `class_mapping.json`.

### 6.2 Concise Summary Points for the Springer "Materials and Methods" Section
1. **Leakage-Free Patient Partitioning:** All splits were performed strictly at the patient level (70:15:15, `seed=42`) after SHA-256 audio deduplication and multi-label conflict removal, guaranteeing zero speaker overlap across training, validation, and test sets.
2. **Class-Balanced Cohort & Training-Only Augmentation:** Healthy controls were undersampled from 150 to 67 patients to match the mean pathology cohort size (67.00), and six physically motivated acoustic augmentations balanced the training set to 3,123 recordings per class while leaving validation and test recordings unaltered.
3. **Standardized Signal Conditioning:** Recordings were resampled from 50 kHz to 16 kHz (`soxr_hq`), zero-phase high-pass filtered at 30 Hz (4th-order Butterworth), boundary-trimmed at -45 dB (0.10 s margin), and RMS-normalized to -23.0 dBFS with peak limiting ($\le 0.98$).
4. **Multi-Vowel RGB Encoding:** Sustained `/a/`, `/i/`, and `/u/` phonations at each pitch (`n`, `h`, `l`, `lhl`) were mapped to the R, G, and B channels of 224 × 224 128-bin Mel spectrograms (`20–8,000 Hz`, `80 dB` dynamic range), yielding 3,974 composite images ready for Vision Transformer or CNN architectures.
