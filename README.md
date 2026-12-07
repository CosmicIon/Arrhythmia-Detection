# Multi-View Deep Learning for ECG-Based Arrhythmia Classification Using Feature Fusion

A reproducible, patient-independent PyTorch research pipeline for heartbeat classification on the **MIT-BIH Arrhythmia Database** (`360 Hz`, 48 recordings, 47 unique subjects), engineered specifically for **Kaggle GPU Notebooks** (with automatic local fallback).

---

## 1. Problem Definition & Scope

This project classifies individual expert-annotated heartbeats into the five **AAMI EC57** heartbeat categories:

| AAMI Class | Description | MIT-BIH Symbols | Verified Total Beats (48 records) | Share |
|---|---|---|---:|---:|
| **N** | Normal / bundle branch / escape beats | `N, L, R, e, j` | 90,631 | 82.77% |
| **S** | Supraventricular ectopic beat | `A, a, J, S` | 2,781 | 2.54% |
| **V** | Ventricular ectopic beat | `V, E` | 7,236 | 6.61% |
| **F** | Fusion of ventricular & normal beat | `F` | 803 | 0.73% |
| **Q** | Paced / fusion-of-paced / unclassifiable | `/, f, Q` | 8,043 | 7.35% |

- **Primary objective:** 5-class AAMI classification (`N, S, V, F, Q`).
- **Optional 4-class benchmark:** Set `dataset.task_mode: "4class"` in [config.yaml](file:///d:/CODING/github/Arrhythmia-Detection/configs/config.yaml) to evaluate `(N, S, V, F)` while explicitly excluding `Q` beats and the four paced recordings (`102, 104, 107, 217`).
- **Non-beat filtering:** All non-beat annotations (`+`, `~`, `!`, `"`, `x`, `|`, `[`, `]`, totaling 3,153 annotations across MIT-BIH) are explicitly excluded.
- **Annotation-assisted limitation:** Heartbeat windows are centered using expert-reviewed MIT-BIH `.atr` annotation positions. This evaluates heartbeat morphology/rhythm classification rather than autonomous QRS detection; [segmentation.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/segmentation.py) exposes a `BeatLocator` protocol for future QRS detector integration.

---

## 2. Dataset Validation & Preprocessing

1. **Triplet verification:** [dataset_loader.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/dataset_loader.py) verifies `.dat`, `.hea`, and `.atr` files across all 48 official recordings (`RECORDS`), explicitly pruning `x_mitdb` excerpts.
2. **Continuous signal filtering:** [preprocessing.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/preprocessing.py) applies a zero-phase 4th-order SOS Butterworth bandpass filter (`0.5–40.0 Hz`) to each continuous 2-channel recording *before* segmentation to avoid segment-edge artifacts.
3. **Segmentation:** [segmentation.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/segmentation.py) extracts `252`-sample windows (`0.25 s` pre = 90 samples, `0.45 s` post = 162 samples at `360 Hz`) across both ECG leads (`(2, 252)`). Boundary beats without a full window (42 beats across all 48 records) are excluded cleanly (`109,452` valid beats retained; zero circular wrapping).
4. **Train-only normalization:** `ChannelNormalizer`, `CWTNormalizer`, and `HandcraftedFeatureExtractor` fit statistics strictly on the training partition (`train_idx`) and apply the fitted transform to validation and test splits.

---

## 3. Strict Patient-Independent Splitting

Heartbeats from the same patient never cross train/val/test boundaries ([splitting.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/splitting.py)):
- Recordings **`201` and `202`** belong to the same male subject and are grouped into `subject_id = "201_202"` (`47` unique subjects total).
- Primary split (`patient_stratified`, `seed=42`): **33 train subjects** (34 records, 76,266 beats), **7 val subjects** (7 records, 15,791 beats), **7 test subjects** (7 records, 17,395 beats).
- Every AAMI class (`N, S, V, F, Q`) is represented by at least 2 independent subjects in `train`, `val`, and `test`.
- **Known dataset support limitation:** Because MIT-BIH concentrates most `F` beats in a small number of patients, `F` has `16` beats in `val` and `12` beats in `test` under strict patient independence; per-class support is always reported alongside metrics.
- An optional `inter_patient_ds1_ds2` mode (de Chazal et al. 2004) is also supported and automatically moves record `202` into DS1 with `201` to prevent the classic `201/202` subject leak.

---

## 4. Multi-View Architecture & Feature Fusion

```text
Raw ECG (2 x 252) ──────────► ECGResNet1D + SE ──────────► 128-dim ─┐
CWT Scalogram (2 x 32 x 126) ► CWTResNet2D ──────────────► 128-dim ─┼─► Fusion (320-dim) ─► Classifier (5 classes)
Physiological Features (37) ─► PhysiologicalFeatureMLP ──►  64-dim ─┘
```

- **Branch 1 — Time-Domain ECG ([cnn_1d.py](file:///d:/CODING/github/Arrhythmia-Detection/src/models/cnn_1d.py)):** 4-stage 1D ResNet with Squeeze-and-Excitation channel attention and dual Avg+Max pooling → `128`-dim embedding.
- **Branch 2 — Time-Frequency CWT ([cwt.py](file:///d:/CODING/github/Arrhythmia-Detection/src/features/cwt.py), [cnn_2d.py](file:///d:/CODING/github/Arrhythmia-Detection/src/models/cnn_2d.py)):** Complex Morlet (`cmor1.5-1.0`) CWT across `32` log-spaced scales (`1–45 Hz`), downsampled to `126` time bins, stored as chunked `float16` memory-mapped arrays (`~1.64 GB` on disk, zero full-dataset RAM/VRAM loading) → compact 2D ResNet → `128`-dim embedding.
- **Branch 3 — Handcrafted Physiological & Morphological Features ([handcrafted.py](file:///d:/CODING/github/Arrhythmia-Detection/src/features/handcrafted.py), [feature_mlp.py](file:///d:/CODING/github/Arrhythmia-Detection/src/models/feature_mlp.py)):** `37` documented RR-interval (`prev_rr`, `next_rr`, causal rolling `local_mean_rr`, `prev_rr_ratio`, `next_rr_ratio`, `rr_diff`, `inst_hr_bpm`), per-lead morphological (`r_amp`, `ptp_amp`, band energy ratios, skewness, excess kurtosis, heuristic QRS width, ZCR), and cross-lead features → LayerNorm MLP → `64`-dim embedding. Includes a `causal_only=True` toggle omitting future `next_rr` features.
- **Feature Fusion ([fusion_model.py](file:///d:/CODING/github/Arrhythmia-Detection/src/models/fusion_model.py)):** Configurable `concat` (baseline 320-dim), `gated`, and `attention` fusion heads.

---

## 5. Class Imbalance & Training Setup

- **Loss & sampling options ([losses.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/losses.py), [sampling.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/sampling.py)):** Ordinary CE, clipped inverse/inverse-sqrt Class-Weighted CE (default, computed from `train_labels` only), partial `WeightedRandomSampler` (`power=0.5`), Effective Number of Samples, and Focal Loss.
- **Consistent multi-view augmentation ([datasets.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/datasets.py)):** Train-only amplitude scaling (`0.9–1.1x`) and edge-padded temporal shifts (`±6` samples) applied synchronously to raw ECG and CWT scalograms, plus mild Gaussian noise (`std=0.02`).
- **Optimization ([train.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/train.py)):** `AdamW`, cosine schedule with warmup (or `ReduceLROnPlateau`), mixed-precision AMP (`torch.amp`), gradient clipping, early stopping & best checkpoint selection by **validation Macro-F1**, and resumable checkpointing.

---

## 6. Verified Local Results vs. Kaggle GPU Execution

### Measured Locally (Verified on Real MIT-BIH Data)
- **Dataset exploration & split validation:** All 48 recordings verified with `0` unknown annotation symbols (`109,452` segmented beats; `33/7/7` patient-independent subjects).
- **E1 Traditional ML Baselines (Validation split, `n = 15,791`, `37` features):**

| Experiment | Model | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | MCC |
|---|---|---:|---:|---:|---:|---:|
| `E1_RandomForest` | Random Forest (`balanced_subsample`) | 0.8441 | 0.3675 | 0.3637 | 0.7813 | 0.3313 |
| `E1_LogisticRegression` | Logistic Regression (`balanced`) | 0.7077 | 0.3788 | 0.3144 | 0.7088 | 0.0996 |
| `E1_LinearSVM` | Linear SVM (`balanced`) | 0.8222 | 0.3451 | 0.3136 | 0.7651 | 0.2338 |

*Note on E1 per-class validation F1 (Random Forest):* `N=0.9132` (`n=13,024`), `V=0.7593` (`n=559`), `S=0.1449` (`n=125`), `F=0.0000` (`n=16`), `Q=0.0010` (`n=2,067`, PR-AUC `0.7368`). High overall accuracy (`84.4%`) alongside low Macro-F1 (`0.3637`) highlights why multi-view deep learning and minority-class metrics are essential.

### Pending Full Training on Kaggle GPU (`E2`–`E6`)
Neural model training (`E2`–`E6`), imbalance strategy comparisons, fusion ablations, and held-out test evaluation were intentionally deferred from local CPU/laptop execution to **Kaggle GPU Notebooks** via [kaggle_full_pipeline.ipynb](file:///d:/CODING/github/Arrhythmia-Detection/notebooks/kaggle_full_pipeline.ipynb).

---

## 7. Running on Kaggle

1. **Push this code to GitHub** (note: `mitdb-1.0.0.zip` and `data/` are gitignored and stay local):
   ```bash
   git add .
   git commit -m "Add multi-view ECG arrhythmia classification pipeline"
   git push origin main
   ```
2. **Upload the MIT-BIH Dataset to Kaggle:**
   - Go to **Kaggle → Datasets → New Dataset** and upload your local `mitdb-1.0.0.zip` (~77 MB). Kaggle automatically unzips it (and if any `.zip` remains, [paths.py](file:///d:/CODING/github/Arrhythmia-Detection/src/utils/paths.py) automatically extracts it into `/kaggle/working/`).
   - *(Alternatively, attach an existing public Kaggle dataset that contains the raw WFDB `.dat`, `.hea`, and `.atr` files — do **not** use Kaggle's CSV-only pre-segmented heartbeat datasets, as they lack continuous signals and patient IDs.)*
3. **Create / Import the Notebook on Kaggle:**
   - Upload [notebooks/kaggle_full_pipeline.ipynb](file:///d:/CODING/github/Arrhythmia-Detection/notebooks/kaggle_full_pipeline.ipynb) (or import it directly from `https://github.com/CosmicIon/Arrhythmia-Detection.git`).
   - Under **Notebook Settings**: set **Accelerator** to **GPU T4 x2** or **GPU P100**, and keep **Internet ON** on the first run so Cell 1 can automatically clone `https://github.com/CosmicIon/Arrhythmia-Detection.git` and install `wfdb`.
   - Attach your uploaded MIT-BIH dataset via **+ Add Input**.
4. **Click "Run All":**
   - All checkpoints, CSV metrics, plots, predictions, and a downloadable `/kaggle/working/arrhythmia_project_artifacts.zip` archive are saved under `/kaggle/working/arrhythmia_project/`.

### Local CLI & Tests
```bash
pytest tests/test_pipeline.py -v
python run_pipeline.py --experiments E1 E2 E3 E4 E5 E6 --epochs 40
```
