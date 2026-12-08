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
2. **Continuous signal denoising ([preprocessing.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/preprocessing.py)):** Applies two-stage median baseline wander removal (`200 ms + 600 ms`, de Chazal 2004), zero-phase 4th-order SOS Butterworth bandpass (`0.5–50.0 Hz`), `60 Hz` notch filtering, and gentle DWT (`sym4`, level 4) soft-thresholding for EMG noise attenuation *before* segmentation.
3. **Segmentation & dual-scale normalization:** [segmentation.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/segmentation.py) extracts `252`-sample windows (`0.25 s` pre = 90 samples, `0.45 s` post = 162 samples at `360 Hz`) and tracks MIT-BIH `~` signal-quality flags (`is_noisy_segment`). Boundary beats without a full window (42 beats across all 48 records) are excluded cleanly (`109,452` valid beats retained; zero circular wrapping).
4. **Train-only normalization & 4-channel dual-scale ECG:** `ChannelNormalizer`, `CWTNormalizer`, and `HandcraftedFeatureExtractor` fit statistics strictly on `train_idx`. In V4, [datasets.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/datasets.py) appends per-beat shape-normalized channels (`4 × 252`: 2 globally scaled + 2 per-beat z-scored) to improve robustness to cross-patient axis/gain shifts.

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
- **Branch 3 — Handcrafted Physiological & Morphological Features ([handcrafted.py](file:///d:/CODING/github/Arrhythmia-Detection/src/features/handcrafted.py), [feature_mlp.py](file:///d:/CODING/github/Arrhythmia-Detection/src/models/feature_mlp.py)):** `40` documented RR-interval (`prev_rr`, `next_rr`, causal rolling `local_mean_rr`, `local_rr_std`, `local_rr_rmssd`, `prev_rr_ratio`, `prev_rr_zscore`, `next_rr_ratio`, `rr_diff`, `inst_hr_bpm`), per-lead morphological (`r_amp`, `ptp_amp`, band energy ratios, skewness, excess kurtosis, heuristic QRS width, ZCR), and cross-lead features → LayerNorm MLP → `64`-dim embedding. Includes a `causal_only=True` toggle omitting future `next_rr` features.
- **Feature Fusion ([fusion_model.py](file:///d:/CODING/github/Arrhythmia-Detection/src/models/fusion_model.py)):** Configurable `gated` (V2 default, best in V1), `concat` (baseline 320-dim), and `attention` fusion heads.

---

## 5. Class Imbalance & Training Setup

- **Loss & sampling options ([losses.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/losses.py), [sampling.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/sampling.py), [calibration.py](file:///d:/CODING/github/Arrhythmia-Detection/src/evaluation/calibration.py)):** Ordinary CE, **Logit Adjustment (`logit_adjust`, V3 default)** with `label_smoothing=0.05`, clipped inverse/inverse-sqrt Class-Weighted CE (`max_class_weight=3.0`), partial `WeightedRandomSampler` (`power=0.5`), Effective Number of Samples, Focal Loss, and validation-only prior calibration (`tune_prior_calibration`).
- **Multi-beat sequence context ([sequence_model.py](file:///d:/CODING/github/Arrhythmia-Detection/src/models/sequence_model.py)):** `E7_SeqBiGRU` models `11` consecutive beats (`±5` within the same recording, zero cross-patient leakage) over `E6` fused embeddings + physiological features to separate irregular AFib `N` beats from premature `S`/`V` beats.
- **Standard 4-Class DS1/DS2 Benchmark:** Stage 9 of [kaggle_full_pipeline.ipynb](file:///d:/CODING/github/Arrhythmia-Detection/notebooks/kaggle_full_pipeline.ipynb) also evaluates `E6` + `E7` on the standard 4-class (`N, S, V, F`) DS1/DS2 inter-patient protocol (excluding paced records and fixing the `201/202` subject leak).
- **Consistent multi-view augmentation ([datasets.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/datasets.py)):** Train-only amplitude scaling (`0.85–1.15x`) and edge-padded temporal shifts (`±8` samples) applied synchronously to raw ECG and CWT scalograms, plus mild Gaussian noise (`std=0.03`) and per-beat DC offset jitter (`std=0.05`).
- **Optimization ([train.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/train.py)):** `AdamW` (`lr=4e-4`, `weight_decay=5e-3`), cosine schedule with warmup (or `ReduceLROnPlateau`), mixed-precision AMP (`torch.amp`), gradient clipping, early stopping & best checkpoint selection by **validation Macro-F1**, and shape-safe resumable checkpointing.

---

## 6. Measured Kaggle Results (V1 → V2 → V3 → V4)

Full tables, confusion matrices, per-subject breakdowns, and plots are archived in [EXPERIMENT_REPORT.md](file:///d:/CODING/github/Arrhythmia-Detection/EXPERIMENT_REPORT.md), [docs/v1_results/](file:///d:/CODING/github/Arrhythmia-Detection/docs/v1_results), [docs/v2_results/](file:///d:/CODING/github/Arrhythmia-Detection/docs/v2_results), [docs/v3_results/](file:///d:/CODING/github/Arrhythmia-Detection/docs/v3_results), and [docs/v4_results/](file:///d:/CODING/github/Arrhythmia-Detection/docs/v4_results).

### 5-Class Patient-Independent Comparison (Tesla T4 GPU)
- **Held-Out Test (`n = 17,395`, 7 unseen subjects):**
  - **V1 (`E6_gated`, `weighted_ce`):** Acc `0.7773` | Bal.Acc `0.5877` | **Macro-F1 `0.5543`** | Weighted-F1 `0.8386` | MCC `0.5499`
  - **V2 (`E6` gated, `focal` + smooth, `0.5–55 Hz`) — Best Overall Acc & Val Macro-F1 (`0.5827`):** **Acc `0.8483`** | Bal.Acc `0.6074` | Macro-F1 `0.5386` | Weighted-F1 `0.8669` | MCC `0.6078` | `N_F1 = 0.9073`
  - **V3 (`E6` gated, `logit_adjust` + smooth, `0.5–55 Hz`) — Best Test Bal.Acc & MCC:** Acc `0.8420` | **Bal.Acc `0.6404`** | Macro-F1 `0.5395` | **Weighted-F1 `0.8677`** | **MCC `0.6255`** | **`S_F1 = 0.3247`** | **`Q_F1 = 0.9253`** (`P=1.0000`)
  - **V4 (`E7_SeqBiGRU`, median+`sym4`+4ch+`focal`):** Acc `0.7865` | Bal.Acc `0.5435` | Macro-F1 `0.4647` | Weighted-F1 `0.8257` | MCC `0.5020` *(regressed because `sym4`+median denoising erased pacemaker spikes on `Q`, dropping `217` to `59.2%`, though 4-ch dual-scale lifted `111` to `99.76%` and `E7` beat `E6` on val `0.4102` vs `0.3979`)*

### V4 Clean vs. Noisy vs. Excluding-203 Diagnostic ([E7_SeqBiGRU_test_noise_breakdown.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v4_results/metrics/E7_SeqBiGRU_test_noise_breakdown.csv))
- **Full Test (`17,395`):** Acc `0.7865` | Bal.Acc `0.5435` | Macro-F1 `0.4647` | MCC `0.5020`
- **Clean Segments Only (`~=0`, `16,006`):** Acc `0.7889` | Bal.Acc `0.5376` | Macro-F1 `0.4576` | MCC `0.5092`
- **Noisy Segments Only (`~!=0`, `1,389`):** Acc `0.7588` | Bal.Acc `0.6066` | Macro-F1 `0.5413` | MCC `0.4102`
- **Excluding Record 203 (`14,415`):** Acc `0.8348` | Bal.Acc `0.5570` | Macro-F1 `0.4760` | MCC `0.5601`

### Standard 4-Class DS1/DS2 Inter-Patient Benchmark (`E7_4class_DS2`, V3, `n = 47,550`)
- **Accuracy `0.8256`** | Balanced Acc `0.5598` | Weighted-F1 `0.8651` | Macro-F1 `0.5029` | MCC `0.4379`
- Per-class F1: **`N = 0.8997`**, **`V = 0.8868`** (`Se 96.0%`, `P 82.4%`), `S = 0.1864`, `F = 0.0388`.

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
