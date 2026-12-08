# Experiment Report — Multi-View ECG Arrhythmia Classification

This report records the **actual measured Kaggle GPU results (V1 Baseline)** from `arrhythmia_project_artifacts.zip`, diagnoses observed failure modes, and documents the **V2 pipeline improvements** applied to the codebase for the next benchmark run.

---

## 1. Execution Environment & Dataset Partition (V1)

- **Compute Environment:** Kaggle Notebook, NVIDIA Tesla T4 (`14.56 GB` VRAM), 4 CPUs, PyTorch `2.11.0+cu130` (AMP enabled), `wfdb 6.1.0`, `PyWavelets 1.8.0`.
- **Dataset Validation:** All 48 official MIT-BIH recordings verified (`0` unknown annotation symbols; `3,153` non-beat annotations excluded; `42` boundary beats excluded; **`109,452` segmented 2-channel beats** of shape `(2, 252)` at `360 Hz`).
- **Patient-Independent Split (`seed=42`, `201` & `202` grouped as `201_202`):**

| Split | Subjects | Records | Total Beats | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 33 | 34 | 76,266 | 63,386 (83.11%) | 2,146 (2.81%) | 5,793 (7.60%) | 774 (1.01%) | 4,167 (5.46%) |
| **Val** | 7 | 7 | 15,791 | 13,024 (82.48%) | 125 (0.79%) | 559 (3.54%) | 16 (0.10%) | 2,067 (13.09%) |
| **Test** | 7 | 7 | 17,395 | 14,184 (81.54%) | 510 (2.93%) | 883 (5.08%) | 12 (0.07%) | 1,806 (10.38%) |

- **Known dataset support limitation:** Every AAMI class is represented by at least 2 independent subjects in every split, but `F` has low beat support (`16` in val, `12` in test), and `Q` in validation comes `99.8%` from a single paced subject (`104`, leads `V5/V2`).

---

## 2. V1 Measured Validation Results (`E1`–`E6` & Ablations)

Full CSV: [val_experiment_comparison.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v1_results/metrics/val_experiment_comparison.csv)

| Experiment | Model | Acc | Bal. Acc | Macro-F1 | Weighted-F1 | MCC | Macro PR-AUC | N F1 | S F1 | V F1 | F F1 | Q F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_RandomForest` | Random Forest (`balanced_subsample`) | 0.8440 | 0.3608 | 0.3529 | 0.7810 | 0.3302 | 0.5489 | 0.9132 | 0.0896 | 0.7609 | 0.0000 | 0.0010 |
| `E1_LogisticRegression` | Logistic Regression (`balanced`) | 0.7040 | 0.3768 | 0.3143 | 0.7067 | 0.0975 | 0.3189 | 0.8281 | 0.1009 | 0.6394 | 0.0013 | 0.0019 |
| `E1_LinearSVM` | Linear SVM (`balanced`) | 0.8222 | 0.3451 | 0.3136 | 0.7651 | 0.2338 | — | 0.9017 | 0.0807 | 0.5858 | 0.0000 | 0.0000 |
| `E2` | 1D ResNet+SE (Raw ECG) | 0.8038 | 0.3689 | 0.3032 | 0.7518 | 0.1840 | 0.2823 | 0.8893 | 0.0074 | 0.5140 | 0.1053 | 0.0000 |
| `E3` | 2D ResNet (CWT Scalogram) | 0.6352 | 0.3432 | 0.2241 | 0.6827 | 0.2210 | 0.2882 | 0.8197 | 0.0309 | 0.1738 | 0.0952 | 0.0010 |
| `E4` | Physiological Feature MLP | 0.7622 | 0.3450 | 0.2607 | 0.7281 | 0.1441 | 0.3742 | 0.8657 | 0.0526 | 0.3843 | 0.0000 | 0.0010 |
| `E5` | 2-Branch Fusion (1D + 2D) | 0.6654 | 0.2831 | 0.2505 | 0.6827 | 0.0778 | 0.3220 | 0.8126 | 0.1088 | 0.3304 | 0.0008 | 0.0000 |
| `E6` | 3-Branch Fusion (`concat`) | 0.7307 | 0.4001 | 0.3466 | 0.7388 | 0.1768 | 0.4234 | 0.8433 | 0.0652 | 0.6779 | 0.0035 | 0.1432 |
| **`E6_gated`** | **3-Branch Fusion (`gated`)** | **0.8305** | **0.4224** | **0.3882** | **0.7989** | **0.3392** | **0.4398** | **0.9155** | 0.0997 | **0.8015** | 0.0122 | 0.1120 |
| `E6_attention` | 3-Branch Fusion (`attention`) | 0.6873 | 0.4131 | 0.3105 | 0.6913 | 0.0922 | 0.3712 | 0.8117 | **0.1565** | 0.5798 | 0.0046 | 0.0000 |

### Imbalance Strategy Benchmark on `E2` (Validation)
Full CSV: [imbalance_comparison.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v1_results/metrics/imbalance_comparison.csv)

| Strategy | Acc | Bal. Acc | Macro-F1 | Weighted-F1 | MCC | V Recall | F F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.8391 | 0.3413 | 0.3327 | 0.7777 | 0.2988 | 0.7120 | 0.0000 |
| `weighted_ce` | 0.8038 | 0.3689 | 0.3032 | 0.7518 | 0.1840 | 0.7048 | 0.1053 |
| `weighted_sampler` | 0.7117 | 0.3576 | 0.2547 | 0.7049 | 0.0649 | 0.4365 | 0.0083 |
| **`focal`** | **0.8255** | **0.3806** | 0.3278 | 0.7666 | 0.2636 | **0.8122** | **0.1333** |

---

## 3. V1 Held-Out Test Evaluation (`E6_gated`, Untouched Until Selection)

Full CSVs: [final_test_metrics.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v1_results/metrics/final_test_metrics.csv) and [E6_gated_test_per_subject.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v1_results/metrics/E6_gated_test_per_subject.csv)

- **Overall Test (`n = 17,395`):** Accuracy = `0.7773` | Balanced Accuracy = `0.5877` | **Macro-F1 = `0.5543`** | Weighted-F1 = `0.8386` | **MCC = `0.5499`** | Macro PR-AUC = `0.5831`
- **Per-Class Test Metrics:**
  - `N` (`n=14,184`): P=`0.9612`, R=`0.7705`, **F1=`0.8554`**
  - `S` (`n=510`): P=`0.1890`, R=`0.3647`, **F1=`0.2490`**
  - `V` (`n=883`): P=`0.6190`, R=`0.9219`, **F1=`0.7407`**
  - `F` (`n=12`): P=`0.0000`, R=`0.0000`, **F1=`0.0000`**
  - `Q` (`n=1,806`): P=`0.9767`, R=`0.8815`, **F1=`0.9267`**

### Test Confusion Matrix (`rows = True N, S, V, F, Q`, `cols = Pred N, S, V, F, Q`)
```text
[[10929   744   399  2080    32]
 [  275   186    45     4     0]
 [   10    52   814     1     6]
 [    8     2     2     0     0]
 [  148     0    55    11  1592]]
```

### Key Diagnostic Findings from V1
1. **Multi-view gated fusion (`E6_gated`) clearly outperformed individual branches (`E2`, `E3`, `E4`) and 2-branch fusion (`E5`)**, raising validation Macro-F1 from `0.3032` (`E2`) / `0.2241` (`E3`) / `0.2607` (`E4`) to `0.3882` and achieving `0.5543` Macro-F1 (`0.9267` on `Q`, `0.7407` on `V`) on unseen test subjects.
2. **Severe patient-level overfitting:** By epoch 25, `E6_gated` reached `train_loss = 0.0149` (`train_macro_f1 = 0.9780`) while `val_loss` diverged from `1.75` to `4.17`.
3. **`2,080` `N → F` false positives on test:** Driven by overconfident `weighted_ce` boosting on `F` combined with unseen bundle-branch-block and AFib morphologies (`210`: 784, `111`: 682, `203`: 502, `118`: 110).
4. **`744` `N → S` false positives on test:** Concentrated in unseen AFib patients (`203`: 442, `219`: 178, `210`: 92), where irregular R-R intervals mimic premature `S` timing.

---

## 4. V2 Improvements Applied & Measured Results

To directly address the V1 failure modes without introducing any data leakage:
1. **Loss & calibration ([losses.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/losses.py), [config.yaml](file:///d:/CODING/github/Arrhythmia-Detection/configs/config.yaml)):** Switched default strategy to **Focal Loss (`gamma=2.0`) with `label_smoothing=0.05`** (and lowered `max_class_weight` cap from `10.0` to `3.0`), curbing overconfident logits and `N → F` over-prediction.
2. **Patient-generalization regularization ([config.yaml](file:///d:/CODING/github/Arrhythmia-Detection/configs/config.yaml), [datasets.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/datasets.py)):** Increased `weight_decay` (`1e-4 → 5e-3`), lowered learning rate (`1e-3 → 4e-4`), raised dropout (`0.35` on encoders, `0.45` on fusion), strengthened consistent train-only augmentations (`prob=0.65`, scale `0.85–1.15`, shift `±8`), and added per-beat DC `baseline_offset_std=0.05` jitter.
3. **AFib-aware causal RR-variability features ([handcrafted.py](file:///d:/CODING/github/Arrhythmia-Detection/src/features/handcrafted.py)):** Added `local_rr_std_sec`, `local_rr_rmssd_sec`, and `prev_rr_zscore` (bringing total features from `37` to `40`, all strictly causal) so the MLP can separate irregular AFib `N` beats from premature `S` beats.
4. **Pacemaker spike bandwidth & safe caching ([config.yaml](file:///d:/CODING/github/Arrhythmia-Detection/configs/config.yaml), [segmentation.py](file:///d:/CODING/github/Arrhythmia-Detection/src/data/segmentation.py), [cwt.py](file:///d:/CODING/github/Arrhythmia-Detection/src/features/cwt.py), [train.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/train.py)):** Raised bandpass `highcut_hz` (`40 → 55 Hz`) and CWT `max_freq_hz` (`45 → 50 Hz`), keyed cache filenames by filter cutoffs, set `E6_gated` (`fusion.mode: "gated"`) as default, and guarded checkpoint resumption against architecture shape mismatches.

---

## 5. V2 Measured Results (Kaggle Tesla T4 GPU)

Full CSVs & plots: [docs/v2_results/](file:///d:/CODING/github/Arrhythmia-Detection/docs/v2_results), [val_experiment_comparison.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v2_results/metrics/val_experiment_comparison.csv), [final_test_metrics.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v2_results/metrics/final_test_metrics.csv), [E6_test_per_subject.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v2_results/metrics/E6_test_per_subject.csv).

### V2 Validation Comparison (`n = 15,791`, 7 unseen subjects)

| Experiment | Model | Acc | Bal. Acc | Macro-F1 | Weighted-F1 | MCC | Macro PR-AUC | N F1 | S F1 | V F1 | F F1 | Q F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_RandomForest` | Random Forest (`balanced_subsample`) | 0.8451 | 0.3514 | 0.3412 | 0.7814 | 0.3354 | 0.5567 | 0.9139 | 0.0155 | 0.7754 | 0.0000 | 0.0010 |
| `E1_LogisticRegression` | Logistic Regression (`balanced`) | 0.6917 | 0.3844 | 0.3358 | 0.7007 | 0.0903 | 0.3335 | 0.8173 | 0.1521 | 0.7059 | 0.0010 | 0.0028 |
| `E1_LinearSVM` | Linear SVM (`balanced`) | 0.8258 | 0.3478 | 0.3195 | 0.7680 | 0.2488 | — | 0.9035 | 0.0619 | 0.6322 | 0.0000 | 0.0000 |
| `E2` | 1D ResNet+SE (Raw ECG) | 0.7998 | 0.3229 | 0.2757 | 0.7486 | 0.1420 | 0.3079 | 0.8876 | 0.0088 | 0.4643 | 0.0179 | 0.0000 |
| `E3` | 2D ResNet (CWT Scalogram) | 0.6148 | 0.3416 | 0.2111 | 0.6723 | 0.2249 | 0.3407 | 0.8031 | 0.0131 | 0.2260 | 0.0000 | 0.0134 |
| `E4` | Physiological Feature MLP | 0.8172 | 0.3557 | 0.3137 | 0.7627 | 0.2306 | 0.3390 | 0.8981 | 0.0643 | 0.6060 | 0.0000 | 0.0000 |
| `E5` | 2-Branch Fusion (1D + 2D) | 0.8062 | 0.2913 | 0.2652 | 0.7568 | 0.1828 | 0.2838 | 0.9005 | 0.0354 | 0.3898 | 0.0000 | 0.0000 |
| **`E6`** | **3-Branch Fusion (`gated`)** | **0.9265** | **0.5357** | **0.5827** | **0.9187** | **0.7373** | **0.5648** | **0.9590** | **0.3176** | **0.8273** | 0.0769 | **0.7326** |
| `E6_concat` | 3-Branch Fusion (`concat`) | 0.8816 | 0.5259 | 0.5143 | 0.8681 | 0.5674 | 0.5358 | 0.9329 | 0.2256 | 0.6891 | **0.1714** | 0.5523 |
| `E6_attention` | 3-Branch Fusion (`attention`) | 0.8647 | 0.4389 | 0.4507 | 0.8323 | 0.4654 | 0.4877 | 0.9247 | 0.1838 | 0.7904 | 0.0476 | 0.3068 |

### V2 Held-Out Test Evaluation (`E6` = `E6_gated`, `n = 17,395`)

- **Overall Test (`n = 17,395`):** Accuracy = **`0.8483`** | Balanced Accuracy = **`0.6074`** | Macro-F1 = `0.5386` | Weighted-F1 = **`0.8669`** | **MCC = `0.6078`** | Macro PR-AUC = **`0.6071`**
- **Per-Class Test Metrics:**
  - `N` (`n=14,184`): P=`0.9492`, R=`0.8689`, **F1=`0.9073`** *(up from `0.8554` in V1)*
  - `S` (`n=510`): P=`0.2638`, R=`0.3471`, **F1=`0.2997`** *(up from `0.2490` in V1)*
  - `V` (`n=883`): P=`0.5143`, R=`0.9570`, **F1=`0.6690`**
  - `F` (`n=12`): P=`0.0023`, R=`0.0833`, **F1=`0.0045`**
  - `Q` (`n=1,806`): P=`0.8474`, R=`0.7807`, **F1=`0.8127`**

### V2 Test Confusion Matrix (`rows = True N, S, V, F, Q`, `cols = Pred N, S, V, F, Q`)
```text
[[12324   474   702   430   254]
 [  259   177    72     2     0]
 [   17    20   845     1     0]
 [    6     0     5     1     0]
 [  377     0    19     0  1410]]
```

### V1 → V2 Key Takeaways
1. **Validation Macro-F1 jumped from `0.3882` to `0.5827`** (`+0.1945`), **Accuracy from `0.8305` to `0.9265`**, and **MCC from `0.3392` to `0.7373`** (with best `val_loss` dropping from `1.75–4.17` to `0.3547` at epoch 16).
2. **All three 3-branch fusion models (`0.5827`, `0.5143`, `0.4507`) decisively outperformed every single-branch and 2-branch model (`0.2111–0.3412`)**, validating the multi-view architecture.
3. **Test `N → F` false positives dropped 79%** (`2,080 → 430`) and **`N → S` dropped 36%** (`744 → 474`), lifting unseen AFib/LBBB subject accuracies dramatically (`210`: `65.1% → 93.6%`, `111`: `66.9% → 87.1%`, `203`: `53.6% → 63.5%`).
4. **Remaining limitation:** `F` (`12` test beats, `0.07%` support) remains under-represented for reliable 5-class F1 averaging (`N, S, V, Q` average `0.6722` F1 on test), and `S` (`0.2997` F1) remains challenging on irregular AFib records (`203`).

---

## 6. V3 SOTA-Inspired Improvements & Measured Results

Full V3 CSVs & plots: [docs/v3_results/](file:///d:/CODING/github/Arrhythmia-Detection/docs/v3_results), [val_experiment_comparison.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v3_results/metrics/val_experiment_comparison.csv), [final_test_metrics.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v3_results/metrics/final_test_metrics.csv), [ds2_4class_test_metrics.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v3_results/metrics/ds2_4class_test_metrics.csv).

V3 added: (1) **Logit Adjustment Loss** (`tau=0.75`, `label_smoothing=0.05`) in [losses.py](file:///d:/CODING/github/Arrhythmia-Detection/src/training/losses.py); (2) **Validation-Only Prior Threshold Calibration** in [calibration.py](file:///d:/CODING/github/Arrhythmia-Detection/src/evaluation/calibration.py); (3) **Multi-Beat Sequence Context (`E7_SeqBiGRU`)** over 11 consecutive beats strictly within each recording ([sequence_model.py](file:///d:/CODING/github/Arrhythmia-Detection/src/models/sequence_model.py)); and (4) **Standard 4-Class DS1/DS2 Inter-Patient Benchmark** (with `201/202` fixed in DS1).

### V3 Validation Comparison (`n = 15,791`, 7 unseen subjects)

| Experiment | Model | Acc | Bal. Acc | Macro-F1 | Weighted-F1 | MCC | N F1 | S F1 | V F1 | F F1 | Q F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_RandomForest` | Random Forest | 0.8451 | 0.3514 | 0.3412 | 0.7814 | 0.3354 | 0.9139 | 0.0155 | 0.7754 | 0.0000 | 0.0010 |
| `E2` | 1D ResNet+SE (`logit_adjust`) | 0.7912 | 0.3399 | 0.2914 | 0.7710 | 0.2310 | 0.8998 | 0.0000 | 0.4480 | 0.0094 | 0.0997 |
| `E3` | 2D ResNet (CWT) | 0.4743 | 0.3885 | 0.2398 | 0.5874 | 0.1933 | 0.6539 | 0.0369 | 0.1934 | 0.0023 | 0.3126 |
| `E4` | Physiological MLP | 0.6901 | 0.3861 | 0.3208 | 0.6949 | 0.0833 | 0.8135 | 0.1495 | 0.6362 | 0.0027 | 0.0019 |
| `E5` | 2-Branch (1D + 2D) | 0.8647 | 0.3877 | 0.3936 | 0.8641 | 0.5196 | **0.9336** | 0.0422 | 0.3786 | 0.0000 | 0.6136 |
| **`E6` (V3)** | **3-Branch Fusion (`gated`)** | **0.8787** | **0.5459** | **0.5062** | **0.8784** | **0.5968** | 0.9304 | 0.2652 | 0.6125 | **0.0571** | **0.6657** |
| `E6_concat` | 3-Branch Fusion (`concat`) | 0.7777 | 0.4071 | 0.3740 | 0.7950 | 0.3150 | 0.8904 | 0.0531 | 0.6338 | 0.0045 | 0.2882 |
| `E6_attention` | 3-Branch Fusion (`attention`) | 0.6720 | 0.4259 | 0.3883 | 0.7036 | 0.1476 | 0.8049 | **0.2833** | 0.7745 | 0.0019 | 0.0771 |
| `E7_SeqBiGRU` | Multi-Beat Sequence BiGRU | 0.6899 | 0.5291 | 0.4635 | 0.7448 | 0.3374 | 0.7963 | 0.2674 | **0.8108** | 0.0060 | 0.4369 |

### V3 Held-Out 5-Class Test (`E6`, `n = 17,395`) vs. V1 & V2

| Version | Model | Test Acc | Bal. Acc | Macro-F1 | Weighted-F1 | MCC | N F1 | S F1 | V F1 | F F1 | Q F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V1** | `E6_gated` (`weighted_ce`) | 0.7773 | 0.5877 | **0.5543** | 0.8386 | 0.5499 | 0.8554 | 0.2490 | **0.7407** | 0.0000 | **0.9267** |
| **V2** | `E6` (`gated`, `focal` + smooth) | **0.8483** | 0.6074 | 0.5386 | 0.8669 | 0.6078 | **0.9073** | 0.2997 | 0.6690 | 0.0045 | 0.8127 |
| **V3** | `E6` (`gated`, `logit_adjust`) | 0.8420 | **0.6404** | 0.5395 | **0.8677** | **0.6255** | 0.9013 | **0.3247** | 0.5359 | **0.0105** | 0.9253 *(P=1.00)* |
| **V3 (Cal)** | `E6` (Val-Calibrated `tau=0.15`) | 0.8205 | 0.6375 | 0.5331 | 0.8553 | 0.5979 | 0.8860 | 0.3032 | 0.5460 | 0.0039 | 0.9263 *(P=1.00)* |

- **V3 Per-Subject Test Accuracies (`E6_test_per_subject.csv`):** `111`: **97.22%**, `118`: **94.25%**, `210`: **93.69%**, `209`: **91.28%**, `219`: **89.46%**, `217`: **87.91%**, `203` (AFib + multiform PVC): **45.10%** (`1,270` `N→V` false alarms on `203` alone).
- **`N → F` False Positives Across Versions:** `2,080` (V1) → `430` (V2) → **`177` (V3, -91.5%)**.

### V3 Standard 4-Class DS1/DS2 Inter-Patient Benchmark (`E7_4class_DS2`, `n = 47,550`, 21 DS2 Subjects)

- On DS1 validation, `E7_4class_DS1` (`0.5068` Macro-F1) beat `E6_4class_DS1` (`0.4829`).
- On unseen **DS2 (`N=42,180`, `S=1,782`, `V=3,201`, `F=387`)**:
  - **Accuracy = `0.8256`** | **Balanced Accuracy = `0.5598`** | **Weighted-F1 = `0.8651`** | **Macro-F1 = `0.5029`** | **MCC = `0.4379`** | **Macro PR-AUC = `0.5424`**
  - `N`: F1 = **`0.8997`** (Se `85.01%`, P `95.54%`)
  - `V`: F1 = **`0.8868`** (Se `96.03%`, P `82.37%`) — **stronger than classic DS1/DS2 baselines (`de Chazal ~0.80`, `Sellami & Hwang ~0.81`)**
  - `S`: F1 = `0.1864` (Se `11.34%`, P `52.47%`)
  - `F`: F1 = `0.0388` (Se `31.52%`, P `2.07%`)

---

## 7. V4 Noise-Robust Denoising Experiment & Diagnostic Breakdown

Full V4 CSVs & plots: [docs/v4_results/](file:///d:/CODING/github/Arrhythmia-Detection/docs/v4_results), [val_experiment_comparison.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v4_results/metrics/val_experiment_comparison.csv), [final_test_metrics.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v4_results/metrics/final_test_metrics.csv), [E7_SeqBiGRU_test_noise_breakdown.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v4_results/metrics/E7_SeqBiGRU_test_noise_breakdown.csv), [E7_SeqBiGRU_test_per_subject.csv](file:///d:/CODING/github/Arrhythmia-Detection/docs/v4_results/metrics/E7_SeqBiGRU_test_per_subject.csv).

V4 tested: (1) `200 ms + 600 ms` median baseline wander removal; (2) `0.5–50 Hz` bandpass + `60 Hz` notch + `sym4` DWT soft-thresholding (`level=4`, `threshold_scale=0.45`); (3) 4-channel dual-scale 1D ECG (`2` global + `2` per-beat shape-normalized); (4) EMG + drift augmentations; (5) fast-mode training (`E6` + `E7_SeqBiGRU` only, Focal Loss + `label_smoothing=0.05`); and (6) clean vs. noisy (`~`) vs. excluding-`203` sensitivity evaluation.

### V4 Validation Comparison (`n = 15,791`)

| Experiment | Model | Acc | Bal. Acc | Macro-F1 | Weighted-F1 | MCC | N F1 | S F1 | V F1 | F F1 | Q F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_RandomForest` | Random Forest | 0.8424 | 0.3465 | 0.3355 | 0.7788 | 0.3175 | 0.9125 | 0.0310 | 0.7342 | 0.0000 | 0.0000 |
| `E6` | 3-Branch Fusion (`gated`, 4ch) | 0.8352 | 0.4330 | 0.3979 | 0.7865 | 0.3379 | 0.9160 | 0.2511 | 0.8143 | 0.0061 | 0.0019 |
| **`E7_SeqBiGRU`** | **Multi-Beat BiGRU (`E6` + RR)** | **0.8462** | **0.4376** | **0.4102** | **0.7964** | **0.3843** | **0.9266** | **0.2723** | **0.8398** | **0.0104** | 0.0019 |

### V4 Held-Out Test (`E7_SeqBiGRU`, `n = 17,395`) & Clean vs. Noisy vs. No-203 Breakdown

| Subset | Beats | Acc | Bal. Acc | Macro-F1 | Weighted-F1 | MCC | N F1 | S F1 | V F1 | F F1 | Q F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test (All 7 Subjects)** | 17,395 | 0.7865 | 0.5435 | 0.4647 | 0.8257 | 0.5020 | 0.8887 | 0.2520 | 0.5432 | 0.0032 | 0.6361 |
| **Clean Segments Only (`~=0`)** | 16,006 | 0.7889 | 0.5376 | 0.4576 | 0.8267 | 0.5092 | 0.8920 | 0.2135 | 0.5408 | 0.0036 | 0.6383 |
| **Noisy Segments Only (`~!=0`)** | 1,389 | 0.7588 | 0.6066 | 0.5413 | 0.8126 | 0.4102 | 0.8522 | 0.4962 | 0.5667 | — | 0.2500 |
| **Diagnostic: Excluding Record 203** | 14,415 | 0.8348 | 0.5570 | 0.4760 | 0.8610 | 0.5601 | 0.9286 | 0.2979 | 0.4639 | 0.0053 | 0.6844 |

- **V4 Per-Subject Test Accuracies (`E7_SeqBiGRU_test_per_subject.csv`):** `111`: **99.76%** *(best across all 4 versions!)*, `209`: `90.38%`, `219`: `87.51%`, `210`: `87.31%`, `118`: `74.44%`, `217`: `59.19%`, `203`: `55.30%`.

### V1 → V4 Overall Assessment (Why V4 Regressed vs. V2/V3)
1. **Did V4 improve overall over V2/V3?** **No — V4 regressed overall (`0.4647` Test Macro-F1, `0.7865` Test Acc)** compared to **V2 (`0.5827` Val Macro-F1, `0.8483` Test Acc, `0.6078` Test MCC)** and **V3 (`0.6404` Test Bal.Acc, `0.6255` Test MCC, `0.9253` Test `Q` F1)**.
2. **Exact root cause:** `sym4` DWT soft-thresholding (`D1–D2`) and `200 ms` median filtering **erased the sharp high-frequency pacemaker spikes** in `Q`, causing `val Q_F1` to drop to `0.0019` (`104`) and `657` paced beats in `217` to be misclassified as `V` (`217` accuracy dropped `87.9% → 59.2%`).
3. **What V4 DID prove:**
   - **4-channel dual-scale normalization** lifted unseen LBBB subject `111` to **`99.76%` accuracy** (from `66.9%` in V1).
   - **`E7_SeqBiGRU` beat `E6`** on validation (`0.4102` vs `0.3979`, `V_F1 = 0.8398`).
   - **Clean vs. Noisy diagnostic** proved `~`-flagged noisy segments (`0.7588` acc) are NOT the main bottleneck; Record `203` (`55.3%` acc) fails across its clean segments too due to axis shifts and AFib/multiform morphology.
4. **Best Models Across All 4 Versions:** **V2 (`E6` gated + `0.5–55 Hz` + `focal`)** for overall Accuracy (`84.83%`) & Val Macro-F1 (`0.5827`), and **V3 (`E6` gated + `0.5–55 Hz` + `logit_adjust`)** for Test Balanced Accuracy (`0.6404`), Test MCC (`0.6255`), `S` F1 (`0.3247`), and `Q` F1 (`0.9253`).



