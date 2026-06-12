# ADSP Homework — EKF-Based Bearing RUL Estimation

Reproduction of:

> Singleton, Strangas & Aviyente, "Extended Kalman Filtering for Remaining-Useful-Life Estimation of Bearings," *IEEE Trans. Industrial Electronics*, Vol. 62, No. 3, March 2015.

---

## Overview

This project implements the full EKF-based Remaining Useful Life (RUL) estimation pipeline for rolling-element bearings, using the IEEE PHM 2012 Data Challenge (PRONOSTIA) dataset.

The core idea: extract a degradation feature (time-domain variance or Choi–Williams Distribution (CWD) Rényi entropy) from vibration signals, fit an exponential degradation model, and use an Extended Kalman Filter to track and predict bearing RUL with confidence intervals.

---

## Repository Structure

```
.
├── ieee-phm-2012-data-challenge-dataset-master/
│   ├── Learning_set/          # 6 training bearings (Bearing{1,2,3}_{1,2})
│   └── Full_Test_Set/         # 11 test bearings (Bearing{1,2,3}_{3..7})
│
├── python_project/
│   ├── ekf_rul_bearings.py    # Main pipeline (feature extraction + EKF + RUL)
│   ├── EKF_RUL_Bearings.ipynb # Jupyter notebook version
│   ├── Feature_Comparison_RUL.ipynb  # Feature ablation study
│   ├── cache/                 # Auto-generated: cached features (pickle)
│   └── output/                # Auto-generated: saved plots
│
├── plot_fig5_6_7.m             # MATLAB: reproduce Fig. 5–7 from the paper
├── plot_fig7b_bearing3_1_entropy.m  # MATLAB: Fig. 7b entropy detail
│
└── Extended_Kalman_Filtering_for_Remaining-Useful-Life_Estimation_of_Bearings.pdf
```

---

## Dataset

**IEEE PHM 2012 Data Challenge (PRONOSTIA platform)**

| Operating Condition | Speed (RPM) | Load (N) | Training Bearings | Test Bearings |
|---|---|---|---|---|
| OC1 | 1800 | 4000 | Bearing1_1, 1_2 | Bearing1_3 ~ 1_7 |
| OC2 | 1650 | 4200 | Bearing2_1, 2_2 | Bearing2_3 ~ 2_7 |
| OC3 | 1500 | 5000 | Bearing3_1, 3_2 | Bearing3_3 |

Each CSV file (`acc_XXXXX.csv`) has 6 columns: `hour, min, sec, microsec, horiz_g, vert_g` at 25.6 kHz.

---

## Method Summary

1. **Feature Extraction** — per 0.1 s window (2,560 samples):
   - *Variance*: time-domain variance of vertical acceleration (OC1, OC3)
   - *CWD Entropy*: Rényi entropy (α=3) of Choi–Williams TFR on horizontal axis (OC2)
   - Smoothed with a median filter (window = 15)

2. **Degradation Model** — exponential fit: `f(t) = a · exp(b·t) + c`; parameters learned from training bearings

3. **Extended Kalman Filter** — tracks the 3 model parameters online as the bearing degrades, produces RUL estimates with 95% confidence intervals

---

## Setup

### Python

```bash
conda activate tf_never_fail   # or any env with numpy, scipy, matplotlib, pandas
cd python_project
python ekf_rul_bearings.py
```

Plots are saved to `python_project/output/`. Feature cache is stored in `python_project/cache/` to speed up re-runs.

### MATLAB

Open `plot_fig5_6_7.m` or `plot_fig7b_bearing3_1_entropy.m` and run directly. Dataset must be in `ieee-phm-2012-data-challenge-dataset-master/` at the project root.

---

## Reference

Singleton, R. K., Strangas, E. G., & Aviyente, S. (2015). Extended Kalman filtering for remaining-useful-life estimation of bearings. *IEEE Transactions on Industrial Electronics*, 62(3), 1781–1790.

Dataset citation:

> Patrick Nectoux et al., "PRONOSTIA: An Experimental Platform for Bearings Accelerated Life Test," *IEEE Int. Conf. on Prognostics and Health Management*, Denver, CO, 2012.
