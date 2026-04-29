# Blood Glucose Prediction from PPG Signals

Predicting blood glucose concentration (mg/dL) from
photoplethysmography (PPG) wristband signals using
machine learning and deep learning.

---

## Project Overview

This project investigates whether blood glucose levels
can be estimated non-invasively from PPG signals
recorded by a wrist-worn wearable device (Empatica E4),
using simultaneous continuous glucose monitor (CGM)
readings (Dexcom G6) as ground truth labels.

### Key Question

Can HRV features and raw PPG waveforms from a wristband
predict interstitial glucose concentration without a
finger prick or CGM sensor?

### Dataset

- 16 participants with elevated normal-range blood glucose
- 8–10 days of continuous recording per participant
- Empatica E4: PPG (64 Hz), EDA (4 Hz), TEMP (4 Hz),
  HR (1 Hz), ACC (32 Hz)
- Dexcom G6: interstitial glucose every 5 minutes
- Total: ~28,700 labeled 75-second PPG windows

---

## Results Summary

All models evaluated using Leave-One-Subject-Out (LOSO)
cross-validation — the most honest evaluation for
wearable health prediction.

| Model         | RMSE (mg/dL) | MAE (mg/dL) | Zone A |
| ------------- | ------------ | ----------- | ------ |
| Random Forest | 23.64        | 17.70       | 70.3%  |
| MLP           | 23.36        | 17.29       | 71.6%  |
| CNN-LSTM      | 23.51        | 17.29       | 72.0%  |
| CNN 1D        | 23.83        | 17.56       | 69.5%  |

Clarke Error Grid (RF): Zone A+B = 90.7%, Zone E = 0%

### Key Finding

All four models converge to nearly identical RMSE
(within 0.5 mg/dL). This indicates the performance
ceiling is determined by data quality and dataset size,
not model architecture. The primary source of error
is the absence of personalised glucose baseline
calibration across participants.

---

## Project Structure

```
glucose_ppg_project/
├── README.md
├── data/                    # raw data (not included)
│   ├── 001/
│   │   ├── BVP_001.csv
│   │   ├── Dexcom_001.csv
│   │   ├── ACC_001.csv
│   │   ├── EDA_001.csv
│   │   ├── Food_Log_001.csv
│   │   ├── HR_001.csv
│   │   ├── IBI_001.csv
│   │   └── TEMP_001.csv
│   └── Demographics.csv
├── notebooks/
│   ├── day1_verify.ipynb        # environment setup
│   ├── day2_eda.ipynb           # exploratory analysis
│   ├── day3_concepts.ipynb      # ML concepts
│   ├── day4_ppg_processing.ipynb # signal processing
│   ├── day5_feature_extraction.ipynb # HRV features
│   ├── day6_sequences.ipynb     # sequence dataset
│   ├── day7_random_forest.ipynb # baseline model
│   ├── day8_mlp.ipynb           # MLP model
│   ├── day9_cnn.ipynb           # 1D CNN model
│   ├── day10_cnn_lstm.ipynb     # CNN-LSTM model
│   ├── day11_analysis.ipynb     # error analysis
│   ├── day12_final_evaluation.ipynb # Clarke grid
│   ├── day13_discussion.ipynb   # limitations
│   └── day14_summary_report.ipynb  # this report
├── src/
│   ├── env_setup.py         # paths and setup
│   ├── data_loaders.py      # CSV loading utilities
│   └── ppg_processing.py    # signal processing
└── outputs/
    ├── features_dataset.csv     # HRV features + labels
    ├── sequences_dataset.npz    # raw PPG sequences
    ├── model_comparison.csv     # all model results
    ├── final_metrics.csv        # detailed RF metrics
    └── *.png                    # all plots
```

---

## How to Reproduce

### 1. Setup

```bash
git clone [your repo url]
cd glucose_ppg_project
python -m venv venv
venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scipy
pip install scikit-learn torch torchvision
pip install neurokit2 jupyterlab ipykernel openpyxl
```

### 2. Add data

Place participant folders (001–016) inside `data/`.

### 3. Run in order

Open each notebook in `notebooks/` and run in day order
(day1 → day14). Each notebook is self-contained.

Days 9 and 10 require GPU — use Google Colab free tier.
Upload `sequences_dataset.npz` from `outputs/` to Colab.

---

## Pipeline Summary

```
Raw Data
    ↓
Day 2: Exploratory analysis — understand signals
    ↓
Day 4: PPG cleaning — bandpass filter (0.04–1.5 Hz at 4 Hz)
    ↓
Day 5: Feature extraction — 11 HRV features per window
    ↓
Day 6: Sequence building — 75s × 4 Hz = 300 samples/window
    ↓
Day 7: Random Forest baseline — RMSE 23.64 mg/dL
    ↓
Day 8: MLP — RMSE 23.36 mg/dL
    ↓
Day 9: 1D CNN — RMSE 23.83 mg/dL (Google Colab)
    ↓
Day 10: CNN-LSTM — RMSE 23.51 mg/dL (Google Colab)
    ↓
Days 11–13: Analysis, Clarke grid, limitations
```

---

## Limitations

- Small dataset (16 participants) limits deep learning
- 4 Hz downsampled PPG loses heartbeat morphology
- No personalised calibration — biggest error source
- Indirect measurement (PPG → autonomic → glucose)

## Future Work

- Process at full 64 Hz resolution
- Personalised fine-tuning per participant
- Multi-modal input (PPG + EDA + temperature)
- 50+ participant dataset
- Transformer architecture

---

## Dependencies

```
Python      3.11
pandas      ≥ 2.0
numpy       ≥ 1.24
scipy       ≥ 1.10
scikit-learn≥ 1.3
torch       ≥ 2.0
neurokit2   ≥ 0.2
matplotlib  ≥ 3.7
```

---

## References

1. Empatica E4 Wristband Documentation
2. Dexcom G6 CGM System
3. Clarke et al. (1987) — Error Grid Analysis
4. Shaffer & Ginsberg (2017) — HRV Overview
5. Hasan et al. (2020) — PPG Glucose Estimation

---

_Built as a 2-week learning project exploring
wearable-based non-invasive glucose monitoring._
