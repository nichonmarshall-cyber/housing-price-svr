# M5 — Estimating Housing Prices with Support Vector Regression (SVR)

Author: **Nicholas Marshall**

## Overview
This project trains a **Support Vector Regressor (SVR)** with a **linear kernel** to estimate housing prices using the classic **Boston Housing** dataset.  
After fitting the regression model, it also evaluates a simple **binary classification**—labeling homes as “high value” (≥ 25.0) vs “low value” (< 25.0)—to produce a confusion matrix and classification report. (Yes, we’re deliberately thresholding a regression output to get class metrics.)

**Core metrics reported**
- **Regression:** Mean Squared Error (MSE), Explained Variance Score (EVS)  
- **Classification (post-threshold):** Confusion Matrix, Precision/Recall/F1 via Classification Report

## What the code does (TL;DR)
1. **Loads data** from the original CMU URL for the Boston dataset and reshapes it into features/targets.
2. **Shuffles** the dataset to avoid order bias.
3. **Splits** into train/test (80/20).
4. **Trains** a linear-kernel SVR on the training set.
5. **Predicts** prices on the test set and prints **MSE** and **EVS**.
6. **Binarizes** prices at a threshold of **25.0** to create labels and prints:
   - **Confusion matrix** (also plotted)
   - **Classification report**

## Why the Boston dataset note matters
The Boston Housing dataset is widely known but also considered problematic in modern contexts due to ethical and fairness concerns. Many libraries have **deprecated** direct loaders. In this project, the data is read from the historical source: http://lib.stat.cmu.edu/datasets/boston

## Project Structure
- `svr_boston.py` (your script with the logic described above)
- `README.md` (this file)

## Requirements
- **Python:** 3.9–3.12 recommended
- **Packages:**
  - `numpy`
  - `pandas`
  - `matplotlib`
  - `scikit-learn`

### Quick setup
```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 2) Install dependencies
pip install numpy pandas matplotlib scikit-learn
