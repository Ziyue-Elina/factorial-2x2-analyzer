# factorial-2x2-analyzer

Hi! This is a pure Python **2×2 Factorial Experiment Analyzer** built with `pandas`, `scipy`, `plotly`, and `streamlit`. It uses real TikTok engagement data (500 videos) to test how two factors—like **Video Length** (Short vs. Long) and **Creator Type** (Verified vs. Non-Verified)—affect engagement together.

## What It Does

1. **Two-Way ANOVA in Pure Python**: Calculates the main effect of Factor A, the main effect of Factor B, and their **A × B Interaction Effect**.
2. **Classic Interaction Plot**: Shows whether the two lines cross or stay parallel so you can spot interactions at a glance.
3. **Interactive Controls**: Pick any two 2-level factors, choose your outcome metric, adjust the significance level ($\alpha$) slider, or upload your own CSV.

## Run It Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
