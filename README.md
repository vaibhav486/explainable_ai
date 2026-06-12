# XAI-IDS: Explainable AI Intrusion Detection Web Dashboard

A premium, interactive cyber-security operations dashboard built with **Streamlit** to demonstrate **Explainable AI (XAI)** techniques (SHAP and LIME) on network intrusion classifiers trained on **IoT-23**, **CTU-13**, and **CICIDS2017** datasets.

---

## Features

- **Multi-Dataset Support**: Instantly swap models trained on different network attack vectors (IoT-23, CTU-13, and CICIDS2017).
- **Manual Parameter Analysis**: Tweak network flow and connection state inputs dynamically via sliders/numbers to see safety ratings and threat classes instantly.
- **SHAP Explanation Visualizations**: Renders bar plots representing how much each feature contributed (positively or negatively) to the classification.
- **LIME Interactive Explainer**: Renders interactive local surrogate model visualizations showing LIME tabular explainer HTML directly.
- **Batch CSV Analysis**: Upload a network capture CSV file, get bulk classifications, see pie chart distributions, and click any row to explain it.
- **Dark CSOC Cyber Theme**: styled using customized neon green/red highlights and clean dashboards.

---

## Installation & Setup

### 1. Install Dependencies
Make sure you have Python installed, then run the pip installation:
```bash
pip install -r requirements.txt
```

### 2. Prepare Models & Datasets
If you have the original dataset files (`iot23.csv`, `CTU-13.csv`, or `CICIDS2017.csv`), place them anywhere in the workspace directory (e.g. inside `Code/` or the root folder).

Run the model training script:
```bash
python train_models.py
```
*Note: If no CSV datasets are found, the script automatically generates synthetic network logs matching the respective schema so you can run and test the dashboard immediately.*

### 3. Run the Dashboard
Start the Streamlit server:
```bash
streamlit run app.py
```
Open the browser at `http://localhost:8501` to view your dashboard.
