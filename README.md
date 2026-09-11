# Ml_project1-Campaign-Prediction-
Multi-Brand Marketing Campaign Performance Analysis and Prediction Using Python, and Machine Learning

# 📈 Nykaa & Tira Campaign Performance & Profitability Predictor

An end-to-end Machine Learning solution built to forecast **Campaign Revenue** (Regression) and classify **Profit/Loss Outcomes** (Classification) across combined marketing datasets. 

This repository features a complete ML pipeline—from preprocessing and strict data-leakage prevention to model serialization and an interactive Streamlit web dashboard.

---

## 📌 Features

- **Strict Leakage Prevention:** Financial artifacts and target-derived variables (`Revenue`, `ROI`, `Acquisition_Cost`, `Is_Profit`) are strictly excluded from predictive inputs.
- **Advanced Feature Engineering:** Calculates real-time engagement and funnel metrics (`CTR`, `Conversion_Rate`, `Lead_Conversion_Ratio`, `Engagement_Per_Click`).
- **Dual Machine Learning Engine:**
  - **Regression Model:** Predicts estimated campaign revenue using `HistGradientBoostingRegressor`.
  - **Classification Model:** Predicts binary profitability status (`Profit` vs. `Loss`) using `HistGradientBoostingClassifier` (~86% accuracy, 0.908 ROC-AUC).
- **Interactive Streamlit Dashboard:** Input campaign parameters via sidebar controls, view dual predictions, and visualize campaign performance funnels.

---

## 🛠️ Project Structure

```text
ML Project/
│
├── artifacts/                         # Generated model files (.pkl)
│   ├── classifier_model.pkl           # Trained Profitability Classifier
│   ├── regressor_model.pkl            # Trained Revenue Regressor
│   └── feature_columns.pkl            # Encoded feature structure
│
├── venv/                              # Python Virtual Environment
├── train_and_save_models.py           # Model training & serialization script
├── app.py                             # Interactive Streamlit application
├── README.md                          # Project documentation
└── requirements.txt                   # Project dependencies
└── combined_campaign_data.csv
