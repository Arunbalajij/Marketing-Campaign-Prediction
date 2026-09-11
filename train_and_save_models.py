import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

# 1. Load Cleaned Dataset

df = pd.read_csv(r'E:\Pandas course\ML Project\venv\combined_campaign_data.csv')
# 2. Define Targets
y_class = (df['Profit_Loss_Flag'] == 'Profit').astype(int)
y_reg = df['Revenue'].fillna(df['Revenue'].median())

# 3. Exclude Leakage Variables
leakage_cols = ['Revenue', 'Acquisition_Cost', 'ROI', 'Is_Profit', 'Profit_Loss_Flag', 'Campaign_ID', 'Date']
X = df.drop(columns=[c for c in leakage_cols if c in df.columns])

# 4. Fill Missing Values
for col in X.select_dtypes(include=[np.number]).columns:
    X[col] = X[col].fillna(X[col].median())
for col in X.select_dtypes(include=['object']).columns:
    X[col] = X[col].fillna(X[col].mode()[0])

# 5. Feature Engineering Ratios
X['CTR'] = X['Clicks'] / (X['Impressions'] + 1)
X['Conversion_Rate'] = X['Conversions'] / (X['Clicks'] + 1)
X['Lead_Conversion_Ratio'] = X['Conversions'] / (X['Leads'] + 1)
X['Engagement_Per_Click'] = X['Engagement_Score'] / (X['Clicks'] + 1)

# 6. One-Hot Encoding
X_encoded = pd.get_dummies(X, drop_first=True)

# 7. Train Models
clf = HistGradientBoostingClassifier(max_iter=150, random_state=42)
clf.fit(X_encoded, y_class)

reg = HistGradientBoostingRegressor(max_iter=150, random_state=42)
reg.fit(X_encoded, y_reg)

# 8. Save Artifacts
joblib.dump(clf, 'classifier_model.pkl')
joblib.dump(reg, 'regressor_model.pkl')
joblib.dump(X_encoded.columns.tolist(), 'feature_columns.pkl')

print("Models and feature column structures saved successfully!")