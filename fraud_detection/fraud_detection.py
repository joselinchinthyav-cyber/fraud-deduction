import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("transactions.csv")

# Preprocess
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data.drop("Class", axis=1))  # 'Class' = fraud label

# Model
iso_forest = IsolationForest(contamination=0.01, random_state=42)
y_pred = iso_forest.fit_predict(X_scaled)

# Convert predictions (-1 = fraud, 1 = normal)
data["Fraud_Prediction"] = [1 if val == -1 else 0 for val in y_pred]

print(data[["Fraud_Prediction"]].value_counts())
