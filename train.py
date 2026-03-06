import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
import os

# 1. Load the dataset
data_path = 'taxi_data.csv'
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Ensure {data_path} exists in the same directory.")

df = pd.read_csv(data_path)

# 2. Select Features
# For Isolation Forest, 'total_amount' is treated as a feature, not a target.
# The model looks for unusual combinations of these variables.
features = [
    'total_amount', 
    'trip_distance', 
    'pickup_hour', 
    'pickup_day', 
    'passenger_count', 
    'pickup_location_id', 
    'dropoff_location_id', 
    'rate_code', 
    'payment_type'
]

X = df[features]

# 3. Model Definition: Isolation Forest
# n_estimators: Number of trees in the forest.
# contamination: The proportion of outliers in the data set (0.01 = 1%).
# random_state: Ensures reproducibility.
model = IsolationForest(
    n_estimators=100,
    contamination=0.01, 
    random_state=42,
    n_jobs=-1
)

# 4. Training (Fitting)
# Unlike XGBoost, we don't need 'y' (target) here as it is Unsupervised Learning.
print("Starting Isolation Forest training...")
model.fit(X)

# 5. Quick Evaluation / Inspection
# Generate anomaly scores (lower means more anomalous)
# and predictions (1 for normal, -1 for anomaly)
df['scores'] = model.decision_function(X)
df['anomaly'] = model.predict(X)

num_anomalies = (df['anomaly'] == -1).sum()
print(f"Training Complete.")
print(f"Detected {num_anomalies} anomalies in the training set based on 1% contamination.")

# 6. Save the Model
# Scikit-learn models are typically saved using joblib.
model_filename = 'iso_forest_model.joblib'
joblib.dump(model, model_filename)
print(f"Model saved as '{model_filename}'")

# Optional: Show a few anomalies for inspection
print("\nExample Anomalies detected during training:")
print(df[df['anomaly'] == -1][features + ['scores']].head())