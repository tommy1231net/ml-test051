import os
import pandas as pd
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI()

# --- CORS Settings ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load the trained Isolation Forest model (.joblib format)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'iso_forest_model.joblib')

print(f"DEBUG: Loading Isolation Forest model from {model_path}")

try:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Load the scikit-learn model using joblib
    model = joblib.load(model_path)
    print("DEBUG: Isolation Forest model loaded successfully.")
except Exception as e:
    print(f"ERROR: Failed to load model: {e}")
    raise e

# 2. Define the request schema
# Note: 'total_amount' is now a feature used for anomaly detection inference.
class AnomalyDetectionRequest(BaseModel):
    total_amount: float = Field(..., example=15.0)
    trip_distance: float = Field(..., example=2.5)
    pickup_hour: int = Field(..., ge=0, le=23, example=14)
    pickup_day: int = Field(..., ge=1, le=7, example=3)
    passenger_count: int = Field(..., ge=1, example=1)
    pickup_location_id: int = Field(..., example=161)
    dropoff_location_id: int = Field(..., example=237)
    rate_code: int = Field(..., example=1)
    payment_type: int = Field(..., example=1)

@app.post("/predict")
def predict(request: AnomalyDetectionRequest):
    # 3. Data Preparation
    # Features must match the exact order used during training
    feature_names = [
        'total_amount', 'trip_distance', 'pickup_hour', 'pickup_day', 
        'passenger_count', 'pickup_location_id', 'dropoff_location_id', 
        'rate_code', 'payment_type'
    ]
    
    feature_values = [
        request.total_amount, request.trip_distance, request.pickup_hour, 
        request.pickup_day, request.passenger_count, request.pickup_location_id, 
        request.dropoff_location_id, request.rate_code, request.payment_type
    ]
    
    df_input = pd.DataFrame([feature_values], columns=feature_names)

    # 4. Inference: Identify Anomaly
    # predict() returns 1 for normal and -1 for anomaly
    prediction = int(model.predict(df_input)[0])
    is_anomaly = True if prediction == -1 else False
    
    # decision_function() returns the anomaly score
    # Lower/Negative values indicate higher anomaly degree
    raw_score = float(model.decision_function(df_input)[0])
    
    # 5. Status Mapping
    status = "Anomaly Detected" if is_anomaly else "Normal"

    # 6. Return JSON Response
    return {
        "is_anomaly": is_anomaly,
        "status": status,
        "anomaly_score": round(raw_score, 4),
        "input_data": {
            "total_amount": request.total_amount,
            "trip_distance": request.trip_distance
        },
        "metadata": {
            "model_type": "Isolation Forest (Unsupervised)",
            "interpretation": "Negative anomaly_score indicates higher abnormality."
        }
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)