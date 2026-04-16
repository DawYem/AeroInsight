import pandas as pd

# Load dataset
df = pd.read_csv("data/flight_data_2024.csv")

# Using smaller sample size of n = 50000
df = df.sample(n=50000, random_state=42)

# Create target
df["is_disrupted"] = (
    (df["cancelled"] == 1) |
    (df["weather_delay"] > 0) |
    (df["late_aircraft_delay"] > 0)
).astype(int)

# Feature engineering
df["is_weekend"] = df["day_of_week"].isin([6, 7]).astype(int)

# Select features
features = [
    "month",
    "day_of_month",
    "day_of_week",
    "is_weekend",
    "dep_time",
    "taxi_out",
    "taxi_in",
    "air_time",
    "distance"
]

# Clean data
df_model = df[features + ["is_disrupted"]].dropna()

# Define X and y
X = df_model[features]
y = df_model["is_disrupted"]

# Split data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

# Predict using probabilities
y_probs = model.predict_proba(X_test)[:, 1]

# Lower threshold
threshold = 0.4
y_pred = (y_probs > threshold).astype(int)

# Evaluate
from sklearn.metrics import accuracy_score, classification_report
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

import pickle
import os

os.makedirs("model", exist_ok=True)

pickle.dump(model, open("model/model.pkl", "wb"))

print("Model saved successfully!")