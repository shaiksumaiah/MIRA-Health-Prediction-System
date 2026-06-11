import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import pickle
import os

# Set seed for reproducibility
np.random.seed(42)

# Generate synthetic dataset
n_samples = 1000

# Generating random realistic values
# Glucose: 70 - 200
glucose = np.random.randint(70, 200, n_samples)
# Haemoglobin: 8.0 - 18.0
haemoglobin = np.round(np.random.uniform(8.0, 18.0, n_samples), 1)
# Cholesterol: 120 - 300
cholesterol = np.random.randint(120, 300, n_samples)

# Rule-based generation of labels to make the model learn something sensible
labels = []
for g, h, c in zip(glucose, haemoglobin, cholesterol):
    risk_factors = 0
    if g > 140:
        risk_factors += 1
    if h < 11.0 or h > 17.5:
        risk_factors += 1
    if c > 200:
        risk_factors += 1
        
    if risk_factors == 0:
        labels.append("Healthy")
    elif risk_factors == 1:
        labels.append("Monitor: Mild Risk")
    else:
        labels.append("High Risk: Consult Doctor")

# Create DataFrame
df = pd.DataFrame({
    'glucose': glucose,
    'haemoglobin': haemoglobin,
    'cholesterol': cholesterol,
    'remarks': labels
})

# Features and target
FEATURES = ['glucose', 'haemoglobin', 'cholesterol']
X = df[FEATURES]
y = df['remarks']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a pipeline with scaling and Random Forest
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train model
print("Training the model...")
pipeline.fit(X_train, y_train)

# Evaluate
accuracy = pipeline.score(X_test, y_test)
print(f"Model accuracy on test set: {accuracy:.2f}")

# Ensure ml_model directory exists
os.makedirs("ml_model", exist_ok=True)

# Save model
model_path = "ml_model/health_predictor.pkl"
with open(model_path, 'wb') as f:
    pickle.dump(pipeline, f)

print(f"Model successfully saved to {model_path}")
