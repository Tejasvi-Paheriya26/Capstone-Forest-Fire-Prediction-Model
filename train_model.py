# ======================================
#  Forest Fire Prediction - FINAL FIX
# ======================================

import pandas as pd
import random
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

#  DELETE OLD MODEL (IMPORTANT)
if os.path.exists("forest_fire_model.pkl"):
    os.remove("forest_fire_model.pkl")

# Load dataset
df = pd.read_csv("forestfires 21.csv")

# Add Country column
countries = ["India", "USA", "Brazil", "Australia", "Canada"]
df["Country"] = [random.choice(countries) for _ in range(len(df))]

# Create Fire Risk
def classify_fire(area):
    if area == 0:
        return "Safe"
    elif area < 10:
        return "Moderate"
    else:
        return "High Risk"

df["Fire_Risk"] = df["area"].apply(classify_fire)

# Drop unnecessary columns
if "month" in df.columns and "day" in df.columns:
    df.drop(["month", "day"], axis=1, inplace=True)

#  REMOVE area (VERY IMPORTANT FIX)
df.drop("area", axis=1, inplace=True)

# Encoding
le_country = LabelEncoder()
le_target = LabelEncoder()

df["Country"] = le_country.fit_transform(df["Country"])
df["Fire_Risk"] = le_target.fit_transform(df["Fire_Risk"])

# Features & Target
X = df.drop("Fire_Risk", axis=1)
y = df["Fire_Risk"]

print(" Total Features Used:", X.shape[1])  # should be 11

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Accuracy
acc = accuracy_score(y_test, model.predict(X_test))
print(" Accuracy:", acc)

# Save new model
joblib.dump({
    "model": model,
    "le_country": le_country,
    "le_target": le_target
}, "forest_fire_model.pkl")

print(" NEW MODEL SAVED (11 features)")