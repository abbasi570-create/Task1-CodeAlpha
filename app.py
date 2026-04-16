# ==============================
# CREDIT RISK PREDICTION PROJECT
# ==============================

import pandas as pd
import numpy as np

# Models
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==============================
# STEP 1: LOAD DATA
# ==============================
df = pd.read_csv("credit_data.csv")

print("\n📊 Dataset Preview:")
print(df.head())

# ==============================
# STEP 2: FEATURES & TARGET
# ==============================
X = df.drop("default", axis=1)
y = df["default"]

# ==============================
# STEP 3: TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# STEP 4: MODELS
# ==============================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100)
}

# ==============================
# STEP 5: TRAIN + EVALUATE
# ==============================
for name, model in models.items():
    print("\n==============================")
    print(f"🚀 {name}")
    print("==============================")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=1))
    print("Recall   :", recall_score(y_test, y_pred, zero_division=1))
    print("F1 Score :", f1_score(y_test, y_pred, zero_division=1))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# ==============================
# STEP 6: BEST MODEL
# ==============================
best_model = RandomForestClassifier(n_estimators=100)
best_model.fit(X_train, y_train)

# ==============================
# STEP 7: SAMPLE PREDICTION
# ==============================
sample = [[55000, 30, 15000, 680, 5, 1]]

prediction = best_model.predict(sample)

print("\n🔮 Sample Prediction:")
if prediction[0] == 0:
    print("✅ Creditworthy (Safe)")
else:
    print("❌ Not Creditworthy (Risky)")