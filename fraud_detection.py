import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

print("Loading Dataset...")

train = pd.read_csv("fraudTrain.csv")
test = pd.read_csv("fraudTest.csv")

# -------------------------
# Feature Engineering
# -------------------------

for df in [train, test]:

    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"]
    )

    # Extract transaction hour
    df["transaction_hour"] = (
        df["trans_date_trans_time"].dt.hour
    )

    # Customer age
    df["dob"] = pd.to_datetime(df["dob"])

    df["customer_age"] = (
        df["trans_date_trans_time"].dt.year
        - df["dob"].dt.year
    )

    # Distance between customer and merchant

    df["distance"] = np.sqrt(
        (df["lat"] - df["merch_lat"])**2 +
        (df["long"] - df["merch_long"])**2
    )

# Selected Features

features = [
    "amt",
    "city_pop",
    "transaction_hour",
    "customer_age",
    "distance",
    "category",
    "gender",
    "state"
]

# Encode categorical variables

encoders = {}

for col in ["category", "gender", "state"]:

    le = LabelEncoder()

    train[col] = le.fit_transform(
        train[col]
    )

    test[col] = le.transform(
        test[col]
    )

    encoders[col] = le

X_train = train[features]
y_train = train["is_fraud"]

X_test = test[features]
y_test = test["is_fraud"]

print("\nTraining Random Forest Model...\n")

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Feature Importance

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:\n")
print(importance)

print("\nFraud Detection Completed Successfully!")