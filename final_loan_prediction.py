import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =========================
# Load dataset
# =========================
df = pd.read_csv("loan_prediction.csv")

# Drop ID column
df.drop(columns="Loan_ID", inplace=True)

# Split X and y
X = df.drop(columns="Loan_Status")
y = df["Loan_Status"]


# =========================
# Feature separation
# =========================
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns


# =========================
# Pipelines
# =========================
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)


# =========================
# Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=4,
    stratify=y   # IMPORTANT
)


# =========================
# Model (FIXED PART)
# =========================
lr = LogisticRegression(
    class_weight="balanced",  # VERY IMPORTANT
    max_iter=1000
)

pipe = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", lr)
    ]
)


# =========================
# Train
# =========================
pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)


# =========================
# Evaluation
# =========================
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, pos_label="Y")
rec = recall_score(y_test, y_pred, pos_label="Y")
f1 = f1_score(y_test, y_pred, pos_label="Y")

print("\nFinal Model Performance:")
print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
print("F1 Score :", f1)


# =========================
# Save model
# =========================
with open("final_pred.pkl", "wb") as file:
    pickle.dump(pipe, file)

print("\nModel saved successfully as final_laptop_pred.pkl")
