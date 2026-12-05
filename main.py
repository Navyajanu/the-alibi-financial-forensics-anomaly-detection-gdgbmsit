import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load datasets
train = pd.read_csv(BASE_DIR / "Train.csv")
test = pd.read_csv(BASE_DIR / "test.csv")
sample = pd.read_csv(BASE_DIR / "sample_submission.csv")

print("ALL DATASETS LOADED SUCCESSFULLY!")

print("\nTRAIN DATA SHAPE:")
print(train.shape)

print("\nTEST DATA SHAPE:")
print(test.shape)

print("\nSAMPLE SUBMISSION SHAPE:")
print(sample.shape)

print("\nTRAIN COLUMNS:")
print(train.columns.tolist())

print("\nTEST COLUMNS:")
print(test.columns.tolist())

print("\nSAMPLE SUBMISSION COLUMNS:")
print(sample.columns.tolist())
print("\n========== DATASET SUMMARY ==========")

print("Total training transactions:", len(train))
print("Total testing transactions:", len(test))

print("\n========== TRAINING COLUMNS ==========")
print(train.columns.tolist())

print("\n========== MISSING VALUES ==========")
print(train.isnull().sum())

print("\n========== FRAUD ANALYSIS ==========")

if "isFraud" in train.columns:
    print(train["isFraud"].value_counts())
    print("\nFraud percentages:")
    print(train["isFraud"].value_counts(normalize=True) * 100)
else:
    print("isFraud column not found in training data.")

print("\n========== FIRST 5 TRANSACTIONS ==========")
print(train.head())
print("\n========== THE ALIBI: DATASET REPORT ==========")

print("\n1. DATASET SIZE")
print("Training:", train.shape)
print("Testing:", test.shape)

print("\n2. FRAUD COUNTS")
print(train["isFraud"].value_counts())

print("\n3. FRAUD PERCENTAGE")
print(train["isFraud"].value_counts(normalize=True) * 100)

print("\n4. MISSING VALUES")
print(train.isnull().sum())

print("\n5. DUPLICATE ROWS")
print(train.duplicated().sum())

print("\n6. TRANSACTION TYPES")
print(train["type"].value_counts())
print("\n========== FRAUD BY TRANSACTION TYPE ==========")

fraud_analysis = train.groupby("type").agg(
    total_transactions=("isFraud", "count"),
    fraudulent_transactions=("isFraud", "sum")
)

fraud_analysis["fraud_percentage"] = (
    fraud_analysis["fraudulent_transactions"] /
    fraud_analysis["total_transactions"] * 100
)

print(fraud_analysis.sort_values(
    by="fraudulent_transactions",
    ascending=False
))

print("\n========== FRAUD TRANSACTION DETAILS ==========")

print(
    train[train["isFraud"] == 1]
    [["type", "amount", "step"]]
    .head(10)
)
print("\n===== FRAUD COUNT BY TRANSACTION TYPE =====")

fraud_data = train[train["isFraud"] == 1]

print(fraud_data["type"].value_counts())

print("\n===== FRAUD AMOUNT STATISTICS =====")

print(
    fraud_data.groupby("type")["amount"]
    .agg(["count", "mean", "min", "max"])
)

print("\n===== TOTAL FRAUD CASES =====")
print(len(fraud_data))
# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================

import numpy as np
from sklearn.model_selection import train_test_split

print("\n========== DATA PREPROCESSING ==========")

# Check missing values
print("\nMissing values before preprocessing:")
print(train.isnull().sum())

# Keep the original datasets safe
train_processed = train.copy()
test_processed = test.copy()

# ==========================================
# STEP 3: FEATURE ENGINEERING
# ==========================================

def create_features(df):

    df = df.copy()

    # 1. Log transformation of transaction amount
    if "amount" in df.columns:
        df["log_amount"] = np.log1p(df["amount"].clip(lower=0))

    # 2. Sender balance error
    if all(c in df.columns for c in
           ["oldbalanceOrg", "newbalanceOrig", "amount"]):

        df["errorBalanceOrig"] = (
            df["oldbalanceOrg"]
            - df["amount"]
            - df["newbalanceOrig"]
        )

    # 3. Receiver balance error
    if all(c in df.columns for c in
           ["oldbalanceDest", "newbalanceDest", "amount"]):

        df["errorBalanceDest"] = (
            df["oldbalanceDest"]
            + df["amount"]
            - df["newbalanceDest"]
        )

    # 4. Extract transaction hour and day
    if "step" in df.columns:

        df["hour"] = df["step"] % 24
        df["day"] = df["step"] // 24

    # 5. Identify large transactions
    if "amount" in df.columns:

        df["is_large_transaction"] = (
            df["amount"] > 200000
        ).astype(int)

    return df


# Apply feature engineering
train_processed = create_features(train_processed)
test_processed = create_features(test_processed)

print("\nFeature engineering completed!")

print("\nNew training columns:")
print(train_processed.columns.tolist())

print("\nTraining dataset shape:")
print(train_processed.shape)

print("\nTesting dataset shape:")
print(test_processed.shape)


# ==========================================
# STEP 4: PREPARE FEATURES AND TARGET
# ==========================================

if "isFraud" not in train_processed.columns:
    raise ValueError("isFraud column not found!")

# Separate target variable
y = train_processed["isFraud"]

# Remove target from input features
X = train_processed.drop(columns=["isFraud"])

# Remove high-cardinality identifiers and rule-based flag
columns_to_drop = [
    "nameOrig",
    "nameDest",
    "isFlaggedFraud"
]

X = X.drop(
    columns=columns_to_drop,
    errors="ignore"
)

X_test = test_processed.drop(
    columns=columns_to_drop,
    errors="ignore"
)

# Make sure training and testing columns match
X_test = X_test.reindex(columns=X.columns)

print("\nFeatures prepared successfully!")

print("X shape:", X.shape)
print("y shape:", y.shape)
print("X_test shape:", X_test.shape)


# ==========================================
# STEP 5: TRAIN-VALIDATION SPLIT
# ==========================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT RESULTS ==========")

print("Training features:", X_train.shape)
print("Validation features:", X_valid.shape)

print("Training fraud cases:", y_train.sum())
print("Validation fraud cases:", y_valid.sum())

print("\nDATA PREPROCESSING AND FEATURE ENGINEERING COMPLETED!")
# ==========================================
# STEP 6: RANDOM FOREST MODEL TRAINING
# ==========================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

print("\n========== RANDOM FOREST MODEL ==========")

# Identify categorical and numerical columns
categorical_cols = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_cols = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"),
         numerical_cols),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ]
)

# Random Forest pipeline
rf_model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Train model
print("\nTraining Random Forest model...")

rf_model.fit(X_train, y_train)

print("Model training completed!")

# Predictions
y_pred = rf_model.predict(X_valid)

y_prob = rf_model.predict_proba(X_valid)[:, 1]

# Evaluation
print("\n========== MODEL EVALUATION ==========")

print("\nClassification Report:")
print(classification_report(y_valid, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_valid, y_pred))

print("\nROC-AUC Score:")
print(roc_auc_score(y_valid, y_prob))

print("\nRANDOM FOREST MODEL COMPLETED!")
# ==========================================
# STEP 7: XGBOOST MODEL TRAINING
# ==========================================

from xgboost import XGBClassifier
from sklearn.base import clone
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

print("\n========== XGBOOST MODEL ==========")

# Handle class imbalance
scale_weight = (
    (y_train == 0).sum() /
    (y_train == 1).sum()
)

# Create XGBoost pipeline
xgb_model = Pipeline([
    ("preprocessor", clone(preprocessor)),

    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    ))
])

# Train model
print("\nTraining XGBoost model...")

xgb_model.fit(X_train, y_train)

print("XGBoost training completed!")

# Generate predictions
xgb_pred = xgb_model.predict(X_valid)

xgb_prob = xgb_model.predict_proba(X_valid)[:, 1]

# Evaluate model
print("\n========== XGBOOST EVALUATION ==========")

print("\nClassification Report:")
print(classification_report(y_valid, xgb_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_valid, xgb_pred))

print("\nROC-AUC Score:")
print(roc_auc_score(y_valid, xgb_prob))

print("\nPR-AUC Score:")
print(average_precision_score(y_valid, xgb_prob))

print("\nXGBOOST MODEL COMPLETED!")
# ==========================================
# STEP 8: MODEL COMPARISON
# ==========================================

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

print("\n========== MODEL COMPARISON ==========")

models = {
    "Random Forest": (rf_model, y_pred, y_prob),
    "XGBoost": (xgb_model, xgb_pred, xgb_prob)
}

for name, (model, pred, prob) in models.items():

    print("\nMODEL:", name)

    print("ROC-AUC:",
          roc_auc_score(y_valid, prob))

    print("PR-AUC:",
          average_precision_score(y_valid, prob))

    print("Precision:",
          precision_score(y_valid, pred, zero_division=0))

    print("Recall:",
          recall_score(y_valid, pred, zero_division=0))

    print("F1 Score:",
          f1_score(y_valid, pred, zero_division=0))

print("\nMODEL COMPARISON COMPLETED!")
# ==========================================
# STEP 9: THRESHOLD OPTIMIZATION
# ==========================================

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

print("\n========== THRESHOLD OPTIMIZATION ==========")

best_threshold = 0.5
best_f1 = 0

for threshold in np.arange(0.05, 0.96, 0.05):

    predictions = (xgb_prob >= threshold).astype(int)

    precision = precision_score(
        y_valid, predictions, zero_division=0
    )

    recall = recall_score(
        y_valid, predictions, zero_division=0
    )

    f1 = f1_score(
        y_valid, predictions, zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("\n========== BEST THRESHOLD ==========")

print("Best threshold:", best_threshold)
print("Best F1-score:", best_f1)

print("\nTHRESHOLD OPTIMIZATION COMPLETED!")
# ==========================================
# STEP 10: CHECK SUBMISSION FORMAT
# ==========================================

print("\n========== SUBMISSION FORMAT ==========")

print("\nSample submission columns:")
print(sample.columns.tolist())

print("\nFirst 5 sample submission rows:")
print(sample.head())

print("\nTest dataset columns:")
print(test.columns.tolist())

print("\nTest dataset shape:")
print(test.shape)

print("\nSUBMISSION FORMAT CHECK COMPLETED!")
# ==========================================
# STEP 10: GENERATE FRAUD PREDICTIONS
# ==========================================

print("\n========== FRAUD PREDICTION ==========")

# Use the trained XGBoost model
print("\nGenerating fraud probabilities...")

test_probabilities = xgb_model.predict_proba(X_test)[:, 1]

# Apply optimized threshold
test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFraud predictions generated successfully!")

# ==========================================
# STEP 11: PREDICTION SUMMARY
# ==========================================

print("\n========== PREDICTION SUMMARY ==========")

total_transactions = len(test_predictions)

fraud_count = int(test_predictions.sum())

normal_count = total_transactions - fraud_count

print("Total test transactions:", total_transactions)

print("Predicted fraud transactions:", fraud_count)

print("Predicted normal transactions:", normal_count)

print("Fraud percentage:",
      round(fraud_count / total_transactions * 100, 2), "%")

# ==========================================
# STEP 12: CREATE SUBMISSION FILE
# ==========================================

print("\n========== CREATING SUBMISSION FILE ==========")

submission = sample.copy()

# Check submission format
if len(submission) != len(test_predictions):
    raise ValueError(
        "Sample submission and test dataset row counts do not match!"
    )

# Identify target column
target_column = "isFraud"

if target_column not in submission.columns:
    raise ValueError(
        f"Target column '{target_column}' not found. "
        f"Available columns: {submission.columns.tolist()}"
    )

# Insert predictions
submission[target_column] = test_predictions

# Save submission
submission.to_csv(
    BASE_DIR / "submission.csv",
    index=False
)

print("\nSUBMISSION FILE CREATED SUCCESSFULLY!")

print("\nSaved file:", BASE_DIR / "submission.csv")

print("\nFirst 10 predictions:")
print(submission.head(10))

print("\n========== FRAUD PREDICTION COMPLETED ==========")
# ==========================================
# STEP 11: SAVE TRAINED MODEL
# ==========================================

import joblib

print("\n========== SAVING TRAINED MODEL ==========")

# Save model and threshold together
model_bundle = {
    "model": xgb_model,
    "threshold": best_threshold,
    "features": X.columns.tolist()
}

joblib.dump(
    model_bundle,
    BASE_DIR / "alibi_fraud_model.pkl"
)

print("MODEL SAVED SUCCESSFULLY!")

print("File: alibi_fraud_model.pkl")

print("\nTHE ALIBI MODEL SAVING COMPLETED!")
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# ==========================================
# THE ALIBI - FRAUD DETECTION DASHBOARD
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="THE ALIBI | Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# Load saved model
@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "alibi_fraud_model.pkl"
    )

bundle = load_model()

model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def create_features(df):

    df = df.copy()

    if "amount" in df.columns:
        df["log_amount"] = np.log1p(
            df["amount"].clip(lower=0)
        )

    if all(c in df.columns for c in [
        "oldbalanceOrg",
        "newbalanceOrig",
        "amount"
    ]):
        df["errorBalanceOrig"] = (
            df["oldbalanceOrg"]
            - df["amount"]
            - df["newbalanceOrig"]
        )

    if all(c in df.columns for c in [
        "oldbalanceDest",
        "newbalanceDest",
        "amount"
    ]):
        df["errorBalanceDest"] = (
            df["oldbalanceDest"]
            + df["amount"]
            - df["newbalanceDest"]
        )

    if "step" in df.columns:
        df["hour"] = df["step"] % 24
        df["day"] = df["step"] // 24

    if "amount" in df.columns:
        df["is_large_transaction"] = (
            df["amount"] > 200000
        ).astype(int)

    return df


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("🔍 THE ALIBI")
st.subheader(
    "Financial Forensics & Anomaly Detection System"
)

st.markdown(
    "AI-powered financial transaction fraud detection"
)

st.divider()

st.sidebar.title("THE ALIBI")
st.sidebar.caption("Fraud Detection System")

st.sidebar.write(
    f"Detection threshold: {threshold:.2f}"
)

st.sidebar.success("Model loaded successfully")


# ==========================================
# UPLOAD TRANSACTION DATA
# ==========================================

st.header("📂 Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    # Feature engineering
    processed = create_features(df)

    # Remove identifiers and target if present
    processed = processed.drop(
        columns=[
            "isFraud",
            "nameOrig",
            "nameDest",
            "isFlaggedFraud"
        ],
        errors="ignore"
    )

    # Match training feature columns
    X_input = processed.reindex(
        columns=features
    )

    # Generate predictions
    probabilities = model.predict_proba(
        X_input
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Results
    results = df.copy()

    results["fraud_probability"] = probabilities

    results["fraud_prediction"] = predictions

    results["fraud_status"] = np.where(
        predictions == 1,
        "FRAUD",
        "NORMAL"
    )

    # ======================================
    # KPI CARDS
    # ======================================

    total = len(results)

    fraud_count = int(predictions.sum())

    normal_count = total - fraud_count

    fraud_rate = (
        fraud_count / total * 100
        if total > 0 else 0
    )

    st.header("📊 Fraud Detection Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total:,}"
    )

    col2.metric(
        "Fraud Detected",
        f"{fraud_count:,}"
    )

    col3.metric(
        "Normal Transactions",
        f"{normal_count:,}"
    )

    col4.metric(
        "Predicted Fraud Rate",
        f"{fraud_rate:.2f}%"
    )

    st.divider()

    # ======================================
    # CHARTS
    # ======================================

    st.header("📈 Transaction Analysis")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        status_data = pd.DataFrame({
            "Status": ["Fraud", "Normal"],
            "Count": [fraud_count, normal_count]
        })

        fig1 = px.pie(
            status_data,
            names="Status",
            values="Count",
            title="Fraud vs Normal Transactions",
            hole=0.45
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with chart_col2:

        if "type" in results.columns:

            type_data = results.groupby(
                ["type", "fraud_status"]
            ).size().reset_index(name="Count")

            fig2 = px.bar(
                type_data,
                x="type",
                y="Count",
                color="fraud_status",
                barmode="group",
                title="Fraud by Transaction Type"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

    # ======================================
    # TRANSACTION RESULTS
    # ======================================

    st.header("🚨 Transaction Prediction Results")

    filter_status = st.selectbox(
        "Filter transactions",
        ["ALL", "FRAUD", "NORMAL"]
    )

    if filter_status == "FRAUD":
        display_data = results[
            results["fraud_status"] == "FRAUD"
        ]

    elif filter_status == "NORMAL":
        display_data = results[
            results["fraud_status"] == "NORMAL"
        ]

    else:
        display_data = results

    st.dataframe(
        display_data,
        use_container_width=True
    )

    # ======================================
    # DOWNLOAD RESULTS
    # ======================================

    csv_data = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Fraud Prediction Report",
        data=csv_data,
        file_name="alibi_fraud_report.csv",
        mime="text/csv"
    )

    st.success(
        "THE ALIBI analysis completed successfully!"
    )

else:

    st.info(
        "Upload your transaction CSV file to begin fraud analysis."
    )

    st.markdown(
        """
        ### Dashboard Features

        - Financial transaction analysis
        - AI-based fraud prediction
        - Fraud probability calculation
        - Fraud vs normal transaction charts
        - Transaction filtering
        - Downloadable fraud reports
        """
    )