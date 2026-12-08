from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from xgboost import XGBClassifier


def load_local_dataset() -> pd.DataFrame:
    folder = Path(__file__).resolve().parent
    candidates = [
        p for p in folder.iterdir()
        if p.suffix.lower() in {".xlsx", ".xls", ".csv"} and p.is_file()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No .xlsx, .xls, or .csv dataset found in {folder}"
        )

    # Prefer a file with 'maternal' in the name, otherwise pick the first spreadsheet/csv
    data_file = next(
        (p for p in candidates if "maternal" in p.name.lower()), candidates[0]
    )
    print(f"Loading dataset: {data_file.name}")

    if data_file.suffix.lower() in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(data_file)
        except ImportError as exc:
            raise ImportError(
                "Run 'pip install openpyxl' to read Excel (.xlsx) files."
            ) from exc
    return pd.read_csv(data_file)


# 1. Load dataset locally
df = load_local_dataset()
df.columns = df.columns.str.strip()
print(f"Raw dataset shape: {df.shape}")

# 2. Remove exact duplicates BEFORE splitting to prevent data leakage
df_clean = df.drop_duplicates().reset_index(drop=True)
print(f"Deduplicated shape: {df_clean.shape} (Removed {len(df) - len(df_clean)} duplicate rows)")


# 3. Clinical Feature Engineering
def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["PulsePressure"] = d["SystolicBP"] - d["DiastolicBP"]
    d["MAP"] = d["DiastolicBP"] + (d["PulsePressure"] / 3.0)
    d["ShockIndex"] = d["HeartRate"] / d["SystolicBP"].replace(0, np.nan)
    return d


LABEL_MAP = {"low risk": 0, "mid risk": 1, "high risk": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

X = engineer_features(df_clean.drop(columns=["RiskLevel"]))
y = df_clean["RiskLevel"].astype(str).str.strip().str.lower().map(LABEL_MAP)

# 4. Stratified Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 5. Define Candidate Models
models = {
    "RandomForest": Pipeline([
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        ))
    ]),
    "XGBoost": Pipeline([
        ("clf", XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            eval_metric="mlogloss", random_state=42
        ))
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=2.0, class_weight="balanced", probability=True, random_state=42))
    ]),
}

# 6. Stratified 5-Fold CV Benchmark
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best_name, best_model, best_score = None, None, -1.0

print("\n--- 5-Fold Cross-Validation Results ---")
for name, pipe in models.items():
    scores = cross_validate(
        pipe, X_train, y_train, cv=cv,
        scoring=["f1_macro", "recall_macro"], n_jobs=-1
    )
    mean_f1 = scores["test_f1_macro"].mean()
    mean_rec = scores["test_recall_macro"].mean()
    print(f"{name:14s} | Macro F1: {mean_f1:.4f} | Macro Recall: {mean_rec:.4f}")
    if mean_f1 > best_score:
        best_score = mean_f1
        best_name = name
        best_model = pipe

# 7. Fit Winner on Full Train Set & Evaluate on Hold-out Test Set
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print(f"\nWinner: {best_name}")
print("\n--- Hold-Out Test Set Report ---")
print(classification_report(
    y_test, y_pred, target_names=["low risk", "mid risk", "high risk"]
))

# 8. Export Artifact Bundle for FastAPI
artifact = {
    "model": best_model,
    "model_name": best_name,
    "features": list(X.columns),
    "label_map": INV_LABEL_MAP,
}
joblib.dump(artifact, "maternal_risk_model.joblib")
print("Saved: maternal_risk_model.joblib")