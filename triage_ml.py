import joblib
import pandas as pd

_ARTIFACT = joblib.load("maternal_risk_model.joblib")
_MODEL = _ARTIFACT["model"]
_FEATURES = _ARTIFACT["features"]
_LABEL_MAP = _ARTIFACT["label_map"]


def predict_maternal_risk(
    age: int,
    systolic_bp: float,
    diastolic_bp: float,
    blood_sugar_mmol: float,
    body_temp_f: float,
    heart_rate: float,
) -> dict:
    pulse_pressure = systolic_bp - diastolic_bp
    map_val = diastolic_bp + (pulse_pressure / 3.0)
    shock_index = heart_rate / systolic_bp if systolic_bp > 0 else 0.0

    row = pd.DataFrame([{
        "Age": age,
        "SystolicBP": systolic_bp,
        "DiastolicBP": diastolic_bp,
        "BS": blood_sugar_mmol,
        "BodyTemp": body_temp_f,
        "HeartRate": heart_rate,
        "PulsePressure": pulse_pressure,
        "MAP": map_val,
        "ShockIndex": shock_index,
    }])[_FEATURES]

    pred_idx = int(_MODEL.predict(row)[0])
    probs = _MODEL.predict_proba(row)[0]

    return {
        "ml_risk_level": _LABEL_MAP[pred_idx],
        "probabilities": {
            _LABEL_MAP[i]: round(float(p), 3) for i, p in enumerate(probs)
        },
        "engineered_vitals": {
            "pulse_pressure": round(pulse_pressure, 1),
            "mean_arterial_pressure": round(map_val, 1),
            "shock_index": round(shock_index, 2),
        },
    }