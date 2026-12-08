import json
from pathlib import Path
from triage_ml import predict_maternal_risk

_DATA_PATH = Path(__file__).resolve().parent / "demo_data.json"
with open(_DATA_PATH, "r", encoding="utf-8") as _f:
    _FACILITIES = json.load(_f)["referral_facilities"]


def _get_nearest_facility(require_fru: bool = False) -> dict:
    candidates = [
        f for f in _FACILITIES if (f["has_fru"] if require_fru else True)
    ]
    return min(candidates, key=lambda x: x["distance_km"])


def evaluate_pmsma_triage(patient: dict, vitals: dict, checklist: dict) -> dict:
    # 1. Run ML inference layer
    ml_out = predict_maternal_risk(
        age=patient["age"],
        systolic_bp=vitals["systolic_bp"],
        diastolic_bp=vitals["diastolic_bp"],
        blood_sugar_mmol=vitals["blood_sugar_mmol"],
        body_temp_f=vitals["body_temp_f"],
        heart_rate=vitals["heart_rate"],
    )

    sbp = vitals["systolic_bp"]
    dbp = vitals["diastolic_bp"]
    bs = vitals["blood_sugar_mmol"]
    hb = vitals.get("hemoglobin_g_dl", 11.0)
    age = patient["age"]
    danger_signs = checklist.get("danger_signs", [])

    red_reasons = []
    blue_reasons = []
    yellow_reasons = []

    # 2. Layer 1: RED (Immediate Life-Threatening / Severe HRP Rules)
    if danger_signs:
        red_reasons.append(f"Danger signs reported: {', '.join(danger_signs)}")
    if sbp >= 160 or dbp >= 110:
        red_reasons.append(f"Severe Hypertension (BP {sbp}/{dbp} mmHg >= 160/110)")
    if checklist.get("severe_anemia") or hb < 7.0:
        red_reasons.append(f"Severe Anemia (Hb {hb} g/dL < 7.0)")
    if vitals["body_temp_f"] >= 101.0:
        red_reasons.append(f"High Maternal Fever ({vitals['body_temp_f']} °F)")

    # 3. Layer 2: BLUE (Pregnancy-Induced Hypertension without severe red flags)
    if (140 <= sbp < 160) or (90 <= dbp < 110):
        blue_reasons.append(f"Pregnancy-Induced Hypertension (BP {sbp}/{dbp} mmHg)")

    # 4. Layer 3: YELLOW (Co-Morbidities, Obstetric History & Mild/Moderate Risk)
    if checklist.get("gestational_diabetes") or bs >= 7.8:
        yellow_reasons.append(f"Elevated Blood Sugar / GDM ({bs} mmol/L)")
    if checklist.get("hypothyroidism"):
        yellow_reasons.append("Hypothyroidism")
    if checklist.get("previous_c_section"):
        yellow_reasons.append("Previous C-Section (LSCS)")
    if checklist.get("history_stillbirth"):
        yellow_reasons.append("History of Stillbirth")
    if checklist.get("multiple_pregnancy"):
        yellow_reasons.append("Twin / Multiple Pregnancy")
    if 7.0 <= hb < 11.0:
        yellow_reasons.append(f"Mild/Moderate Anemia (Hb {hb} g/dL)")
    if age < 18 or age > 35:
        yellow_reasons.append(f"Maternal Age Risk ({age} yrs)")

    # 5. Final MCP Card Sticker Decision (Clinical Priority: RED > BLUE > YELLOW > GREEN)
    high_prob = ml_out["probabilities"]["high risk"]
    mid_prob = ml_out["probabilities"]["mid risk"]

    if red_reasons:
        sticker = "RED"
        tier = "High-Risk / Urgent Referral"
        reasons = red_reasons + blue_reasons + yellow_reasons
        facility = _get_nearest_facility(require_fru=True)
        action = f"Immediate referral to {facility['name']} ({facility['distance_km']} km) + Arrange 108/102 ambulance"
    elif blue_reasons:
        sticker = "BLUE"
        tier = "PIH Alert (Pregnancy-Induced Hypertension)"
        reasons = blue_reasons + yellow_reasons
        facility = _get_nearest_facility(require_fru=False)
        action = f"Medical Officer review at {facility['name']} + Schedule 3 Extended PMSMA follow-ups"
    elif yellow_reasons or mid_prob >= 0.45 or high_prob >= 0.50:
        sticker = "YELLOW"
        tier = "Co-Morbid / Mid-Risk Pregnancy"
        reasons = yellow_reasons or [f"ML Risk Stratification elevated (High-risk prob: {high_prob})"]
        facility = _get_nearest_facility(require_fru=False)
        action = f"Refer to 9th-of-the-month PMSMA Specialist Clinic at {facility['name']}"
    else:
        sticker = "GREEN"
        tier = "Routine / Low-Risk Pregnancy"
        reasons = ["All vitals within normal range and no obstetric danger signs"]
        facility = _get_nearest_facility(require_fru=False)
        action = "Continue standard ANC schedule at Sub-Centre / HWC"

    return {
        "mcp_sticker": sticker,
        "triage_tier": tier,
        "triggered_reasons": reasons,
        "recommended_action": action,
        "assigned_facility": facility,
        "ml_advisory": ml_out,
    }