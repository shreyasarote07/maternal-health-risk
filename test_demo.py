import json
from hybrid_triage import evaluate_pmsma_triage

with open("demo_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("=== Full Hybrid PMSMA Triage Engine Verification ===\n")

for case in data["demo_patients"]:
    res = evaluate_pmsma_triage(
        patient=case["patient"],
        vitals=case["vitals"],
        checklist=case["checklist"],
    )
    matched = "PASS" if res["mcp_sticker"] == case["expected_mcp_sticker"] else "MISMATCH"

    print(f"[{matched}] {case['case_id']} — {case['patient']['name']}")
    print(f"  Expected vs Actual : {case['expected_mcp_sticker']} -> {res['mcp_sticker']} ({res['triage_tier']})")
    print(f"  Clinical Reasons   : {res['triggered_reasons']}")
    print(f"  Action & Facility  : {res['recommended_action']}")
    print(f"  ML Advisory        : {res['ml_advisory']['ml_risk_level'].upper()} {res['ml_advisory']['probabilities']}\n")