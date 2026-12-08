# MatruShield — Offline-First Maternal Risk Screening & Referral System (Extended PMSMA)

An offline-first Clinical Decision Support System (CDSS) built for rural Accredited Social Health Activists (ASHAs), ANMs, and First Referral Unit (FRU) Medical Officers, aligned with India's **Extended Pradhan Mantri Surakshit Matritva Abhiyan (PMSMA)** protocol.

## Key Capabilities
- **4-Color MCP Card Triage:** Digitizes the official Mother and Child Protection (MCP) risk sticker system (**Green**, **Yellow**, **Blue — PIH Alert**, and **Red — Urgent FRU Referral**).
- **Safety-First Hybrid Engine:** Combines deterministic PMSMA/WHO red-flag rules (zero false negatives on life-threatening signs) with a machine learning risk stratification layer.
- **Leakage-Free Clinical ML Pipeline:** Deduplicated the UCI Maternal Health Risk dataset (`1,014 -> 452` unique patient records) prior to splitting, engineered **Pulse Pressure**, **Mean Arterial Pressure (MAP)**, and **Shock Index**, and benchmarked Random Forest, XGBoost, and SVM via 5-fold stratified cross-validation (**SVM: 78% High-Risk Recall**).
- **Offline-First & Closed-Loop Referrals:** Supports idempotent batch sync (`POST /api/v1/sync`) via client-generated UUIDs and tracks referrals from field triage to FRU arrival (`PENDING -> ARRIVED -> ADMITTED -> DISCHARGED`).

## Quick Start
```bash
pip install -r requirements.txt
python test_demo.py
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
