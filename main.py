import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from hybrid_triage import evaluate_pmsma_triage

app = FastAPI(title="PMSMA Maternal Risk Triage API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = Path(__file__).resolve().parent / "demo_data.json"

# In-memory store for hackathon demo (persists while server runs)
SCREENINGS_DB: dict[str, dict] = {}
REFERRALS_DB: dict[str, dict] = {}


class PatientInput(BaseModel):
    name: str
    abha_id: Optional[str] = ""
    age: int
    trimester: int
    village: str
    phone: Optional[str] = ""


class VitalsInput(BaseModel):
    systolic_bp: float
    diastolic_bp: float
    blood_sugar_mmol: float
    body_temp_f: float
    heart_rate: float
    hemoglobin_g_dl: float = 11.0


class ChecklistInput(BaseModel):
    severe_anemia: bool = False
    previous_c_section: bool = False
    history_stillbirth: bool = False
    multiple_pregnancy: bool = False
    hypothyroidism: bool = False
    gestational_diabetes: bool = False
    danger_signs: List[str] = []


class ScreeningRequest(BaseModel):
    client_screening_id: Optional[str] = None
    patient: PatientInput
    vitals: VitalsInput
    checklist: ChecklistInput


class OfflineSyncBatch(BaseModel):
    records: List[ScreeningRequest]


class ReferralStatusUpdate(BaseModel):
    status: str  # PENDING | ARRIVED | ADMITTED | DISCHARGED
    doctor_notes: Optional[str] = ""


def _process_screening(payload: ScreeningRequest) -> dict:
    sid = payload.client_screening_id or str(uuid.uuid4())
    # Idempotent check so offline retries never create duplicates
    if sid in SCREENINGS_DB:
        return SCREENINGS_DB[sid]

    triage = evaluate_pmsma_triage(
        patient=payload.patient.model_dump(),
        vitals=payload.vitals.model_dump(),
        checklist=payload.checklist.model_dump(),
    )

    record = {
        "screening_id": sid,
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "patient": payload.patient.model_dump(),
        "vitals": payload.vitals.model_dump(),
        "checklist": payload.checklist.model_dump(),
        "triage": triage,
    }
    SCREENINGS_DB[sid] = record

    # Auto-create closed-loop referral slip for RED and BLUE cases
    if triage["mcp_sticker"] in {"RED", "BLUE"}:
        ref_id = f"REF-{sid[:8].upper()}"
        REFERRALS_DB[ref_id] = {
            "referral_id": ref_id,
            "screening_id": sid,
            "patient_name": payload.patient.name,
            "village": payload.patient.village,
            "mcp_sticker": triage["mcp_sticker"],
            "reasons": triage["triggered_reasons"],
            "assigned_facility": triage["assigned_facility"],
            "status": "PENDING",
            "doctor_notes": "",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        record["referral"] = REFERRALS_DB[ref_id]

    return record


@app.get("/health")
def health_check():
    return {"status": "online", "protocol": "Extended PMSMA"}


@app.get("/api/v1/demo-data")
def get_demo_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/v1/triage")
def run_triage(payload: ScreeningRequest):
    return _process_screening(payload)


@app.post("/api/v1/sync")
def sync_offline_batch(batch: OfflineSyncBatch):
    synced = [_process_screening(item) for item in batch.records]
    return {"synced_count": len(synced), "records": synced}


@app.get("/api/v1/referrals")
def list_referrals():
    return {"referrals": list(REFERRALS_DB.values())}


@app.patch("/api/v1/referrals/{referral_id}/status")
def update_referral_status(referral_id: str, body: ReferralStatusUpdate):
    if referral_id not in REFERRALS_DB:
        raise HTTPException(status_code=404, detail="Referral ID not found")
    REFERRALS_DB[referral_id]["status"] = body.status.upper()
    REFERRALS_DB[referral_id]["doctor_notes"] = body.doctor_notes
    REFERRALS_DB[referral_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
    return REFERRALS_DB[referral_id]