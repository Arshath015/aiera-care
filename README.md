# AIERA Care

AIERA Care is a local, end-to-end prototype for a hospital-connected, voice-first outpatient support platform. It includes a React operations dashboard and a FastAPI multi-agent backend with SQLite persistence.

## Implemented

- Role-gated login for doctor, nurse and administrator demo accounts
- Dashboard metrics and analytics
- Patient search and patient detail profiles
- Source-attributed medical records
- Conversation history and detail timelines
- Doctor workspace
- Escalation ticket workflow with assignment, status and response updates
- Doctor-approved follow-up management
- Agent execution history
- Administrator audit log
- Simulated voice session with patient verification, language selection, browser microphone/speech recognition, browser text-to-speech, agent handoffs and persisted conversation/ticket records
- Emergency symptom guidance and medication/dosage escalation behavior

## Architecture

- `frontend/`: React, TypeScript, Vite, Lucide and Recharts
- `backend/main.py`: FastAPI application, SQLAlchemy models, deterministic seed data and orchestrated voice workflow
- `backend/aiera.db`: Local SQLite database
- SQLAlchemy is used with a PostgreSQL-compatible model shape; set `DATABASE_URL` to a PostgreSQL URL for a deployment database

This prototype uses simulated hospital data and browser/adapter-based voice providers. It is not a real telephony or clinical system.

## Run locally

Backend:

```powershell
cd D:\Projects\aiera-care\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8017
```

Frontend:

```powershell
cd D:\Projects\aiera-care\frontend
npm install
npm run dev
```

Open the separate portals:

- Hospital/staff portal: `http://127.0.0.1:4173/hospital`
- Patient voice portal: `http://127.0.0.1:4173/patient`

Both use the same backend on dedicated port `8017`.

## Demo accounts

| Username | Password | Role |
|---|---|---|
| doctor | demo | Doctor |
| nurse | demo | Nurse |
| admin | demo | Administrator |

## Groq setup

The backend loads `backend/.env` on startup. Copy `backend/.env.example` to that private filename and populate only newly issued Groq credentials as `GROQ_API_KEY_1` through `GROQ_API_KEY_12`. Do not paste credentials into chat or commit `.env` files. Restart the backend after changes.

The provider rotates keys between requests and retries another key after rate-limit or invalid-key responses. Rate-limited keys are cooled down using Groq's `Retry-After` header when available. `/api/voice/provider` reports provider availability without revealing secrets. Without configured keys, the voice demo still responds from authorized records using a local deterministic fallback.

When Groq is enabled, the model receives a normalized record category and matching synthetic record excerpts only; raw caller text and patient or clinician identifiers are not sent. Use only synthetic demo data unless your organization has approved the required privacy, consent, and vendor arrangements. Emergency triage and clinical-escalation rules run locally before any model call.

## Patient call demo

1. Open `/patient`; this portal contains only the patient call experience.
2. Enter the patient's ID or OP ID, consent, then speak the registered name to verify. If browser speech recognition is unavailable, the demo allows the name to be typed. For example, David is `PAT-1007` / `OP-261121` and Sam is `PAT-1008` / `OP-261122`.
3. Use the iPhone-style call controls, microphone or text input. English is enabled for this demo.
4. Ask "What was my blood pressure?" for a record-grounded response.
5. Ask "Should I increase my medication dose?" or report a symptom to create an escalation ticket when clinical review is needed.
6. Open `/hospital` and sign in to review the same conversation, agent activity and ticket. New open escalations are reflected by the hospital notification badge. Open an escalation's chat to review the call context and reply; the reply is saved to that shared conversation and presented to the patient on their next verified call.

In the hospital portal's Medical records section, select a patient from the name, Patient ID and OP ID dropdown. Doctors and administrators can edit records; saving updates the source, author and audit log. Patient detail and conversation pages include a visible back link. Escalation chats open the patient's records in a side panel, so the conversation stays available.

## Local natural voice model

The patient call uses **Kokoro-82M ONNX** for Aiera Care text-to-speech and **faster-whisper `small.en`** for English speech-to-text. Both run locally through FastAPI and require no voice API key.

Backend model files:

- `backend/kokoro-v1.0.onnx`
- `backend/voices-v1.0.bin`
- Whisper is downloaded into the faster-whisper cache when first used.

The Kokoro model files are intentionally excluded from Git. Download them from the [Kokoro ONNX model releases](https://github.com/thewh1teagle/kokoro-onnx/releases) and install the Python packages with `pip install -r backend/requirements.txt`.

Patient calls are created only after the ID-and-name check. Name matching uses the browser's English speech transcript (with a typed fallback) and is not production-grade identity or voice-biometric verification. Patient tokens are scoped to that patient; staff APIs reject patient tokens. The patient portal cannot open hospital routes or retrieve another patient's records.

## Environment variables

- `DATABASE_URL`: SQLAlchemy database URL; defaults to `sqlite:///./aiera.db`
- `AIERA_SECRET`: JWT signing secret; change before deployment
- `GROQ_API_KEY_1` through `GROQ_API_KEY_12`: optional Groq API keys, read from `backend/.env`
- `GROQ_MODEL`: optional Groq chat model override

Copy `backend/.env.example` to `backend/.env` and add keys there. The private file is ignored by Git. Never put API keys in the frontend environment.

## Tests

```powershell
cd D:\Projects\aiera-care\backend
.\.venv\Scripts\python.exe -m unittest -v test_groq_provider
.\.venv\Scripts\python.exe -m py_compile main.py groq_provider.py

cd D:\Projects\aiera-care\frontend
npm run build
```

## Safety boundary

The demo never creates diagnoses or prescriptions. It retrieves only records for the selected fictional patient and escalates medication changes or uncertain requests. Emergency guidance is returned immediately before or alongside ticket creation.
