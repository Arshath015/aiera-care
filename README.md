# Aiera Care

### The Visit Ends. Care Calls Back.

**Scaler x Wispr Hackathon Finale — “India Runs on Voice”**

Aiera Care closes the gap after an outpatient visit with a voice-first, post-visit care-coordination loop. It answers patient questions from doctor-approved consultation records, uses trusted NIH and FDA DailyMed references where appropriate, and routes questions that need a clinician to the care team.

> **Prototype notice:** The demo callback is simulated in the browser. The app does not place real phone calls or send SMS, and its emergency guidance does not contact emergency services.

## Live Demo

| Portal | URL | Demo access |
| --- | --- | --- |
| Patient app | [aiera-care.vercel.app](https://aiera-care.vercel.app) | Patient Demo ID: **`1001`** — Arshath, with a Cetirizine consultation record |
| Doctor Portal | [aiera-care.vercel.app/hospital](https://aiera-care.vercel.app/hospital) | Username: **`doctor`** · Password: **`demo`** |

### Three-step quick demo

1. **Ask about an approved prescription.** Open the Patient app, select the registered caller number, verify with Patient ID `1001`, and ask: “What medicine did the doctor prescribe?” The answer is grounded in the approved consultation.
2. **Escalate a question the record cannot answer.** Ask: “Can I buy a different brand of calamine lotion?” Confirm that you want to contact the care team. A request appears in the Doctor Portal as a `TKT-...` ticket.
3. **Reply, call back, and show emergency triage.** Reply to the ticket in the Doctor Portal; the simulated patient callback asks for identity verification before speaking the doctor’s response. For the safety demonstration, report a red-flag symptom such as severe bleeding: the assistant gives deterministic guidance to call **112** immediately.

The callback is a browser simulation, not a telephony integration. For a real emergency, call 112 directly.

## How it works

| Area | Current implementation |
| --- | --- |
| Frontend | React + TypeScript, deployed on Vercel |
| Backend and orchestration | FastAPI + LangGraph |
| Hosted database | Neon PostgreSQL for structured records, doctor approval, priority tickets, and transcripts; local development defaults to SQLite |
| Speech recognition | `faster-whisper` with patient/session clinical speech context |
| Speech synthesis | Kokoro 82M; sentence chunks use bounded, ordered prefetch so synthesis can overlap playback |
| Language model | Optional Groq API for natural-language intent and responses |
| Medical grounding | Doctor-approved consultation records plus NIH MedlinePlus / FDA DailyMed references |
| Safety and privacy | Caller phone + Patient ID verification, record-scoped answers, internal control-tag sanitization, and deterministic red-flag triage |

### Voice and care-coordination flow

```text
Patient speaks
  -> phone and Patient ID verification
  -> faster-whisper transcription with session context
  -> LangGraph intent, record retrieval, and safety checks
  -> concise, grounded response
  -> Kokoro speech synthesis with bounded prefetch and ordered playback

Needs clinician review
  -> patient confirms request
  -> priority ticket in the Doctor Portal
  -> doctor replies
  -> simulated callback verifies identity and reads the response aloud
```

The `[[ASK_CARE_TEAM]]` marker is an internal orchestration signal. It is detected before sanitization so escalation behavior remains intact, then removed from patient-facing text and speech.

## Testing and validation

| Check | Result |
| --- | ---: |
| Backend test suite | 241 passing tests |
| Frontend test suite | 39 passing tests |
| Clinical-answer benchmark | 19/20 |
| Escalation benchmark | 6/6 |
| Urgency-phrase benchmark | 36/36 |
| Caller-ID checks | 5/5 |

These are hackathon prototype validation results, not clinical certification or a substitute for clinical review.

Run the suites locally:

```powershell
python -m unittest discover -s backend
Set-Location frontend
npm ci
npm test
npm run build
```

## Run locally

### Requirements

- Python 3.12+
- Node.js 22+
- A microphone-enabled browser for voice interactions

### Backend

From the repository root, create a backend environment file from the safe template, install dependencies, and start FastAPI:

```powershell
Set-Location backend
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --host 127.0.0.1 --port 8017
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`.

The local database defaults to SQLite at `backend/aiera.db`. To use Neon or another PostgreSQL service, set `DATABASE_URL` in `backend/.env` to its PostgreSQL connection URL. The backend also accepts `DATABASE_POSTGRES_URL` and `DATABASE_POSTGRES_PRISMA_URL` for hosted deployments.

For a fresh local database, an optional demo patient and doctor-approved sample consultation can be seeded by setting:

```dotenv
AIERA_SEED_DEMO_PATIENT=1
AIERA_DEMO_PATIENT_NAME=Arshath
AIERA_DEMO_CALLER_NUMBER=+91 90000 00011
```

The seed runs only when the database has no patients. The caller number above is a fictitious demo value; replace it with another safe test number if needed.

### Frontend

In a second terminal from the repository root:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173). The development frontend uses `http://127.0.0.1:8017` for the API by default. To point it elsewhere, set `VITE_API_URL` to the backend origin (without `/api`) in `frontend/.env.local`.

### Voice model files

Whisper downloads its `base.en` model on first use. Kokoro requires `kokoro-v1.0.onnx` and `voices-v1.0.bin` in `backend/`, or in the directory configured by `AIERA_MODEL_DIR`. The app can start without the voice models, but speech features will not be available until the models are installed.

## Environment variables

Copy `backend/.env.example` to `backend/.env`. Use placeholders in shared configuration and never commit real credentials.

| Variable | Purpose |
| --- | --- |
| `AIERA_SECRET` | Signs session tokens; set a long, unique random value outside local development |
| `DATABASE_URL` | Local SQLite by default, or a PostgreSQL connection URL |
| `DATABASE_POSTGRES_URL` / `DATABASE_POSTGRES_PRISMA_URL` | Optional hosted PostgreSQL URLs; preferred over `DATABASE_URL` when present |
| `GROQ_API_KEY_1` … `GROQ_API_KEY_22` | Optional Groq API keys; one key is sufficient for hosted LLM responses |
| `GROQ_MODEL` | Optional model override; defaults to `openai/gpt-oss-120b` |
| `VITE_API_URL` | Frontend API origin override; defaults to the local backend during Vite development |
| `AIERA_SEED_DEMO_PATIENT` | Set to `1` to seed a demo patient/approved consultation in an empty database |
| `AIERA_DEMO_PATIENT_NAME` | Optional name used by the demo seed |
| `AIERA_DEMO_CALLER_NUMBER` | Optional fictitious registered caller number for local demos |

The backend runs with a built-in grounded-response fallback when no Groq key is configured; full model-generated responses require a key.

## Repository layout

```text
backend/
  main.py                 FastAPI endpoints, voice pipeline, and orchestration
  patient_voice_graph.py  LangGraph intent, grounding, and safety flow
  safety_rules.py         Deterministic urgency detection
  medical_knowledge.py    NIH MedlinePlus / FDA DailyMed retrieval
  callback_service.py     Callback state, wording, and severity handling
  test_*.py               Backend regression and workflow tests
frontend/
  src/                    Patient and doctor portals, voice playback, and tests
docs/
  DEMO_SCRIPT.md          Example consultation and patient dialogue
  TECHNICAL_NOTES.md      Implementation details
```
