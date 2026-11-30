# Aiera Care

![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![Status](https://img.shields.io/badge/Status-Hackathon%20Prototype-red)
[![Docker smoke test](https://github.com/Arshath015/aiera-care/actions/workflows/docker.yml/badge.svg)](https://github.com/Arshath015/aiera-care/actions/workflows/docker.yml)

## Run It (start here)

**You need:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (running, with about 4 GB of memory), Git, Chrome or Edge, a microphone, and internet for the first build. No API key is needed.

### Step 1: start the app

```bash
git clone https://github.com/Arshath015/aiera-care.git
cd aiera-care
docker compose up --build
```

The first build takes 5 to 15 minutes. It is ready when the log shows `Local voice models are ready`. Keep this terminal open.

### Step 2: open the app

Type **http://localhost:3000** in the browser. The terminal does not print this link.

### Step 3: sign in as the doctor

Open the Hospital portal. Username `doctor`, password `demo`.

### Step 4: create the demo patient

The app starts with no patients. Go to **Patients**, click **Add patient**, enter these mock details exactly, then click **Register patient**.

| Field | Value |
| --- | --- |
| Patient ID | `1001` |
| OP ID | `281120261001` |
| Full name | `Arun Kumar` |
| Contact number | `+91 90000 00011` |

Other fields can stay as they are. The call screen can only verify the patient with this Patient ID and number.

### Step 5: add a consultation

Open the patient, click **New consultation**, dictate with **Dictate notes** (or type the notes), click **Structure notes**, review, then approve it. Sample wording is in [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

### Step 6: call as the patient

Open **Call AIERA**, keep **Registered mobile (demo)** selected, press **Call**, and give Patient ID `1001`. Hold the **Spacebar** to speak and release it to send. Allow the microphone when asked.

### Step 7: callback

Keep **Patient Callback Console** (http://localhost:3000/patient-callback) open in a second tab. Ask the agent something that needs the doctor and agree to send it. Reply to the ticket under **Escalations** as the doctor, then answer the ringing call.

### Stop

Press `Ctrl+C` in the terminal, or run `docker compose down`. Your data is kept. `docker compose down -v` also erases it.

<details>
<summary>Troubleshooting</summary>

| Problem | Fix |
| --- | --- |
| Port 3000 is already in use | Stop the other program, or change `"3000:3000"` to `"3001:3000"` in `docker-compose.yml` and open http://localhost:3001 |
| Page loads but says it cannot reach the backend | The API is still starting. Wait about 30 seconds and refresh, or run `docker compose logs backend` |
| No voice, and the log says `Voice models are not available ... Required inputs (['tokens']) are missing` | Fixed in the current version. Run `git pull`, then `docker compose up --build` |
| Voice says the model is not installed | The model download failed during the build (no internet). Rebuild with internet: `docker compose build --no-cache backend` |
| Container is killed or restarts | Give Docker more memory (Docker Desktop, Settings, Resources, 4 GB or more) |
| Start again from an empty database | `docker compose down -v` then `docker compose up --build` |

</details>

**Optional AI key:** copy `.env.example` to `.env`, set `GROQ_API_KEY_1`, and start again for full language-model replies.

## Overview

Aiera Care is a voice-first outpatient assistant for hospitals. Patients call and talk to an AI agent that answers from their own approved medical record, and anything that needs a doctor becomes a prioritised escalation ticket. When the doctor replies, the system calls the patient back automatically, verifies who they are, and delivers the doctor's advice in plain spoken language.

The agent never invents medical information. It speaks only from the patient's record and the doctor's approved notes, tells the patient when something is not in the record, and offers to ask the care team. Urgent situations are handled differently from routine ones: a high-priority doctor message is delivered immediately after identity verification, in a firmer voice, with no small talk.

The callback is **simulated** (a second browser tab acts as the patient's phone). No real phone call or SMS is ever placed.

## Screenshots

| Portal selection | Urgent doctor callback |
| --- | --- |
| [![Portal selection](docs/screenshots/01-portal-selection.jpg)](docs/screenshots/01-portal-selection.jpg) | [![Urgent callback conversation](docs/screenshots/02-urgent-callback-conversation.jpg)](docs/screenshots/02-urgent-callback-conversation.jpg) |

| Phone escalations (bulk select, archive, delete) | Incoming callback on the patient's phone |
| --- | --- |
| [![Phone escalations](docs/screenshots/03-phone-escalations.jpg)](docs/screenshots/03-phone-escalations.jpg) | [![Incoming callback](docs/screenshots/04-callback-incoming.jpg)](docs/screenshots/04-callback-incoming.jpg) |

### Doctor's view of the callback

[![Doctor callback panel](docs/screenshots/05-doctor-callback-panel.jpg)](docs/screenshots/05-doctor-callback-panel.jpg)

## Tech Stack

| Component | Technology |
| --- | --- |
| Frontend | React 19, TypeScript, Vite, React Router |
| Backend | FastAPI, SQLAlchemy, Pydantic |
| Database | SQLite |
| Agent orchestration | LangGraph (intent, records, safety, answer) |
| Speech to text | faster-whisper (`base.en`), runs locally |
| Text to speech | Kokoro 82M (ONNX), runs locally |
| Language model (optional) | Groq (`openai/gpt-oss-120b`) |
| Medical references | MedlinePlus and DailyMed, cached |
| Auth | Signed JWT tokens, scoped per role |
| Packaging | Docker Compose, nginx |

## Features

### Voice call with caller verification
The patient calls from a registered number, confirms a Patient ID, and then talks naturally. Push-to-talk (hold Space) keeps the microphone closed while the agent speaks.

### Record-grounded answers
Questions are answered from the patient's approved consultation, prescriptions and follow-ups. Missing fields are named ("no dosage recorded"), and an unanswerable question is never guessed.

### Safety-aware agent team
A Patient Support, Medical Record Retrieval, Safety and Triage, Doctor Coordination and Follow-up flow works through one controlled graph. New symptoms such as bleeding are raised as high priority and the patient is told to see the doctor.

### Conversation state
The agent remembers the pending doctor request, the open ticket and what it already asked. "Yes, please send, and how long will it take?" confirms the ticket and answers the question in the same turn, and nothing is asked twice.

### Doctor console
Patients and records, OP consultation dictation with AI extraction and approval, phone escalations with inline status, call transcripts, bulk select, archive and delete, and an agent activity log.

### Automatic doctor-to-patient callback
Saving a reply rings the patient's simulated phone. The agent verifies the Patient ID first, then reads the doctor's note in plain spoken wording. Routine replies ask permission first. High-priority and critical replies are delivered immediately and in a firmer voice.

### Missed calls
An unanswered call is retried once after 30 minutes. A second miss marks it **Not Answered** and shows a demo-only SMS follow-up. Nothing is sent.

## System Architecture

```
Patient voice (hold Space)            Doctor reply (typed)
        |                                      |
        v                                      v
 React web app  ----- /api ----->  FastAPI backend
        |                              |
 faster-whisper (STT)          LangGraph agent graph
 Kokoro (TTS)                   |-- intent + conversation state
                                |-- patient record retrieval
                                |-- safety and triage
                                '-- answer (Groq, optional)
                                       |
                                       v
                                SQLite: patients, consultations,
                                tickets, callbacks, call history
                                       |
                                       v
                       Callback scheduler  ->  Patient Callback Console
```

## Project Structure

```
aiera-care/
├── docker-compose.yml          one-command start (port 3000)
├── .env.example                optional settings, placeholders only
├── .github/workflows/          Docker smoke test run on every push
├── backend/
│   ├── main.py                 API, data models, voice endpoints
│   ├── patient_voice_graph.py  intent, safety and answer graph
│   ├── callback_service.py     callback severity, wording and checks
│   ├── caller_numbers.py       demo caller-number configuration
│   ├── medical_knowledge.py    MedlinePlus / DailyMed lookup
│   ├── groq_provider.py        optional language-model client
│   ├── Dockerfile
│   └── test_*.py               backend tests
├── frontend/
│   ├── src/                    portals, doctor console, voice logic
│   ├── nginx.conf              serves the app, proxies /api
│   └── Dockerfile
└── docs/
    ├── DEMO_SCRIPT.md          what to say in the demo
    ├── TECHNICAL_NOTES.md      detailed behaviour notes
    └── FUTURE_IMPLEMENTATION.md
```

## Local Development

Requires Python 3.12+ and Node 22+.

```bash
# Backend
cd backend
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8017

# Frontend (new terminal)
cd frontend
npm install
npm run dev                     # http://127.0.0.1:4173
```

For local voice, download `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [kokoro-onnx releases](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) into `backend/`. The Whisper model downloads itself on first use. Without them the app still starts and the voice features say the model is missing.

### What runs without keys

| Feature | Without an AI key | With `GROQ_API_KEY_1` |
| --- | --- | --- |
| Whole app starts and shows its main screen | Yes | Yes |
| Doctor console, tickets, callbacks, retries | Yes | Yes |
| Voice in and out (local Whisper and Kokoro) | Yes | Yes |
| Agent answers | Built-in, record-grounded answers | Full language-model answers and wording |
| Health check | `GET /api/health` says "AI key not set" | Reports the key as configured |

## Environment Variables

All optional. See [.env.example](.env.example).

```bash
AIERA_SECRET=replace-with-a-long-random-secret
GROQ_MODEL=openai/gpt-oss-120b
GROQ_API_KEY_1=
```

Other settings: `DATABASE_URL`, `AIERA_WHISPER_MODEL`, `AIERA_ESCALATION_RESPONSE_TIME` (a sentence the agent may quote about reply times), `AIERA_CALLBACK_RETRY_MINUTES`, `AIERA_CORS_ORIGINS`.

## Tests

```bash
cd backend && python -m unittest test_patient_workflow test_voice_conversation test_medical_knowledge test_groq_provider test_ticket_responses test_caller_verification test_callbacks
cd frontend && npm test && npm run build
```

## Limitations

- Telephony is simulated. No real call or SMS is placed.
- Real-time interruption of the agent while it speaks is deferred (see [docs/FUTURE_IMPLEMENTATION.md](docs/FUTURE_IMPLEMENTATION.md)).
- The local voice has no emotion control; urgency is shown through pace and wording.
- This is a prototype with demo data and a demo login, not a clinical product.

## Author

Arshath, [github.com/Arshath015](https://github.com/Arshath015)
