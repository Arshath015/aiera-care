# AIERA Care

AIERA Care is a local, end-to-end prototype for a hospital-connected, voice-first outpatient support platform. It includes a React operations dashboard and a FastAPI multi-agent backend with SQLite persistence.

## Implemented

- Role-gated login for doctor, nurse and administrator demo accounts
- Dashboard metrics from persisted records
- Patient search and patient detail profiles
- AI-assisted OP consultation drafts with mandatory doctor review and approval
- Linked consultations, source-attributed medical records and prescriptions
- Conversation history and detail timelines
- Contextual patient history within the OP consultation workflow
- Escalation ticket workflow with assignment, status and response updates
- Doctor-approved follow-up management
- Agent execution history
- Administrator audit log
- Simulated voice session with patient verification, local speech recognition/text-to-speech, agent handoffs and persisted conversation/ticket records
- Push-to-talk patient call: the patient holds the **Spacebar** (or taps the microphone on a phone), speaks, releases to send, and the recorded turn is transcribed locally by Whisper (`base.en` by default; set `AIERA_WHISPER_MODEL=small.en` for higher accuracy on a machine with free RAM), answered from the patient's records and spoken by Kokoro. The microphone is only open while recording. Open `/patient?debug=1` to expose a debug hook that submits a pre-recorded audio file as a turn.
- Emergency symptom guidance and medication/dosage escalation behavior

## Architecture

- `frontend/`: React, TypeScript, Vite and Lucide
- `backend/main.py`: FastAPI application, SQLAlchemy models, demo staff accounts, patient registration and orchestrated voice workflow
- `backend/aiera.db`: Local SQLite database
- SQLAlchemy is used with a PostgreSQL-compatible model shape; set `DATABASE_URL` to a shared PostgreSQL URL when deployed processes/projects need shared state

This prototype uses user-entered hospital data and simulated voice-call workflows. It is not a real telephony or clinical system.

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

The backend loads `backend/.env` on startup. Copy `backend/.env.example` to that private filename and populate only newly issued Groq credentials as consecutively numbered `GROQ_API_KEY_1`, `GROQ_API_KEY_2`, and so on. The provider discovers all numbered keys; there is no fixed upper limit. Do not paste credentials into chat or commit `.env` files. Restart the backend after changes.

The default chat model is `openai/gpt-oss-120b`; it uses low reasoning effort with JSON mode for consultation extraction. `GROQ_MODEL` is always tried first, followed by the comma-separated `GROQ_FALLBACK_MODELS` list. When that setting is absent, the provider uses `llama-3.3-70b-versatile`, `openai/gpt-oss-120b`, `qwen/qwen3-32b`, and `llama-3.1-8b-instant`, with duplicates removed. Authorization and organization failures quarantine only the corresponding numbered key slot for 24 hours. Key-name quarantine and rate-limit cooldown state is stored in additive tables in `DATABASE_URL`. SQLAlchemy creates missing tables automatically on the first Groq completion request (`metadata.create_all` with its existence check); no manual SQL migration is required. To share state across live projects, configure them to use the same `DATABASE_URL`. Cached state is used during temporary database outages after a successful load, and the provider fails closed if it cannot load state on first use. Rate-limit cooldowns use the response reset headers when available. Rejection logs include status, model, and the configured key environment-variable name only; provider error bodies, request contents, and credentials are not logged. An optional non-secret `GROQ_ORG_BUCKET_<number>` value groups cooldowns for keys sharing an organization. `/api/voice/provider` reports provider availability without revealing secrets. Without configured keys, the voice demo still responds from authorized records using a local deterministic fallback.

When Groq is enabled, patient voice requests send the utterance, bounded recent conversation history, approved record excerpts, and trusted-reference excerpts to the model; patient identifiers are not included. Use only synthetic demo data unless your organization has approved the required privacy, consent, and vendor arrangements. Emergency triage and clinical-escalation rules run locally before any model call.

## Patient call demo

1. Open `/patient`; this portal contains only the patient call experience.
2. Register a patient in the hospital portal's Patients section using the hospital-assigned Patient ID and OP ID. No patient or clinical mock records are preloaded.
3. Enter the Patient ID using the call keypad and consent to microphone access. Patient details are shown only after verification.
4. In the patient's OP Consultations tab, start a consultation, enter or dictate clinician notes, review the structured extraction, then approve it. Approved consultations populate linked medical records and prescriptions. During the call, speak naturally; browser speech recognition submits complete utterances automatically. English is enabled for this demo.
5. The LangGraph workflow retrieves only the verified patient's approved records and uses a LangChain structured tool for cached MedlinePlus and DailyMed lookups. Patient-specific questions that remain uncertain are offered to the doctor; a ticket is created only after a clear spoken yes. No or unclear responses do not create tickets.
6. Open `/hospital` and sign in to review the same conversation, agent activity and ticket. New open escalations are reflected by the hospital notification badge. Open an escalation's chat to review the call context and reply; the reply is saved to that shared conversation and presented to the patient on their next verified call.

Doctors and administrators can register patients, start consultation drafts, review AI-extracted facts, and approve or reject each section. Drafts are private to the creating doctor until approved; approval creates the consultation and linked clinical records in one transaction. New patient records start without visits, prescriptions, or other clinical history. Existing approved records can be edited by authorized doctors. Changes persist in SQLite and are recorded in the audit log. Patient detail and conversation pages include a visible back link. Escalation chats open the patient's records in a side panel, so the conversation stays available.

## Editing and archiving records

Authorized doctors and administrators can edit patient demographics, approved consultations, linked medical records and prescriptions, follow-up instructions, ticket details, and care-team chat replies from their respective views. New medical records and prescriptions are added through a reviewed OP consultation to preserve clinical provenance. Patient-authored messages and AI phone transcripts remain immutable; staff can add a separate response or review note.

Archiving hides a record from normal patient profiles, patient-facing retrieval and operational queues without permanently deleting it. Use **Show archived** in the relevant directory or patient profile to restore archived entries. Archiving a patient, consultation or communication thread also archives its linked data; restoring the parent restores items archived in the same operation.

The **Delete** action beside Archive moves a record to recoverable Trash; it does not permanently erase data. Doctors and administrators can review and restore entries from **/hospital/trash**. Moving a patient, consultation, or communication thread to Trash also moves its linked data; restoring the parent restores related entries from that same action while preserving any earlier archive state. Patient-authored messages and AI transcripts cannot be trashed individually, but are included when their complete patient or conversation is moved to Trash. Archive, Trash, and restore actions are audit-logged and restricted to doctors and administrators.

## Local natural voice model

The patient call and OP consultation dictation use local **faster-whisper `small.en`** for English speech-to-text, alongside **Kokoro-82M ONNX** for text-to-speech. Consultation audio is transcribed only after the MediaRecorder has stopped and finalized its file; the backend validates and normalizes it to mono 16 kHz PCM WAV with PyAV before transcription. Low-confidence words are flagged for doctor review, and the transcript remains editable before processing. Audio stays local and no voice API key is required.

Backend model files:

- `backend/kokoro-v1.0.onnx`
- `backend/voices-v1.0.bin`
- Whisper is downloaded into the faster-whisper cache when first used.

The Kokoro model files are intentionally excluded from Git. Download them from the [Kokoro ONNX model releases](https://github.com/thewh1teagle/kokoro-onnx/releases) and install the Python packages with `pip install -r backend/requirements.txt`.

Patient calls are created only after the ID-and-name check. Name matching uses the browser's English speech transcript (with a typed fallback) and is not production-grade identity or voice-biometric verification. Patient tokens are scoped to that patient; staff APIs reject patient tokens. The patient portal cannot open hospital routes or retrieve another patient's records.

## Environment variables

- `DATABASE_URL`: SQLAlchemy database URL; defaults to `sqlite:///./aiera.db`
- `AIERA_SECRET`: JWT signing secret; change before deployment
- `GROQ_API_KEY_<number>`: optional Groq API keys, dynamically discovered and read from `backend/.env`
- `GROQ_MODEL`: optional Groq chat model override
- `GROQ_FALLBACK_MODELS`: optional comma-separated ordered model fallback list (the primary model remains first)
- `GROQ_ORG_BUCKET_<number>`: optional non-secret organization grouping for shared rate-limit cooldowns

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

AI extraction only structures facts documented in doctor-authored notes; it does not invent diagnoses, recommend medication, or independently create prescriptions. Clinical data becomes verified only after doctor approval. The patient assistant retrieves only approved records for the verified patient and escalates medication changes or uncertain requests. Emergency guidance is returned immediately before or alongside ticket creation.

## Registered-number call verification (demo)

Every patient call first checks the caller's phone number, before any Patient ID is asked for.

- The browser cannot know a real caller ID, so the call screen simulates one. Pick it under "Calling from (demo caller ID)" or open `/patient?caller=<number>`.
- Three numbers are configured in `backend/caller_numbers.py`: one registered (`+91 90000 00011`, the contact number of mock patient 1001, written to that patient's `phone` field at startup) and two unregistered dummies (`+91 90000 00012`, `+91 90000 00013`). Edit that file to change them or the patient they belong to. No SMS is sent.
- Unregistered number: the agent says "Sorry, we couldn't find this phone number in our hospital records. Please contact the hospital or visit the hospital to register or update your mobile number." and the call ends. No Patient ID is asked for or looked up, so nothing about any patient is revealed.
- Registered number: the normal Patient ID step follows. The ID must belong to that number's owner; any other ID fails exactly like an unknown ID. Three wrong IDs end the call and lock the number for 10 minutes.
- Call activity is logged (Settings audit log, and the call's Agent activity) with numbers masked to their last four digits and no patient details.
- Set `AIERA_REQUIRE_REGISTERED_CALLER=false` only for tests; the check is on by default.

## Doctor callback workflow (simulated)

When a doctor saves a response on a phone escalation, the system automatically places a **simulated** callback to the patient's registered mobile. There is no real telephony: the Doctor Console and the **Patient Callback Console** (`/patient-callback`, a fourth portal, kept open in a separate tab) share backend state, and the console polls it, so its simulated phone rings within a couple of seconds.

1. The doctor saves a response -> one callback is created (`Pending`) for the patient's registered number. Saving or editing again while it is active only refreshes the text to be read; it never starts another call. A later edit offers a manual **Retry callback** instead (max 3 attempts per response, 15 s cooldown).
2. The console rings (`Ringing`) with the patient's name and "Aiera Care" as the caller. Accept / Decline; an unanswered call becomes `No Answer` after 30 s.
3. On accept (`Accepted`) the agent greets the patient by first name and asks for the Patient ID. Nothing from the response is available before the ID matches that patient (3 attempts, then the call ends as `Failed`). The ID can be typed or entered on the keypad.
4. After the ID matches, the agent only says the doctor has reviewed the earlier concern and asks whether the patient wants to hear the response. After a yes it reads the doctor's saved note (a note over 260 characters is shortened only if every number is preserved; the full text always appears on screen) and asks "Do you have any other questions?". The patient continues with the normal push-to-talk conversation, which uses the same agent workflow and still knows what was asked on the original call. A question that needs a doctor creates a new escalation linked to the original ticket.
5. The ticket records the callback status, verification result, delivery, acknowledgement, and the call transcript (`Completed` / `Failed` / `Declined`). A phone query is marked `Resolved` once the patient has received the response.

### Unanswered calls: one automatic retry, then a simulated SMS option

- If the **first** call is not answered (it rings for 30 s), the system schedules exactly **one** automatic retry 30 minutes later (status `Scheduled`). Declined calls are not retried automatically.
- The Patient Callback Console shows "Retry scheduled" with a live countdown; the Doctor Console shows the same countdown, the attempt history and an optional **Call now** button that starts the same scheduled job early (it never creates a second one).
- A background job checks for due retries every 5 seconds (and every console poll does too), so the retry fires even with no screen open. A unique database index on `retry_of` guarantees one retry per first call, even under concurrent requests.
- If the retry is also unanswered the callback becomes **Not Answered**, no further calls are made, and the doctor sees the SMS follow-up panel with the status `SMS notification pending`. Pressing "Send SMS follow-up (demo)" records `SMS not sent — demo only`. **No SMS is ever sent and no call is placed;** the preview text contains no medical details.
- The ticket and call history keep both attempts with their due/ring/end times and the final status.
- Set `AIERA_CALLBACK_RETRY_MINUTES` (for example `0.5`) to shorten the 30-minute delay for demos and tests.

Use `/patient-callback?number=<number>` to choose which registered demo number the simulated phone carries.

## How the agent understands a conversation

- The whole call is one chat stream (patient right, agent left). The Spacebar is ignored while typing in a field, repeat events are ignored, and the microphone is closed when the key is released, the window loses focus, or the call ends.
- Each question is classified with the conversation in view: a "when will I hear back from the doctor?" question is only treated as a reply-time question when a request was actually sent; with no pending request the agent asks a short clarifying question instead of guessing. A follow-up visit, a pending request and a prescription are never answered with one another. Keyword rules handle clear cases; when they cannot place a question, a language model reads it with the recent conversation and may only choose an intent or ask one short question (`AIERA_LLM_INTENT=off` disables this).
- "What medicine did the doctor prescribe?" is answered directly from the structured prescription (name, dosage, frequency, duration, instructions); any missing field is named, nothing is invented. The agent never gives a time for a doctor's reply, because none is recorded.
- A doctor callback continues the original call's context (earlier questions and the escalation).

## Severity-aware callbacks and voice

- Every callback has a severity (`routine`, `medium`, `high`, `critical`): the ticket priority, raised when the doctor's own words say so ("come immediately", "go to the emergency"). It never goes below the ticket priority.
- Routine and medium: a calm, varied greeting, Patient ID, then a short "the doctor has reviewed your concern, would you like to hear it?" before the note is read. The note is rewritten into proper spoken sentences and the closing line varies.
- High and critical: a serious greeting, and straight after the Patient ID the doctor's advice is delivered with no permission question and no pleasantries. The wording is generated from the actual note; it is used only if it keeps every number and warning and adds no content that is not in the note, otherwise the doctor's exact words are read with a serious opener. The exact note is always shown on screen and kept on the ticket.
- Voice: Kokoro has no emotion control, so urgency is delivered through pace (`style: "urgent"` is slower and more deliberate; calm is the normal pace). The spoken text always equals the displayed text.
- Small talk, acknowledgements, ticket confirmations and closing lines vary by turn. A patient who says they did not understand, or repeats a question, gets the same facts in different, simpler words (or a shorter status), not the same sentence again.
- The specialist agents each log what they contributed: Safety and Triage (red-flag symptoms), Doctor Coordination (tickets, callbacks), Follow-up Agent (follow-up and visit guidance), Medical Record Retrieval.
