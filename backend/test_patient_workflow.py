import io
import json
import os
import re
import tempfile
import unittest
import uuid
import wave
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

_test_database = tempfile.TemporaryDirectory()
# These suites exercise the post-verification flow; the registered-number check has its own tests.
os.environ["AIERA_REQUIRE_REGISTERED_CALLER"] = "false"
os.environ["AIERA_LLM_INTENT"] = "off"  # tests never call a live language model
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(_test_database.name, "workflow.db").replace("\\", "/")

from main import (  # noqa: E402
    AuditLog,
    Conversation,
    ConsultationExtraction,
    ConsultationDraft,
    ExtractedPrescription,
    FollowUp,
    MedicalRecord,
    Message,
    Patient,
    Prescription,
    SessionLocal,
    staff_id_for_user,
    Ticket,
    User,
    Visit,
    GroqUnavailable,
    app,
    classify_patient_escalation_confirmation,
    correct_contextual_medical_transcription,
    engine,
    is_valid_patient_voice_utterance,
    retrieve_patient_voice_records,
    resolve_database_url,
)
from patient_voice_graph import classify_intent  # noqa: E402
from jose import jwt  # noqa: E402


def silent_wav(sample_rate=8000, duration_ms=100):
    sample_count = sample_rate * duration_ms // 1000
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(b"\x00\x00" * sample_count)
    return output.getvalue()


def fake_voice_completion(messages, **_kwargs):
    request = json.loads(messages[-1]["content"])
    question = str(request.get("question", "")).casefold()
    patient_name = request.get("authenticated_patient_name", "the patient")
    session_context = request.get("SESSION_CONTEXT", {})
    guidance = session_context.get("safety_guidance", {})
    records = request.get("APPROVED_PATIENT_RECORDS", [])

    if session_context.get("verification_status") == "pending_verification":
        answer = f"Yes, I can hear you clearly. Before discussing records, are you {patient_name}?"
    elif re.search(r"\b(?:audible|inaudible|hear me|can you hear|are you there|mic working)\b", question):
        answer = f"Yes, I can hear you clearly, {patient_name}. How can I help you today?"
    elif guidance.get("kind") == "new_or_worsening_symptom":
        summary = guidance.get("previous_visit_summary")
        comparison = f" Since your last visit for {summary}," if summary else ""
        answer = f"I'm sorry you're dealing with that.{comparison} your doctor should review it soon. Shall I flag this for your care team?"
    elif guidance.get("kind") == "followup_timing":
        details = guidance.get("approved_record", {}).get("details", "")
        match = re.search(r"\b(after|in|within)\s+(\d+\s+(?:days?|weeks?|months?))", details, re.IGNORECASE)
        answer = f"Your doctor advised you to follow up {match.group(1)} {match.group(2)}." if match else "Your doctor advised a follow-up."
    elif guidance.get("kind") == "scheduled_followup":
        answer = f"Your follow-up is scheduled for {guidance.get('approved_record', {}).get('date')}."
    elif guidance.get("kind") == "prescription_list" and records:
        prescription = records[0]
        answer = f"Your doctor prescribed {prescription.get('medication')}. The record says {prescription.get('instructions')}."
    elif guidance.get("kind") == "clinical_review_offer":
        answer = "Your record does not cover that. Would you like me to ask your care team? [[ASK_CARE_TEAM]]"
    elif guidance.get("kind") == "care_team_request_status":
        answer = "Your request is with your care team. I don't have an exact response time."
    elif "what is eczema" in question:
        answer = "Eczema is a skin condition."
    elif records and records[0].get("type") == "Prescription":
        prescription = records[0]
        answer = f"Your prescription says to apply {prescription.get('medication')} {prescription.get('instructions')}."
    else:
        answer = f"Hello, {patient_name}, how can I help you today?" if question.strip() in {"hello", "hi", "hey"} else "I can help with that. What would you like to know?"

    return answer, 1


class DatabaseUrlResolutionTests(unittest.TestCase):
    def test_prefers_postgres_integration_url_and_removes_prisma_only_params(self):
        resolved = resolve_database_url({
            "DATABASE_POSTGRES_URL": (
                "postgres://db-user:example@db.example.test/aiera"
                "?pgbouncer=true&connection_limit=1&schema=public&sslmode=require&connect_timeout=10"
            ),
            "DATABASE_URL": "sqlite:///tmp/stale.db",
        })

        self.assertEqual(
            resolved,
            "postgresql+psycopg://db-user:example@db.example.test/aiera"
            "?sslmode=require&connect_timeout=10",
        )

    def test_uses_prisma_url_when_primary_postgres_url_is_invalid(self):
        resolved = resolve_database_url({
            "DATABASE_POSTGRES_URL": "not-a-postgres-url",
            "DATABASE_POSTGRES_PRISMA_URL": "postgres://db-user:example@db.example.test/aiera?pgbouncer=true",
            "DATABASE_URL": "sqlite:///tmp/stale.db",
        })

        self.assertEqual(
            resolved,
            "postgresql+psycopg://db-user:example@db.example.test/aiera",
        )

    def test_vercel_fails_closed_without_a_valid_postgres_url(self):
        with self.assertRaisesRegex(RuntimeError, "DATABASE_POSTGRES_URL"):
            resolve_database_url({"VERCEL": "1", "DATABASE_URL": "sqlite:///tmp/stale.db"})


class PatientWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        engine.dispose()
        _test_database.cleanup()

    def setUp(self):
        self.patient_id = f"TEST-{uuid.uuid4().hex[:8].upper()}"
        self.op_id = f"OP-{uuid.uuid4().hex[:8].upper()}"
        with SessionLocal() as session:
            session.add(Patient(
                id=self.patient_id,
                op_id=self.op_id,
                name="Workflow Test Patient",
                age=35,
                date_of_birth="1991-01-01",
                address="",
                gender="Not specified",
                phone="",
                language="English",
                registered="2026-01-01",
                status="Active",
                allergies="",
                latest_visit="Not recorded",
            ))
            session.commit()
        self.voice_llm = patch("main.groq_keys.complete", side_effect=fake_voice_completion)
        self.voice_llm_mock = self.voice_llm.start()
        self.addCleanup(self.voice_llm.stop)

    def headers(self, role="doctor"):
        token = jwt.encode(
            {"sub": "doctor", "name": "Arshath", "role": role},
            os.getenv("AIERA_SECRET", "local-development-secret"),
            algorithm="HS256",
        )
        return {"Authorization": f"Bearer {token}"}

    def patient_headers(self):
        token = jwt.encode(
            {"sub": "patient", "name": "Workflow Test Patient", "role": "patient", "patient_id": self.patient_id},
            os.getenv("AIERA_SECRET", "local-development-secret"),
            algorithm="HS256",
        )
        return {"Authorization": f"Bearer {token}"}

    def test_numeric_phone_keypad_id_verifies_against_existing_patient(self):
        with SessionLocal() as session:
            session.add(Patient(
                id="1001",
                op_id="OP-NUMERIC-1001",
                name="Numeric Test Patient",
                age=30,
                date_of_birth="1996-01-01",
                address="",
                gender="Not specified",
                phone="",
                language="English",
                registered="2026-01-01",
                status="Active",
                allergies="",
                latest_visit="Not recorded",
            ))
            session.commit()

        response = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": "1001", "consent": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["patient"]["id"], "1001")
        self.assertEqual(
            response.json()["greeting"],
            "Welcome, Numeric Test Patient. How can I help?",
        )

    def test_phone_call_verification_and_confirmed_escalation_link_to_consultation(self):
        with SessionLocal() as session:
            consultation = Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-11-28",
                department="General Medicine",
                doctor="Dr Test",
                diagnosis="Review requested",
                summary="Doctor reviewed the patient's concern.",
            )
            session.add(consultation)
            session.commit()
            consultation_id = consultation.id

        rejected = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": "UNKNOWN-999", "consent": True},
        )
        self.assertEqual(rejected.status_code, 403)
        self.assertNotIn("Workflow Test Patient", rejected.text)

        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        self.assertEqual(verified.status_code, 200, verified.text)
        self.assertEqual(
            verified.json()["greeting"],
            "Welcome, Workflow Test Patient. How can I help?",
        )
        patient_headers = {"Authorization": f"Bearer {verified.json()['token']}"}

        response = self.client.post(
            "/api/patient/voice/session",
            headers=patient_headers,
            json={
                "text": "Should I change my medication?",
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["ticket"])
        self.assertEqual(response.json()["escalation_offer"]["priority"], "High")
        self.assertEqual(response.json()["escalation_offer"]["consultation_id"], consultation_id)

        escalation_body = {
            "conversation_id": verified.json()["conversation_id"],
            "question": "Should I change my medication?",
            "confirmation_text": "Yes, please send my question to the doctor.",
            **response.json()["escalation_offer"],
        }
        created = self.client.post(
            "/api/patient/voice/escalations",
            headers=patient_headers,
            json=escalation_body,
        )
        self.assertEqual(created.status_code, 200, created.text)
        ticket = created.json()["ticket"]
        self.assertEqual(ticket["patient_id"], self.patient_id)
        self.assertEqual(ticket["op_id"], self.op_id)
        self.assertEqual(ticket["consultation_id"], consultation_id)
        self.assertEqual(ticket["source"], "PHONE CALL")
        self.assertTrue(created.json()["created"])

        repeated = self.client.post(
            "/api/patient/voice/escalations",
            headers=patient_headers,
            json=escalation_body,
        )
        self.assertEqual(repeated.status_code, 200, repeated.text)
        self.assertFalse(repeated.json()["created"])
        self.assertEqual(repeated.json()["ticket"]["id"], ticket["id"])
        with SessionLocal() as session:
            self.assertEqual(
                session.query(Ticket).filter(Ticket.conversation_id == verified.json()["conversation_id"]).count(),
                1,
            )
            created_ticket = session.get(Ticket, ticket["id"])
            self.assertIn("Should I change my medication?", created_ticket.question)
            self.assertIn("Doctor reviewed the patient's concern.", created_ticket.ai_summary)

        unconfirmed = self.client.post(
            "/api/patient/voice/escalations",
            headers=patient_headers,
            json={
                "conversation_id": verified.json()["conversation_id"],
                "question": "A different concern",
                "reason": "Clinical review",
                "priority": "Medium",
                "department": "OP Clinical Team",
            },
        )
        self.assertEqual(unconfirmed.status_code, 400)

        staff_tickets = self.client.get("/api/tickets", headers=self.headers())
        self.assertEqual(staff_tickets.status_code, 200, staff_tickets.text)
        self.assertIn(ticket["id"], {row["id"] for row in staff_tickets.json()})

    def test_natural_high_priority_confirmation_uses_saved_conversation_offer(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        question = (
            "My leg is bleeding and itching badly, and the swelling has gotten worse over the last few days. "
            "It is also painful to walk, the redness is spreading, and I'm worried because it keeps getting worse "
            "despite resting."
        )
        offer_response = self.client.post(
            "/api/patient/voice/session",
            headers=headers,
            json={
                "text": question,
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(offer_response.status_code, 200, offer_response.text)
        offer = offer_response.json()["escalation_offer"]
        self.assertEqual(offer["priority"], "High")
        self.assertLessEqual(len(offer["reason"]), 200)

        with SessionLocal() as session:
            conversation = session.get(Conversation, verified.json()["conversation_id"])
            state = json.loads(conversation.state_json)
            self.assertEqual(state["pending_action"], "confirm_high_priority_escalation")
            self.assertEqual(state["last_discussed_symptom"], question)
            self.assertEqual(state["verified_patient_name"], "Workflow Test Patient")

        confirmation = self.client.post(
            "/api/patient/voice/escalations",
            headers=headers,
            json={
                "conversation_id": verified.json()["conversation_id"],
                "question": question,
                "confirmation_text": "Yes, please let my doctor know",
                "reason": "stale client reason",
                "priority": "Medium",
                "department": "Stale department",
                "consultation_id": None,
            },
        )
        self.assertEqual(confirmation.status_code, 200, confirmation.text)
        ticket = confirmation.json()["ticket"]
        self.assertTrue(confirmation.json()["created"])
        self.assertEqual(ticket["patient_id"], self.patient_id)
        self.assertEqual(ticket["priority"], "High")
        self.assertEqual(ticket["department"], "OP Clinical Team")
        with SessionLocal() as session:
            saved_ticket = session.get(Ticket, ticket["id"])
            self.assertIn(question, saved_ticket.ai_summary)
            conversation = session.get(Conversation, verified.json()["conversation_id"])
            saved_state = json.loads(conversation.state_json)
            self.assertNotIn("pending_action", saved_state)
            self.assertEqual(saved_state["last_discussed_symptom"], question)
            self.assertEqual(saved_state["verified_patient_name"], "Workflow Test Patient")

    def test_streamed_voice_confirmation_ticket_is_listed_as_a_phone_escalation(self):
        with SessionLocal() as session:
            visit = Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-12-01",
                department="General Medicine",
                doctor="Dr Test",
                diagnosis="Skin irritation",
                summary="Recent leg irritation",
                reason="Leg itching",
            )
            session.add(visit)
            session.commit()
            consultation_id = visit.id

        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        patient_headers = {"Authorization": f"Bearer {verified.json()['token']}"}

        def stream_turn(text):
            response = self.client.post(
                "/api/patient/voice/session/stream",
                headers=patient_headers,
                json={
                    "text": text,
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            events = [
                json.loads(line.removeprefix("data: "))
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            result = next(event["result"] for event in events if event["type"] == "result")
            return result

        offered = stream_turn("My leg is bleeding.")
        self.assertEqual(offered["escalation_offer"]["priority"], "High")
        confirmed = stream_turn("Yes, please let my doctor know")
        ticket = confirmed["ticket"]
        self.assertTrue(ticket["id"].startswith("TKT-"))
        self.assertEqual(ticket["source"], "PHONE CALL")
        self.assertEqual(ticket["channel"], "Patient phone call")
        self.assertEqual(ticket["status"], "Open")
        self.assertEqual(ticket["priority"], "High")
        self.assertEqual(ticket["department"], "OP Clinical Team")
        self.assertEqual(ticket["assignee"], None)
        self.assertEqual(ticket["consultation_id"], consultation_id)

        with SessionLocal() as session:
            session.get(Ticket, ticket["id"]).source = " PHONE CALL "
            session.commit()
        staff_headers = self.headers()
        listed = self.client.get("/api/tickets", headers=staff_headers)
        self.assertEqual(listed.status_code, 200, listed.text)
        listed_ticket = next(row for row in listed.json() if row["id"] == ticket["id"])
        self.assertEqual(listed_ticket["source"], "PHONE CALL")
        dashboard = self.client.get("/api/dashboard", headers=staff_headers)
        self.assertEqual(dashboard.status_code, 200, dashboard.text)
        self.assertIn(ticket["id"], {row["id"] for row in dashboard.json()["phone_escalation_items"]})

    def test_streamed_voice_confirmation_without_consultation_is_still_listed(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        patient_headers = {"Authorization": f"Bearer {verified.json()['token']}"}

        def stream_turn(text):
            response = self.client.post(
                "/api/patient/voice/session/stream",
                headers=patient_headers,
                json={
                    "text": text,
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            events = [
                json.loads(line.removeprefix("data: "))
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            return next(event["result"] for event in events if event["type"] == "result")

        offered = stream_turn("My leg is bleeding.")
        self.assertEqual(offered["escalation_offer"]["priority"], "High")
        confirmed = stream_turn("Oh yes, go ahead")
        ticket = confirmed["ticket"]
        self.assertIsNone(ticket["consultation_id"])
        self.assertEqual(ticket["source"], "PHONE CALL")
        self.assertEqual(ticket["status"], "Open")
        self.assertEqual(ticket["priority"], "High")
        self.assertEqual(ticket["question"], "My leg is bleeding.")

        with SessionLocal() as fresh_session:
            persisted_ticket = fresh_session.get(Ticket, ticket["id"])
            self.assertIsNotNone(persisted_ticket)
            self.assertEqual(persisted_ticket.source, "PHONE CALL")
            self.assertEqual(persisted_ticket.status, "Open")
            self.assertEqual(persisted_ticket.priority, "High")
            self.assertEqual(persisted_ticket.question, "My leg is bleeding.")

        with self.assertLogs("main", level="INFO") as captured_logs:
            listed = self.client.get(
                "/api/tickets",
                params={"status": "", "include_archived": "false"},
                headers=self.headers(),
            )
        self.assertEqual(listed.status_code, 200, listed.text)
        listed_ticket = next((row for row in listed.json() if row["id"] == ticket["id"]), None)
        self.assertIsNotNone(listed_ticket)
        self.assertEqual(listed_ticket["source"], "PHONE CALL")
        self.assertEqual(listed_ticket["status"], "Open")
        log_output = "\n".join(captured_logs.output)
        self.assertIn(ticket["id"], log_output)
        self.assertIn("PHONE CALL", log_output)
        self.assertNotIn(self.patient_id, log_output)
        self.assertNotIn("My leg is bleeding.", log_output)
        diagnostic = next(line for line in captured_logs.output if "hospital_tickets_list" in line)
        self.assertIn(f"returned_count={len(listed.json())}", diagnostic)
        logged_tickets = json.loads(diagnostic.split(" tickets=", 1)[1])
        self.assertEqual(
            logged_tickets,
            [{"id": row["id"], "source": row["source"]} for row in listed.json()],
        )

    def test_new_symptom_reply_summarizes_prior_visit_without_chart_dump(self):
        raw_visit_note = (
            "itching and redness on the right leg for 5 days; mild skin irritation on the right foot and leg"
        )
        with SessionLocal() as session:
            session.add(Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-11-28",
                department="General Medicine",
                doctor="Dr Test",
                reason=raw_visit_note,
                diagnosis="Mild skin irritation",
            ))
            session.commit()

        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        response = self.client.post(
            "/api/patient/voice/session",
            headers={"Authorization": f"Bearer {verified.json()['token']}"},
            json={
                "text": "My leg is bleeding now and the itching is worse.",
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        reply = response.json()["reply"].casefold()
        for term in ("itching", "redness", "leg"):
            self.assertIn(term, reply)
        self.assertNotIn(raw_visit_note.casefold(), reply)
        self.assertNotIn("mild skin irritation", reply)
        self.assertLessEqual(len(reply.split()), 45)

    def test_patient_voice_tts_generates_wav_with_kokoro_sarah_voice(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        self.assertEqual(verified.status_code, 200, verified.text)

        class FakeKokoro:
            def create(self, text, voice, speed, lang):
                import numpy as np
                self.assertion_text = text
                self.assertion_voice = voice
                self.assertion_speed = speed
                self.assertion_lang = lang
                return np.zeros(800, dtype=np.float32), 24000

        engine = FakeKokoro()
        with patch("main.get_kokoro", return_value=engine):
            response = self.client.post(
                "/api/patient/voice/tts",
                headers={
                    "Authorization": f"Bearer {verified.json()['token']}",
                    "Origin": "http://127.0.0.1:4173",
                },
                json={
                    "text": "Can I apply the lotion overnight? [[VOICE_INTERNAL]]",
                    "voice": "af_sarah",
                    "client_turn_id": "test-greeting-trace",
                    "purpose": "greeting",
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(engine.assertion_text, "Can I apply the lotion overnight?")
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertEqual(response.headers["x-voice-trace-id"], "test-greeting-trace")
        self.assertIn("kokoro_create;dur=", response.headers["server-timing"])
        self.assertIn("wav_encode;dur=", response.headers["server-timing"])
        exposed_headers = response.headers["access-control-expose-headers"].lower()
        self.assertIn("server-timing", exposed_headers)
        self.assertIn("x-voice-trace-id", exposed_headers)
        self.assertGreater(len(response.content), 44)
        self.assertEqual(engine.assertion_text, "Can I apply the lotion overnight?")
        self.assertEqual(engine.assertion_voice, "af_sarah")
        self.assertEqual(engine.assertion_speed, 0.95)
        self.assertEqual(engine.assertion_lang, "en-us")

    def test_patient_transcription_passes_context_hotwords_and_adds_confidence_flag(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        captured = {}

        def fake_transcribe(_path, _consultation, _hint_prompt="", hotwords=None):
            captured["hotwords"] = hotwords
            return "Can you hear me?", "en", ["hear"], True

        def copy_audio(source, destination):
            Path(destination).write_bytes(Path(source).read_bytes())

        with patch("main.transcribe_audio_file", side_effect=fake_transcribe), patch(
            "main.normalize_audio_to_wav", side_effect=copy_audio
        ):
            response = self.client.post(
                "/api/patient/voice/transcribe",
                headers=headers,
                files={"audio": ("turn.wav", silent_wav(), "audio/wav")},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            captured["hotwords"],
            "Workflow Test Patient audible hearing me doctor bleeding itching",
        )
        self.assertTrue(response.json()["low_confidence"])
        self.assertEqual(response.json()["uncertain_words"], ["hear"])

    def test_combined_identity_confirmation_and_symptom_reaches_clinical_handler(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        conversation_id = verified.json()["conversation_id"]
        common_body = {"consent": True, "conversation_id": conversation_id}
        with patch("main.run_patient_voice_graph", side_effect=AssertionError("identity checks must run before the graph")) as graph, patch(
            "main.retrieve_patient_voice_records", side_effect=AssertionError("identity checks must precede record retrieval")
        ) as retrieval:
            mismatch = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={**common_body, "text": "I'm Alderman, what medicine did my doctor prescribe?"},
            )
            self.assertEqual(mismatch.status_code, 200, mismatch.text)
            self.assertEqual(mismatch.json()["intent"], "identity_verification")
            self.assertIn("Workflow Test Patient", mismatch.json()["reply"])

            with SessionLocal() as session:
                conversation = session.get(Conversation, conversation_id)
                self.assertTrue(json.loads(conversation.state_json)["pending_verification"])
            graph.assert_not_called()
            retrieval.assert_not_called()

            with SessionLocal() as session:
                conversation = session.get(Conversation, conversation_id)
                conversation.state_json = json.dumps({"identity_verification_pending": True})
                session.commit()

        import main
        combined_text = "Yes, this is Workflow Test Patient, my leg is bleeding"
        with patch("main.run_patient_voice_graph", wraps=main.run_patient_voice_graph) as graph, patch(
            "main.groq_keys.complete",
            return_value=("I'm sorry your leg is bleeding. Your doctor should review it soon. Shall I flag this for your care team?", "test"),
        ):
            confirmed = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={**common_body, "text": combined_text},
            )
            self.assertEqual(confirmed.status_code, 200, confirmed.text)
            self.assertEqual(confirmed.json()["intent"], "new_symptom")
            self.assertEqual(confirmed.json()["escalation_offer"]["priority"], "High")
            self.assertIn("doctor", confirmed.json()["reply"].lower())
            graph.assert_called_once()
            self.assertEqual(graph.call_args.args[0], combined_text)

        with SessionLocal() as session:
            conversation = session.get(Conversation, conversation_id)
            saved_state = json.loads(conversation.state_json)
            self.assertFalse(saved_state["pending_verification"])
            self.assertNotIn("identity_verification_pending", saved_state)

    def test_pending_verification_accepts_name_after_fillers_and_preserves_the_full_question(self):
        import main

        with SessionLocal() as session:
            session.get(Patient, self.patient_id).name = "Arshath"
            session.commit()
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        conversation_id = verified.json()["conversation_id"]
        with SessionLocal() as session:
            conversation = session.get(Conversation, conversation_id)
            conversation.state_json = json.dumps({"pending_verification": True})
            session.commit()

        transcript = (
            "oh my god this is Arshath actually I wanted to check my last op e prescription "
            "how many days am I supposed to take the tablet and apply the lotion?"
        )
        graph_result = {
            "reply": "Your doctor prescribed the medicine for the recorded duration.",
            "intent": "prescription_list",
            "records": [],
            "sources": [],
            "provider": "Groq",
            "escalation_offer": None,
        }
        with patch("main.run_patient_voice_graph", return_value=graph_result) as graph:
            response = self.client.post(
                "/api/patient/voice/session",
                headers={"Authorization": f"Bearer {verified.json()['token']}"},
                json={"consent": True, "conversation_id": conversation_id, "text": transcript},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["intent"], "prescription_list")
        graph.assert_called_once()
        self.assertEqual(graph.call_args.args[0], transcript)
        self.assertEqual(graph.call_args.kwargs["verification_status"], "verified")
        with SessionLocal() as session:
            saved_state = json.loads(session.get(Conversation, conversation_id).state_json)
        self.assertFalse(saved_state["pending_verification"])

    def test_audio_check_returns_warm_confirmation_without_capability_menu(self):
        import main

        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        with patch("main.run_patient_voice_graph", wraps=main.run_patient_voice_graph) as graph, patch(
            "main.groq_keys.complete",
            return_value=("Yes, I can hear you clearly, Workflow Test Patient. How can I help you today?", "test"),
        ):
            response = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                    "text": "Oh hello am I audible clearly?",
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json()["reply"],
            "Yes, I can hear you clearly, Workflow Test Patient. How can I help you today?",
        )
        self.assertNotIn("prescription", response.json()["reply"].lower())
        self.assertEqual(response.json()["intent"], "out_of_scope")
        graph.assert_called_once()

    def test_pending_verification_allows_audio_check_without_retrieving_private_records(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        conversation_id = verified.json()["conversation_id"]
        with SessionLocal() as session:
            conversation = session.get(Conversation, conversation_id)
            conversation.state_json = json.dumps({"pending_verification": True})
            session.commit()

        with patch("main.retrieve_patient_voice_records", side_effect=AssertionError("verification is pending")), patch(
            "main.groq_keys.complete",
            return_value=("Yes, I can hear you clearly. Before discussing records, are you Workflow Test Patient?", "test"),
        ):
            response = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={
                    "consent": True,
                    "conversation_id": conversation_id,
                    "text": "No, am I audible clearly?",
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("hear you clearly", response.json()["reply"].lower())
        self.assertEqual(response.json()["intent"], "verification_pending")

    def test_ambiguous_im_phrase_is_not_treated_as_a_different_name(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        with patch(
            "main.groq_keys.complete",
            return_value=("I hear you. What would you like help with today?", "test"),
        ):
            response = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                    "text": "Oh, hello. I'm out of it clearly",
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotEqual(response.json()["intent"], "identity_verification")

    def test_mismatched_name_and_explicit_denial_keep_identity_gate_closed(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        common_body = {"consent": True, "conversation_id": verified.json()["conversation_id"]}
        self.client.post(
            "/api/patient/voice/session",
            headers=headers,
            json={**common_body, "text": "I'm Alderman"},
        )
        denied = self.client.post(
            "/api/patient/voice/session",
            headers=headers,
            json={**common_body, "text": "No, I'm Alderman"},
        )
        self.assertEqual(denied.status_code, 200, denied.text)
        self.assertEqual(denied.json()["intent"], "identity_verification")
        self.assertIn("For your privacy", denied.json()["reply"])
        self.assertNotIn("doctor prescribe", denied.json()["reply"].lower())

    def test_silence_and_corrupted_repetition_are_rejected_before_patient_message_creation(self):
        self.assertFalse(is_valid_patient_voice_utterance("   "))
        self.assertFalse(is_valid_patient_voice_utterance("..."))
        self.assertFalse(is_valid_patient_voice_utterance("itching itching"))
        self.assertFalse(is_valid_patient_voice_utterance("itching itching itching"))
        self.assertTrue(is_valid_patient_voice_utterance("Can you hear me?"))
        self.assertTrue(is_valid_patient_voice_utterance("yes"))

        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        conversation_id = verified.json()["conversation_id"]
        for invalid_text in ("   ", "itching itching itching"):
            with self.subTest(invalid_text=invalid_text):
                response = self.client.post(
                    "/api/patient/voice/session/stream",
                    headers=headers,
                    json={
                        "text": invalid_text,
                        "consent": True,
                        "conversation_id": conversation_id,
                        "client_turn_id": f"invalid-{uuid.uuid4().hex[:8]}",
                    },
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIn('"type": "error"', response.text)
                self.assertNotIn('"type": "result"', response.text)
        with SessionLocal() as session:
            self.assertEqual(
                session.query(Message).filter(
                    Message.conversation_id == conversation_id,
                    Message.speaker == "Patient",
                ).count(),
                0,
            )
            self.assertEqual(
                session.query(Ticket).filter(Ticket.conversation_id == conversation_id).count(),
                0,
            )

    def test_consecutive_patient_voice_turns_create_one_patient_and_agent_message_each(self):
        with SessionLocal() as session:
            session.add(Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-11-28",
                department="General Medicine",
                doctor="Dr Test",
                diagnosis="Skin irritation",
                summary="Follow up after 5 days if not improved.",
            ))
            session.commit()
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        conversation_id = verified.json()["conversation_id"]
        for index, text in enumerate((
            "Can you hear me?",
            "When should I contact my doctor again?",
        )):
            response = self.client.post(
                "/api/patient/voice/session/stream",
                headers=headers,
                json={
                    "text": text,
                    "consent": True,
                    "conversation_id": conversation_id,
                    "client_turn_id": f"turn-{index}-{uuid.uuid4().hex[:8]}",
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn('"type": "result"', response.text)
        with SessionLocal() as session:
            patient_messages = session.query(Message).filter(
                Message.conversation_id == conversation_id,
                Message.speaker == "Patient",
            ).all()
            agent_messages = session.query(Message).filter(
                Message.conversation_id == conversation_id,
                Message.speaker == "AIERA",
            ).all()
            self.assertEqual(len(patient_messages), 2)
            self.assertEqual(len(agent_messages), 3)  # Includes the verification greeting.
            self.assertEqual(
                [message.text for message in patient_messages],
                ["Can you hear me?", "When should I contact my doctor again?"],
            )

    def test_natural_decline_does_not_create_escalation_ticket(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        patient_headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        offer = self.client.post(
            "/api/patient/voice/session",
            headers=patient_headers,
            json={
                "text": "Can I double my medication?",
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(offer.status_code, 200, offer.text)
        declined = self.client.post(
            "/api/patient/voice/escalations",
            headers=patient_headers,
            json={
                "conversation_id": verified.json()["conversation_id"],
                "question": "Can I double my medication?",
                "confirmation_text": "No, leave it for now.",
                **offer.json()["escalation_offer"],
            },
        )
        self.assertEqual(declined.status_code, 200, declined.text)
        self.assertTrue(declined.json()["declined"])
        self.assertIsNone(declined.json()["ticket"])
        with SessionLocal() as session:
            self.assertEqual(
                session.query(Ticket).filter(Ticket.conversation_id == verified.json()["conversation_id"]).count(),
                0,
            )

    def test_explicit_approval_without_pending_request_cannot_create_ticket(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        response = self.client.post(
            "/api/patient/voice/escalations",
            headers={"Authorization": f"Bearer {verified.json()['token']}"},
            json={
                "conversation_id": verified.json()["conversation_id"],
                "question": "Can I double my medication?",
                "confirmation_text": "Yes, please send it.",
                "reason": "Clinical review",
                "priority": "Medium",
                "department": "OP Clinical Team",
            },
        )
        self.assertEqual(response.status_code, 409, response.text)
        with SessionLocal() as session:
            self.assertEqual(
                session.query(Ticket).filter(
                    Ticket.conversation_id == verified.json()["conversation_id"]
                ).count(),
                0,
            )

    def test_escalation_consent_parser_accepts_voice_phrases_but_not_new_questions(self):
        for phrase in (
            "Yes, please.",
            "Sure, go ahead.",
            "Please ask my doctor.",
            "Go ahead and send it.",
            "Yes, please let my doctor know.",
            "Kindly inform the doctor.",
            "Go ahead and raise the high priority request.",
        ):
            with self.subTest(phrase=phrase):
                self.assertIs(classify_patient_escalation_confirmation(phrase), True)
        for phrase in ("No, leave it.", "Not now.", "I don't want to send it."):
            with self.subTest(phrase=phrase):
                self.assertIs(classify_patient_escalation_confirmation(phrase), False)
        self.assertIsNone(classify_patient_escalation_confirmation("Wait, can I ask something else?"))
        self.assertEqual(
            classify_intent("Wait, can I ask something else?")["intent"],
            "out_of_scope",
        )

    def test_new_question_while_escalation_is_pending_clears_confirmation_without_ticket(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        conversation_id = verified.json()["conversation_id"]
        first = self.client.post(
            "/api/patient/voice/session/stream",
            headers=headers,
            json={
                "text": "Can I double my medication?",
                "consent": True,
                "conversation_id": conversation_id,
            },
        )
        self.assertEqual(first.status_code, 200, first.text)
        first_events = [json.loads(line[6:]) for line in first.text.splitlines() if line.startswith("data: ")]
        first_result = next(event["result"] for event in first_events if event["type"] == "result")
        self.assertIsNotNone(first_result["escalation_offer"])

        second = self.client.post(
            "/api/patient/voice/session/stream",
            headers=headers,
            json={
                "text": "Wait, can I ask something else?",
                "consent": True,
                "conversation_id": conversation_id,
            },
        )
        self.assertEqual(second.status_code, 200, second.text)
        second_events = [json.loads(line[6:]) for line in second.text.splitlines() if line.startswith("data: ")]
        second_result = next(event["result"] for event in second_events if event["type"] == "result")
        self.assertIsNone(second_result["escalation_offer"])
        self.assertIsNone(second_result["ticket"])
        self.assertNotIn("send this to your doctor", second_result["reply"].casefold())
        with SessionLocal() as session:
            conversation = session.get(Conversation, conversation_id)
            self.assertEqual(conversation.escalation, "None")
            self.assertEqual(
                session.query(Ticket).filter(Ticket.conversation_id == conversation_id).count(),
                0,
            )

    def test_patient_call_ui_has_no_escalation_approval_controls(self):
        source = (Path(__file__).parent.parent / "frontend" / "src" / "PatientPortal.tsx").read_text(
            encoding="utf-8"
        )
        for removed_control in (
            "Yes, send request",
            "Not now",
            "Say yes or no to proceed",
            "phone-escalation-confirmation",
        ):
            with self.subTest(control=removed_control):
                self.assertNotIn(removed_control, source)

        second_call = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        self.assertEqual(second_call.status_code, 200, second_call.text)
        second_headers = {"Authorization": f"Bearer {second_call.json()['token']}"}
        unsupported = self.client.post(
            "/api/patient/voice/session",
            headers=second_headers,
            json={
                "text": "Can you help me plan a vacation?",
                "consent": True,
                "conversation_id": second_call.json()["conversation_id"],
            },
        )
        self.assertEqual(unsupported.status_code, 200, unsupported.text)
        self.assertIsNone(unsupported.json()["escalation_offer"])
        ended = self.client.post(
            "/api/patient/voice/end",
            headers=second_headers,
            json={"conversation_id": second_call.json()["conversation_id"], "duration_seconds": 4},
        )
        self.assertEqual(ended.status_code, 200, ended.text)
        self.assertEqual(ended.json()["status"], "Resolved")
        with SessionLocal() as session:
            self.assertEqual(
                session.query(Ticket).filter(Ticket.conversation_id == second_call.json()["conversation_id"]).count(),
                0,
            )

    def test_phone_smalltalk_and_nonmedical_questions_do_not_create_escalations(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        response = self.client.post(
            "/api/patient/voice/session",
            headers=headers,
            json={
                "text": "Can you hear me?",
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json()["reply"],
            "Yes, I can hear you clearly, Workflow Test Patient. How can I help you today?",
        )
        self.assertIsNone(response.json()["escalation_offer"])
        self.voice_llm_mock.assert_called()

        unrelated = self.client.post(
            "/api/patient/voice/session",
            headers=headers,
            json={
                "text": "Can you help me plan a vacation?",
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(unrelated.status_code, 200, unrelated.text)
        self.assertIsNone(unrelated.json()["escalation_offer"])
        with SessionLocal() as session:
            self.assertEqual(
                session.query(Ticket).filter(
                    Ticket.conversation_id == verified.json()["conversation_id"]
                ).count(),
                0,
            )

    def test_phone_retrieval_uses_only_the_verified_patients_prescription(self):
        other_patient_id = f"OTHER-{uuid.uuid4().hex[:8].upper()}"
        with SessionLocal() as session:
            session.add(Patient(
                id=other_patient_id,
                op_id=f"OP-{uuid.uuid4().hex[:8].upper()}",
                name="Other Test Patient",
                age=44,
                date_of_birth="1982-01-01",
                address="",
                gender="Not specified",
                phone="",
                language="English",
                registered="2026-01-01",
                status="Active",
                allergies="",
                latest_visit="Not recorded",
            ))
            session.add_all([
                Prescription(
                    id=f"RX-{uuid.uuid4().hex[:8]}",
                    patient_id=self.patient_id,
                    op_id=self.op_id,
                    consultation_id=None,
                    medication="Calamine lotion",
                    dosage="",
                    frequency="",
                    duration="",
                    instructions="Apply locally",
                    author="Dr Test",
                    doctor_id=None,
                    issued_at="2026-11-28",
                    source="Doctor-approved consultation",
                ),
                Prescription(
                    id=f"RX-{uuid.uuid4().hex[:8]}",
                    patient_id=other_patient_id,
                    op_id="OTHER-OP",
                    consultation_id=None,
                    medication="Private other-patient medicine",
                    dosage="",
                    frequency="",
                    duration="",
                    instructions="Do not disclose",
                    author="Dr Test",
                    doctor_id=None,
                    issued_at="2026-11-29",
                    source="Doctor-approved consultation",
                ),
            ])
            session.commit()

        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        with patch("main.groq_keys.complete", side_effect=fake_voice_completion) as complete:
            response = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={
                    "text": "What did my doctor prescribe?",
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        complete.assert_called_once()
        reply = response.json()["reply"]
        self.assertIn("Calamine lotion", reply)
        self.assertIn("Apply locally", reply)
        self.assertNotIn("Private other-patient medicine", reply)

    def test_calamine_overnight_question_uses_records_and_official_sources_without_guessing(self):
        with SessionLocal() as session:
            consultation = Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-11-28",
                department="General Medicine",
                doctor="Dr Test",
                diagnosis="Skin irritation",
                summary="Doctor reviewed local skin irritation.",
                instructions="Apply locally",
            )
            session.add(consultation)
            session.flush()
            consultation_id = consultation.id
            session.add(Prescription(
                id=f"RX-{uuid.uuid4().hex[:8]}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=consultation_id,
                medication="Calamine lotion",
                dosage="",
                frequency="",
                duration="",
                instructions="Apply locally",
                author="Dr Test",
                doctor_id=None,
                issued_at="2026-11-28",
                source="Doctor-approved consultation",
            ))
            session.commit()

        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        sources = [{
            "source": "DailyMed",
            "title": "Calamine lotion drug facts",
            "url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=test",
            "content": "Directions say to apply to affected area.",
        }]
        with (
            patch("main.medical_knowledge.retrieve", return_value=sources) as retrieve,
            patch(
                "main.groq_keys.complete",
                return_value=("The record only says to apply it locally and does not cover overnight use. [[ASK_CARE_TEAM]]", 1),
            ) as complete,
        ):
                response = self.client.post(
                    "/api/patient/voice/session",
                    headers=headers,
                    json={
                        "text": "Can I apply my calamine lotion overnight?",
                        "consent": True,
                        "conversation_id": verified.json()["conversation_id"],
                    },
                )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json()["reply"],
            "The record only says to apply it locally and does not cover overnight use.",
        )
        self.assertNotIn("[[", response.json()["reply"], "the control marker never reaches the patient")
        self.assertIn("Apply locally", "\n".join(message["content"] for message in complete.call_args.args[0]))
        self.assertEqual(response.json()["escalation_offer"]["consultation_id"], consultation_id)
        self.assertEqual(response.json()["sources"], sources)
        retrieve.assert_called_once_with(topic="", medication="Calamine lotion")

    def test_contextual_voice_transcription_corrects_food_to_foot_from_topical_op_context(self):
        with SessionLocal() as session:
            consultation = Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-11-28",
                department="General Medicine",
                doctor="Dr Test",
                diagnosis="Skin irritation",
                summary="Itching and redness on the right leg.",
                instructions="Keep the area clean.",
            )
            session.add(consultation)
            session.flush()
            session.add(Prescription(
                id=f"RX-{uuid.uuid4().hex[:8]}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=consultation.id,
                medication="Calamine lotion",
                dosage="",
                frequency="",
                duration="",
                instructions="For local application",
                author="Dr Test",
                doctor_id=None,
                issued_at="2026-11-28",
                source="Doctor-approved consultation",
            ))
            session.commit()

        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        self.assertEqual(verified.status_code, 200, verified.text)
        self.assertIn("calamine lotion", verified.json()["speech_hints"])
        self.assertIn("foot", verified.json()["speech_hints"])
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        with SessionLocal() as session:
            patient = session.get(Patient, self.patient_id)
            records = retrieve_patient_voice_records(
                session,
                patient,
                "Can I clean my foot before applying the lotion?",
            )
        self.assertIn("Prescription", {record["type"] for record in records})
        self.assertIn("Approved consultation", {record["type"] for record in records})

        complete_patch = patch("main.groq_keys.complete", return_value=("Yes, your doctor advised keeping the area clean before applying the lotion.", 1))
        complete = complete_patch.start()
        self.addCleanup(complete_patch.stop)
        response = self.client.post(
            "/api/patient/voice/session/stream",
            headers=headers,
            json={
                "text": "Can I clean my food before applying the lotion?",
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        result = next(event["result"] for event in events if event["type"] == "result")
        self.assertEqual(result["recognized_text"], "Can I clean my foot before applying the lotion?")
        self.assertEqual(result["reply"], "Yes, your doctor advised keeping the area clean before applying the lotion.")
        prompt = "\n".join(message["content"] for message in complete.call_args.args[0])
        self.assertIn("keep the area clean", prompt.casefold())
        self.assertIn("Calamine lotion", prompt)
        self.assertIsNone(result["escalation_offer"])
        self.assertIsNone(result["ticket"])
        self.assertEqual(
            correct_contextual_medical_transcription(
                "Can I clean my food before applying the lotion?",
                ["calamine lotion", "right leg", "foot"],
            ),
            "Can I clean my foot before applying the lotion?",
        )
        self.assertEqual(
            correct_contextual_medical_transcription(
                "Can I clean my food before applying the lotion?",
                ["food", "diet"],
            ),
            "Can I clean my food before applying the lotion?",
        )

    def test_followup_question_uses_duration_from_approved_consultation(self):
        with SessionLocal() as session:
            session.add(Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-11-28",
                department="General Medicine",
                doctor="Dr Test",
                diagnosis="Skin irritation",
                summary="Follow up after 5 days if not improved.",
            ))
            session.commit()
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        response = self.client.post(
            "/api/patient/voice/session/stream",
            headers=headers,
            json={
                "text": "When should I contact my doctor again?",
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        result = next(event["result"] for event in events if event["type"] == "result")
        self.assertEqual(result["reply"], "Your doctor advised you to follow up after 5 days.")
        self.assertIsNone(result["escalation_offer"])
        self.assertIsNone(result["ticket"])

    def test_followup_travel_question_uses_prior_medication_context_without_ticket_offer(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        conversation_id = verified.json()["conversation_id"]
        with SessionLocal() as session:
            session.add(Prescription(
                id=f"RX-{uuid.uuid4().hex[:8]}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=None,
                medication="Calamine lotion",
                dosage="",
                frequency="",
                duration="",
                instructions="Apply locally",
                author="Dr Test",
                doctor_id=None,
                issued_at="2026-11-28",
                source="Doctor-approved consultation",
            ))
            session.add(Message(
                conversation_id=conversation_id,
                speaker="AIERA",
                text="Your prescription lists calamine lotion for local application.",
                timestamp="12:00:00",
            ))
            session.commit()

        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        sources = [{
            "source": "DailyMed",
            "title": "Calamine lotion drug facts",
            "url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=test",
            "content": "Directions: Apply to affected area.",
            "retrieved_at": "2026-11-29T00:00:00+00:00",
        }]
        with (
            patch("main.medical_knowledge.retrieve", return_value=sources) as retrieve,
            patch("main.groq_keys.complete", return_value=("Your prescription is for local application; I don't see anything about travelling.", 1)) as complete,
        ):
            response = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={
                    "text": "Can I apply it while travelling?",
                    "consent": True,
                    "conversation_id": conversation_id,
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["escalation_offer"])
        self.assertEqual(response.json()["reply"], "Your prescription is for local application; I don't see anything about travelling.")
        prompt = "\n".join(message["content"] for message in complete.call_args.args[0])
        self.assertIn("Calamine lotion", prompt, "the earlier medicine is resolved from the conversation")
        self.assertIn("Directions: Apply to affected area.", prompt)
        retrieve.assert_called_once_with(topic="", medication="Calamine lotion")

    def test_application_instruction_present_in_prescription_is_answered_without_escalation(self):
        with SessionLocal() as session:
            session.add(Prescription(
                id=f"RX-{uuid.uuid4().hex[:8]}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=None,
                medication="Calamine lotion",
                dosage="",
                frequency="",
                duration="",
                instructions="Apply locally",
                author="Dr Test",
                doctor_id=None,
                issued_at="2026-11-28",
                source="Doctor-approved consultation",
            ))
            session.commit()
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        with (
            patch("main.medical_knowledge.retrieve", return_value=[]),
            patch("main.groq_keys.complete", return_value=("Yes, your prescription says to apply it locally.", 1)) as complete,
        ):
            response = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={
                    "text": "Can I apply Calamine lotion locally?",
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["reply"], "Yes, your prescription says to apply it locally.")
        self.assertIsNone(response.json()["escalation_offer"])
        prompt = "\n".join(message["content"] for message in complete.call_args.args[0])
        self.assertIn("Apply locally", prompt, "the answer is grounded on the recorded instruction")

    def test_double_medication_question_offers_doctor_without_approving_change(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        response = self.client.post(
            "/api/patient/voice/session",
            headers=headers,
            json={
                "text": "Can I double my medication?",
                "consent": True,
                "conversation_id": verified.json()["conversation_id"],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["ticket"])
        self.assertIn("care team", response.json()["reply"].casefold())
        self.assertIsNotNone(response.json()["escalation_offer"])

    def test_patient_voice_passes_recent_conversation_history_to_answer_generation(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}
        with patch("main.groq_keys.complete", return_value=("Use the approved instructions.", 1)) as complete:
            first = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={
                    "text": "What is eczema?",
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                },
            )
            second = self.client.post(
                "/api/patient/voice/session",
                headers=headers,
                json={
                    "text": "Can you repeat that?",
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                },
            )
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        latest_prompt = "\n".join(
            message["content"]
            for message in complete.call_args_list[-1].args[0]
        )
        self.assertIn("RECENT_CONVERSATION", latest_prompt)
        self.assertIn("What is eczema?", latest_prompt)

    def test_patient_voice_stream_returns_tokens_and_final_grounded_response(self):
        verified = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True},
        )
        headers = {"Authorization": f"Bearer {verified.json()['token']}"}

        def complete(_messages, *, max_tokens, response_format=None, stream_callback=None, cancellation_token=None):
            stream_callback("Eczema is ")
            stream_callback("a skin condition.")
            return "Eczema is a skin condition.", 1

        sources = [{
            "source": "MedlinePlus",
            "title": "Eczema",
            "url": "https://medlineplus.gov/eczema.html",
            "content": "Eczema is a skin condition.",
        }]
        with (
            patch("main.medical_knowledge.retrieve", return_value=sources),
            patch("main.groq_keys.complete", side_effect=complete),
        ):
            response = self.client.post(
                "/api/patient/voice/session/stream",
                headers=headers,
                json={
                    "text": "What is eczema?",
                    "consent": True,
                    "conversation_id": verified.json()["conversation_id"],
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(
            [event["text"] for event in events if event["type"] == "token"],
            ["Eczema is ", "a skin condition."],
        )
        result = next(event["result"] for event in events if event["type"] == "result")
        self.assertEqual(result["reply"], "Eczema is a skin condition.")
        self.assertEqual(result["provider"], "Groq")
        self.assertIsNone(result["ticket"])

    def test_clinical_creation_requires_reviewed_consultation_workflow(self):
        consultation_response = self.client.post(
            f"/api/patients/{self.patient_id}/consultations",
            headers=self.headers(),
            json={
                "date": "2026-11-28",
                "department": "General Medicine",
                "reason": "Scheduled review",
                "clinical_notes": "Clinical assessment recorded by doctor.",
                "diagnosis": "No diagnosis recorded",
                "instructions": "Return if symptoms worsen.",
            },
        )
        self.assertEqual(consultation_response.status_code, 409, consultation_response.text)

        record_response = self.client.post(
            f"/api/patients/{self.patient_id}/records",
            headers=self.headers(),
            json={
                "record_type": "Laboratory result",
                "title": "Blood panel",
                "details": "Results reviewed.",
            },
        )
        self.assertEqual(record_response.status_code, 409, record_response.text)

        prescription_response = self.client.post(
            f"/api/patients/{self.patient_id}/prescriptions",
            headers=self.headers(),
            json={
                "medication": "Test medication",
                "dosage": "One tablet",
                "frequency": "Once daily",
                "duration": "Five days",
            },
        )
        self.assertEqual(prescription_response.status_code, 409, prescription_response.text)

        profile_response = self.client.get(
            f"/api/patients/{self.patient_id}",
            headers=self.headers(),
        )
        self.assertEqual(profile_response.status_code, 200, profile_response.text)
        profile = profile_response.json()
        self.assertEqual(profile["consultations"], [])
        self.assertEqual(profile["records"], [])
        self.assertEqual(profile["prescriptions"], [])

    def test_nurse_cannot_write_clinical_records_or_consultations(self):
        consultation = self.client.post(
            f"/api/patients/{self.patient_id}/consultations",
            headers=self.headers("nurse"),
            json={"department": "General Medicine", "reason": "Review"},
        )
        record = self.client.post(
            f"/api/patients/{self.patient_id}/records",
            headers=self.headers("nurse"),
            json={"record_type": "Note", "title": "Test", "details": "Not authorized."},
        )
        prescription = self.client.post(
            f"/api/patients/{self.patient_id}/prescriptions",
            headers=self.headers("nurse"),
            json={"medication": "Test", "dosage": "1", "frequency": "Daily", "duration": "1 day"},
        )
        self.assertEqual(consultation.status_code, 403)
        self.assertEqual(record.status_code, 403)
        self.assertEqual(prescription.status_code, 403)

    def test_phone_review_does_not_mutate_call_transcript_but_chat_reply_does(self):
        phone_conversation_id = f"CALL-{uuid.uuid4().hex[:8].upper()}"
        chat_conversation_id = f"CHAT-{uuid.uuid4().hex[:8].upper()}"
        phone_ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        chat_ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        with SessionLocal() as session:
            for conversation_id, channel in (
                (phone_conversation_id, "Simulated phone"),
                (chat_conversation_id, "PATIENT CHAT"),
            ):
                session.add(Conversation(
                    id=conversation_id,
                    patient_id=self.patient_id,
                    op_id=self.op_id,
                    channel=channel,
                    language="English",
                    start_time="2026-11-28 10:00",
                    duration="00:30",
                    status="Escalated",
                    agent="Patient Support",
                    escalation="Open",
                ))
            session.flush()
            session.add(Message(
                conversation_id=phone_conversation_id,
                speaker="Patient",
                text="Original phone transcript",
                timestamp="10:00:00",
            ))
            for ticket_id, conversation_id, source in (
                (phone_ticket_id, phone_conversation_id, "PHONE CALL"),
                (chat_ticket_id, chat_conversation_id, "PATIENT CHAT"),
            ):
                session.add(Ticket(
                    id=ticket_id,
                    patient_id=self.patient_id,
                    op_id=self.op_id,
                    question="Please review this concern.",
                    conversation_id=conversation_id,
                    reason="Clinical review",
                    priority="High",
                    department="General Medicine",
                    assignee=None,
                    created="2026-11-28 10:00",
                    status="Open",
                    doctor_response=None,
                    source=source,
                    ai_summary=None,
                ))
            session.commit()

        phone_response = self.client.post(
            f"/api/tickets/{phone_ticket_id}/messages",
            headers=self.headers(),
            json={"text": "Doctor reviewed the phone escalation."},
        )
        chat_response = self.client.post(
            f"/api/tickets/{chat_ticket_id}/messages",
            headers=self.headers(),
            json={"text": "Doctor response to the patient."},
        )
        self.assertEqual(phone_response.status_code, 200, phone_response.text)
        self.assertEqual(chat_response.status_code, 200, chat_response.text)
        self.assertIsNone(phone_response.json()["message"])
        self.assertIsNotNone(chat_response.json()["message"])

        phone_detail = self.client.get(f"/api/tickets/{phone_ticket_id}", headers=self.headers()).json()
        chat_detail = self.client.get(f"/api/tickets/{chat_ticket_id}", headers=self.headers()).json()
        self.assertEqual(len(phone_detail["messages"]), 1)
        self.assertEqual(phone_detail["ticket"]["doctor_response"], "Doctor reviewed the phone escalation.")
        self.assertEqual(len(chat_detail["messages"]), 1)
        self.assertEqual(chat_detail["messages"][0]["text"], "Doctor response to the patient.")

    def test_followup_is_created_and_audited(self):
        response = self.client.post(
            f"/api/patients/{self.patient_id}/followups",
            headers=self.headers(),
            json={"instruction": "Return for review.", "scheduled": "2099-12-31", "channel": "Patient portal"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        followup = response.json()
        profile = self.client.get(f"/api/patients/{self.patient_id}", headers=self.headers()).json()
        self.assertEqual(profile["followups"][0]["id"], followup["id"])
        with SessionLocal() as session:
            self.assertTrue(session.query(AuditLog).filter(AuditLog.action == f"Scheduled follow-up {followup['id']}").first())
        edited = self.client.patch(
            f"/api/followups/{followup['id']}",
            headers=self.headers(),
            json={"instruction": "Updated approved instruction.", "scheduled": "2099-12-30", "channel": "Phone"},
        )
        self.assertEqual(edited.status_code, 200, edited.text)
        self.assertEqual(edited.json()["instruction"], "Updated approved instruction.")
        denied = self.client.patch(
            f"/api/followups/{followup['id']}",
            headers=self.headers("nurse"),
            json={"instruction": "Unauthorized edit."},
        )
        self.assertEqual(denied.status_code, 403)
        archived = self.client.delete(
            f"/api/archive/followups/{followup['id']}",
            headers=self.headers(),
        )
        self.assertEqual(archived.status_code, 200, archived.text)
        self.assertNotIn(
            followup["id"],
            [row["id"] for row in self.client.get("/api/followups", headers=self.headers()).json()],
        )
        restored = self.client.patch(
            f"/api/archive/followups/{followup['id']}",
            headers=self.headers(),
        )
        self.assertEqual(restored.status_code, 200, restored.text)

    def test_ticket_metadata_and_staff_replies_are_editable_but_patient_messages_are_immutable(self):
        conversation_id = f"CHAT-{uuid.uuid4().hex[:8].upper()}"
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        with SessionLocal() as session:
            session.add(Conversation(
                id=conversation_id,
                patient_id=self.patient_id,
                op_id=self.op_id,
                channel="PATIENT CHAT",
                language="English",
                start_time="2026-11-28 10:00",
                duration="00:00",
                status="Open",
                agent="Doctor Coordination",
                escalation="Open",
            ))
            session.flush()
            patient_message = Message(
                conversation_id=conversation_id,
                speaker="Patient",
                text="Original patient question.",
                timestamp="10:00:00",
            )
            care_message = Message(
                conversation_id=conversation_id,
                speaker="Arshath",
                text="Original care-team reply.",
                timestamp="10:01:00",
            )
            session.add_all((patient_message, care_message))
            session.add(Ticket(
                id=ticket_id,
                patient_id=self.patient_id,
                op_id=self.op_id,
                question=patient_message.text,
                conversation_id=conversation_id,
                reason="Original reason",
                priority="Medium",
                department="OP Clinical Team",
                assignee=None,
                created="2026-11-28 10:00",
                status="Open",
                doctor_response=care_message.text,
                source="PATIENT CHAT",
                ai_summary=None,
            ))
            session.commit()
            patient_message_id = patient_message.id
            care_message_id = care_message.id

        updated_ticket = self.client.patch(
            f"/api/tickets/{ticket_id}",
            headers=self.headers(),
            json={"reason": "Updated reason", "department": "General Medicine", "priority": "High", "assignee": "Arshath"},
        )
        self.assertEqual(updated_ticket.status_code, 200, updated_ticket.text)
        self.assertEqual(updated_ticket.json()["priority"], "High")
        self.assertEqual(updated_ticket.json()["assignee"], "Arshath")

        edited_reply = self.client.patch(
            f"/api/messages/{care_message_id}",
            headers=self.headers(),
            json={"text": "Corrected care-team reply."},
        )
        self.assertEqual(edited_reply.status_code, 200, edited_reply.text)
        self.assertEqual(edited_reply.json()["text"], "Corrected care-team reply.")
        immutable = self.client.patch(
            f"/api/messages/{patient_message_id}",
            headers=self.headers(),
            json={"text": "Altered patient content."},
        )
        self.assertEqual(immutable.status_code, 409)

        archived = self.client.delete(
            f"/api/archive/messages/{care_message_id}",
            headers=self.headers(),
        )
        self.assertEqual(archived.status_code, 200, archived.text)
        detail = self.client.get(f"/api/tickets/{ticket_id}", headers=self.headers()).json()
        self.assertFalse(any(message["id"] == care_message_id for message in detail["messages"]))
        self.assertIsNone(detail["ticket"]["doctor_response"])

        restored = self.client.patch(
            f"/api/archive/messages/{care_message_id}",
            headers=self.headers(),
        )
        self.assertEqual(restored.status_code, 200, restored.text)
        detail = self.client.get(f"/api/tickets/{ticket_id}", headers=self.headers()).json()
        self.assertEqual(detail["ticket"]["doctor_response"], "Corrected care-team reply.")

    def test_consultation_draft_approval_links_reviewed_records_and_is_idempotent(self):
        extraction = ConsultationExtraction(
            presenting_complaints=["Cough"],
            symptoms=["Night cough"],
            diagnoses=["Acute bronchitis"],
            treatments=["Warm compresses"],
            prescriptions=[ExtractedPrescription(
                medication="Example medicine",
                dosage="One tablet",
                frequency="Twice daily",
                duration="Five days",
            )],
            allergies=["Pollen"],
            instructions=["Rest and hydrate"],
            follow_up_recommendations=["Review in one week"],
        )
        draft_response = self.client.post(
            f"/api/patients/{self.patient_id}/consultation-drafts",
            headers=self.headers(),
            json={"request_key": f"test-{uuid.uuid4().hex}", "department": "General Medicine"},
        )
        self.assertEqual(draft_response.status_code, 200, draft_response.text)
        draft_id = draft_response.json()["id"]
        duplicate = self.client.post(
            f"/api/patients/{self.patient_id}/consultation-drafts",
            headers=self.headers(),
            json={"request_key": draft_response.json()["request_key"], "department": "General Medicine"},
        )
        self.assertEqual(duplicate.status_code, 200, duplicate.text)
        self.assertEqual(duplicate.json()["id"], draft_id)

        with patch("main.extract_consultation_fields", return_value=extraction):
            extracted = self.client.post(
                f"/api/consultation-drafts/{draft_id}/extract",
                headers=self.headers(),
                json={"clinical_notes": "Doctor documented cough and treatment details."},
            )
        self.assertEqual(extracted.status_code, 200, extracted.text)
        self.assertEqual(extracted.json()["status"], "Pending Review")
        before_approval = self.client.get(
            f"/api/patients/{self.patient_id}", headers=self.headers()
        ).json()
        self.assertEqual(before_approval["consultations"], [])
        self.assertEqual(before_approval["records"], [])
        self.assertEqual(before_approval["prescriptions"], [])
        incomplete_review = self.client.post(
            f"/api/consultation-drafts/{draft_id}/approve",
            headers=self.headers(),
            json={"section_decisions": {}, "reviewed_extraction": extraction.model_dump()},
        )
        self.assertEqual(incomplete_review.status_code, 400, incomplete_review.text)
        with patch("main.groq_keys.complete", side_effect=GroqUnavailable("test")):
            patient_reply = self.client.post(
                "/api/patient/voice/session",
                headers=self.patient_headers(),
                json={"text": "What medicine did the doctor prescribe?", "consent": True},
            )
        self.assertEqual(patient_reply.status_code, 503, patient_reply.text)

        decisions = {
            "presenting_complaints": "approved",
            "symptoms": "approved",
            "diagnoses": "approved",
            "treatments": "approved",
            "prescriptions": "approved",
            "allergies": "rejected",
            "instructions": "approved",
            "follow_up_recommendations": "approved",
        }
        reviewed = extraction.model_dump()
        reviewed["allergies"] = []
        approved = self.client.post(
            f"/api/consultation-drafts/{draft_id}/approve",
            headers=self.headers(),
            json={"section_decisions": decisions, "reviewed_extraction": reviewed},
        )
        self.assertEqual(approved.status_code, 200, approved.text)
        consultation_id = approved.json()["id"]
        self.assertEqual(approved.json()["doctor"], "Arshath")
        self.assertIsNotNone(approved.json()["doctor_id"])
        self.assertEqual(approved.json()["ai_extraction"]["treatments"], ["Warm compresses"])
        self.assertEqual(approved.json()["extraction_review"]["reviewed_extraction"]["treatments"], ["Warm compresses"])

        repeated = self.client.post(
            f"/api/consultation-drafts/{draft_id}/approve",
            headers=self.headers(),
            json={"section_decisions": decisions, "reviewed_extraction": reviewed},
        )
        self.assertEqual(repeated.status_code, 200, repeated.text)
        self.assertEqual(repeated.json()["id"], consultation_id)
        approved_patient_reply = self.client.post(
            "/api/patient/voice/session",
            headers=self.patient_headers(),
            json={"text": "What medicine did the doctor prescribe?", "consent": True},
        )
        self.assertEqual(approved_patient_reply.status_code, 200, approved_patient_reply.text)
        self.assertIn("Example medicine", approved_patient_reply.json()["reply"])
        with SessionLocal() as session:
            self.assertEqual(session.query(Visit).filter_by(patient_id=self.patient_id).count(), 1)
            self.assertEqual(session.query(Prescription).filter_by(patient_id=self.patient_id).count(), 1)
            self.assertGreater(session.query(MedicalRecord).filter_by(patient_id=self.patient_id).count(), 0)
            treatment_record = session.query(MedicalRecord).filter_by(
                patient_id=self.patient_id, consultation_id=consultation_id, record_type="Treatment"
            ).one()
            self.assertEqual(treatment_record.details, "Warm compresses")
            self.assertTrue(session.query(ConsultationDraft).filter_by(id=draft_id, status="Approved").first())
            visit = session.get(Visit, consultation_id)
            self.assertIsNotNone(visit.doctor_id)
            self.assertEqual(visit.doctor_id, session.query(User).filter_by(username="doctor").one().id)
            self.assertEqual(visit.doctor_id, session.query(ConsultationDraft).filter_by(id=draft_id).one().doctor_id)
            self.assertFalse(session.query(MedicalRecord).filter_by(patient_id=self.patient_id, record_type="Allergy").count())
            prescription = session.query(Prescription).filter_by(patient_id=self.patient_id).one()
            self.assertEqual(prescription.consultation_id, consultation_id)
            self.assertEqual(prescription.doctor_id, visit.doctor_id)

    def test_extraction_failure_preserves_notes_for_retry_without_creating_records(self):
        draft = self.client.post(
            f"/api/patients/{self.patient_id}/consultation-drafts",
            headers=self.headers(),
            json={"request_key": f"extract-retry-{uuid.uuid4().hex}", "department": "Doctor Consultation"},
        )
        self.assertEqual(draft.status_code, 200, draft.text)
        draft_id = draft.json()["id"]
        notes = "Patient reports itching and a rash for five days."
        extraction = ConsultationExtraction(presenting_complaints=["Itching and rash for five days"])

        with patch(
            "main.extract_consultation_fields",
            side_effect=[
                HTTPException(503, "Clinical extraction failed: Groq model is unavailable"),
                extraction,
            ],
        ):
            failed = self.client.post(
                f"/api/consultation-drafts/{draft_id}/extract",
                headers=self.headers(),
                json={"clinical_notes": notes},
            )
            self.assertEqual(failed.status_code, 503, failed.text)
            saved_draft = self.client.get(
                f"/api/consultation-drafts/{draft_id}",
                headers=self.headers(),
            )
            self.assertEqual(saved_draft.status_code, 200, saved_draft.text)
            self.assertEqual(saved_draft.json()["clinical_notes"], notes)
            self.assertEqual(saved_draft.json()["status"], "Draft")
            with SessionLocal() as session:
                self.assertEqual(session.query(Visit).filter_by(patient_id=self.patient_id).count(), 0)
                self.assertEqual(session.query(MedicalRecord).filter_by(patient_id=self.patient_id).count(), 0)

            retried = self.client.post(
                f"/api/consultation-drafts/{draft_id}/extract",
                headers=self.headers(),
                json={"clinical_notes": saved_draft.json()["clinical_notes"]},
            )
        self.assertEqual(retried.status_code, 200, retried.text)
        self.assertEqual(retried.json()["status"], "Pending Review")
        self.assertEqual(retried.json()["clinical_notes"], notes)
        with SessionLocal() as session:
            self.assertEqual(session.query(Visit).filter_by(patient_id=self.patient_id).count(), 0)
            self.assertEqual(session.query(MedicalRecord).filter_by(patient_id=self.patient_id).count(), 0)

    def test_only_doctor_can_create_consultation_draft(self):
        response = self.client.post(
            f"/api/patients/{self.patient_id}/consultation-drafts",
            headers=self.headers("nurse"),
            json={"request_key": f"test-{uuid.uuid4().hex}", "department": "General Medicine"},
        )
        self.assertEqual(response.status_code, 403)

    def test_consultation_audio_transcription_uses_local_whisper_and_requires_draft_access(self):
        draft_response = self.client.post(
            f"/api/patients/{self.patient_id}/consultation-drafts",
            headers=self.headers(),
            json={"request_key": f"dictation-{uuid.uuid4().hex}", "department": "General Medicine"},
        )
        self.assertEqual(draft_response.status_code, 200, draft_response.text)
        draft_id = draft_response.json()["id"]

        class FakeWord:
            def __init__(self, word, probability):
                self.word = word
                self.probability = probability

        class FakeSegment:
            text = " one word"
            words = [FakeWord(" one", 0.31), FakeWord(" word", 0.98)]

        class FakeInfo:
            language = "en"

        class FakeWhisper:
            def transcribe(self, path, **kwargs):
                with wave.open(path, "rb") as normalized:
                    self_outer.assertEqual(normalized.getnchannels(), 1)
                    self_outer.assertEqual(normalized.getsampwidth(), 2)
                    self_outer.assertEqual(normalized.getframerate(), 16000)
                    self_outer.assertEqual(normalized.getnframes(), 1600)
                self_outer.assertEqual(kwargs["language"], "en")
                self_outer.assertEqual(kwargs["beam_size"], 5)
                self_outer.assertTrue(kwargs["word_timestamps"])
                return iter([FakeSegment()]), FakeInfo()

        self_outer = self
        with patch("main.get_consultation_whisper", return_value=FakeWhisper()):
            response = self.client.post(
                f"/api/consultation-drafts/{draft_id}/transcribe",
                headers=self.headers(),
                files={"audio": ("consultation.wav", silent_wav(), "audio/wav")},
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["text"], "one word")
        self.assertEqual(response.json()["uncertain_words"], ["one"])

        class SilentWhisper:
            def transcribe(self, *args, **kwargs):
                return iter([]), FakeInfo()

        with patch("main.get_consultation_whisper", return_value=SilentWhisper()):
            silence = self.client.post(
                f"/api/consultation-drafts/{draft_id}/transcribe",
                headers=self.headers(),
                files={"audio": ("consultation.wav", silent_wav(), "audio/wav")},
            )
        self.assertEqual(silence.status_code, 422, silence.text)
        self.assertEqual(silence.json()["detail"], "No speech could be recognized")

        with patch("main.get_consultation_whisper") as whisper:
            corrupted = self.client.post(
                f"/api/consultation-drafts/{draft_id}/transcribe",
                headers=self.headers(),
                files={"audio": ("consultation.webm", b"not a completed recording", "audio/webm")},
            )
        self.assertEqual(corrupted.status_code, 422, corrupted.text)
        self.assertIn("invalid, incomplete", corrupted.json()["detail"])
        whisper.assert_not_called()

        unsupported = self.client.post(
            f"/api/consultation-drafts/{draft_id}/transcribe",
            headers=self.headers(),
            files={"audio": ("consultation.xyz", b"audio", "audio/xyz")},
        )
        self.assertEqual(unsupported.status_code, 415, unsupported.text)

        empty = self.client.post(
            f"/api/consultation-drafts/{draft_id}/transcribe",
            headers=self.headers(),
            files={"audio": ("consultation.wav", b"", "audio/wav")},
        )
        self.assertEqual(empty.status_code, 400, empty.text)

        denied = self.client.post(
            f"/api/consultation-drafts/{draft_id}/transcribe",
            headers=self.headers("nurse"),
            files={"audio": ("consultation.wav", silent_wav(), "audio/wav")},
        )
        self.assertEqual(denied.status_code, 403, denied.text)

    def test_trash_restores_patient_and_consultation_cascades_without_losing_archive_state(self):
        archived_at = "2026-01-10T12:00:00"
        with SessionLocal() as session:
            visit = Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-11-28",
                department="General Medicine",
                doctor="Arshath",
                diagnosis="Recorded diagnosis",
                summary="Consultation summary.",
            )
            session.add(visit)
            session.flush()
            record = MedicalRecord(
                id=f"MR-{uuid.uuid4().hex[:12].upper()}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=visit.id,
                record_type="Clinical note",
                title="Consultation record",
                details="Recorded clinical note.",
                author="Arshath",
                date="2026-11-28",
                source="Hospital EMR",
                archived_at=archived_at,
            )
            prescription = Prescription(
                id=f"RX-{uuid.uuid4().hex[:12].upper()}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=visit.id,
                medication="Recorded medicine",
                dosage="One tablet",
                frequency="Daily",
                duration="Five days",
                author="Arshath",
                issued_at="2026-11-28",
                source="Hospital EMR",
            )
            session.add_all([record, prescription])
            conversation_id = f"CONV-{uuid.uuid4().hex[:12].upper()}"
            session.add(Conversation(
                id=conversation_id,
                patient_id=self.patient_id,
                op_id=self.op_id,
                channel="PATIENT CHAT",
                language="English",
                start_time="2026-11-28T10:00:00",
                duration="00:01:00",
                status="Closed",
                agent="AIERA",
                escalation="No",
            ))
            session.flush()
            ticket_id = f"TKT-{uuid.uuid4().hex[:12].upper()}"
            session.add(Ticket(
                id=ticket_id,
                patient_id=self.patient_id,
                op_id=self.op_id,
                question="How should I prepare?",
                conversation_id=conversation_id,
                reason="Preparation query",
                priority="Low",
                department="General Medicine",
                created="2026-11-28",
                status="Closed",
                source="PATIENT CHAT",
            ))
            session.add(Message(
                conversation_id=conversation_id,
                speaker="Patient",
                text="How should I prepare?",
                timestamp="2026-11-28T10:00:00",
            ))
            followup_id = f"FU-{uuid.uuid4().hex[:12].upper()}"
            session.add(FollowUp(
                id=followup_id,
                patient_id=self.patient_id,
                op_id=self.op_id,
                instruction="Attend review.",
                scheduled="2026-12-01",
                reminder="",
                channel="SMS",
                completion="Pending",
                approved_by="Arshath",
            ))
            session.commit()
            consultation_id = visit.id
            record_id = record.id
            prescription_id = prescription.id

        draft_response = self.client.post(
            f"/api/patients/{self.patient_id}/consultation-drafts",
            headers=self.headers(),
            json={"request_key": f"trash-draft-{uuid.uuid4().hex}", "department": "General Medicine"},
        )
        self.assertEqual(draft_response.status_code, 200, draft_response.text)
        draft_id = draft_response.json()["id"]
        other_doctor_headers = {
            "Authorization": "Bearer " + jwt.encode(
                {"sub": "other-doctor", "name": "Other Doctor", "role": "doctor"},
                os.getenv("AIERA_SECRET", "local-development-secret"),
                algorithm="HS256",
            )
        }
        other_doctor_trash = self.client.get("/api/trash", headers=other_doctor_headers)
        self.assertEqual(other_doctor_trash.status_code, 200, other_doctor_trash.text)
        self.assertNotIn(draft_id, [item["record_id"] for item in other_doctor_trash.json()["items"]])
        other_doctor_restore = self.client.patch(
            f"/api/trash/drafts/{draft_id}",
            headers=other_doctor_headers,
        )
        self.assertEqual(other_doctor_restore.status_code, 403, other_doctor_restore.text)
        patient_deleted = self.client.delete(
            f"/api/trash/patients/{self.patient_id}",
            headers=self.headers(),
        )
        self.assertEqual(patient_deleted.status_code, 200, patient_deleted.text)
        self.assertTrue(patient_deleted.json()["deleted_at"])
        self.assertNotIn(self.patient_id, [row["id"] for row in self.client.get("/api/patients", headers=self.headers()).json()])
        hidden_profile = self.client.get(
            f"/api/patients/{self.patient_id}?include_archived=true",
            headers=self.headers(),
        )
        self.assertEqual(hidden_profile.status_code, 404)
        trashed_resources = {
            (item["resource"], item["record_id"])
            for item in self.client.get("/api/trash", headers=self.headers()).json()["items"]
        }
        for expected in (
            ("consultations", str(consultation_id)),
            ("records", record_id),
            ("prescriptions", prescription_id),
            ("conversations", conversation_id),
            ("tickets", ticket_id),
            ("followups", followup_id),
            ("drafts", draft_id),
        ):
            self.assertIn(expected, trashed_resources)
        blocked_child_restore = self.client.patch(
            f"/api/trash/consultations/{consultation_id}",
            headers=self.headers(),
        )
        self.assertEqual(blocked_child_restore.status_code, 409, blocked_child_restore.text)

        denied_trash_access = self.client.get("/api/trash", headers=self.headers("nurse"))
        self.assertEqual(denied_trash_access.status_code, 403)
        denied_delete = self.client.delete(
            f"/api/trash/patients/{self.patient_id}",
            headers=self.headers("nurse"),
        )
        self.assertEqual(denied_delete.status_code, 403)

        restored_patient = self.client.patch(
            f"/api/trash/patients/{self.patient_id}",
            headers=self.headers(),
        )
        self.assertEqual(restored_patient.status_code, 200, restored_patient.text)
        self.assertIsNone(restored_patient.json()["deleted_at"])
        detail = self.client.get(
            f"/api/patients/{self.patient_id}?include_archived=true",
            headers=self.headers(),
        )
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual([row["id"] for row in detail.json()["consultations"]], [consultation_id])
        self.assertEqual(detail.json()["records"][0]["archived_at"], archived_at)
        self.assertEqual([row["id"] for row in detail.json()["conversations"]], [conversation_id])
        self.assertEqual(len(detail.json()["conversations"][0]["messages"]), 1)
        self.assertEqual([row["id"] for row in detail.json()["tickets"]], [ticket_id])
        self.assertEqual([row["id"] for row in detail.json()["consultation_drafts"]], [draft_id])
        self.assertEqual(len(detail.json()["followups"]), 1)

        deleted_consultation = self.client.delete(
            f"/api/trash/consultations/{consultation_id}",
            headers=self.headers(),
        )
        self.assertEqual(deleted_consultation.status_code, 200, deleted_consultation.text)
        self.assertEqual(
            self.client.get(
                f"/api/patients/{self.patient_id}?include_archived=true",
                headers=self.headers(),
            ).json()["consultations"],
            [],
        )
        restored_consultation = self.client.patch(
            f"/api/trash/consultations/{consultation_id}",
            headers=self.headers(),
        )
        self.assertEqual(restored_consultation.status_code, 200, restored_consultation.text)
        with SessionLocal() as session:
            restored_record = session.get(MedicalRecord, record_id)
            restored_prescription = session.query(Prescription).filter_by(patient_id=self.patient_id).one()
            self.assertIsNone(restored_record.deleted_at)
            self.assertEqual(restored_record.archived_at, archived_at)
            self.assertIsNone(restored_prescription.deleted_at)

    def test_simultaneous_draft_creation_with_same_key_is_idempotent(self):
        request_key = f"parallel-{uuid.uuid4().hex}"
        barrier = Barrier(2)

        def wait_for_both_queries(session, user):
            barrier.wait(timeout=10)
            return staff_id_for_user(session, user)

        def create_draft():
            with TestClient(app) as client:
                return client.post(
                    f"/api/patients/{self.patient_id}/consultation-drafts",
                    headers=self.headers(),
                    json={
                        "request_key": request_key,
                        "date": "2026-11-28",
                        "department": "General Medicine",
                    },
                )

        with patch("main.staff_id_for_user", side_effect=wait_for_both_queries):
            with ThreadPoolExecutor(max_workers=2) as executor:
                responses = list(executor.map(lambda _: create_draft(), range(2)))

        self.assertEqual([response.status_code for response in responses], [200, 200])
        self.assertEqual(responses[0].json()["id"], responses[1].json()["id"])

    def test_approval_merges_into_existing_patient_history_chronologically(self):
        with SessionLocal() as session:
            previous_visit = Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2020-05-04",
                department="General Medicine",
                doctor="Arshath",
                diagnosis="Seasonal allergies",
                summary="Previous consultation.",
            )
            session.add(previous_visit)
            session.flush()
            previous_record = MedicalRecord(
                id=f"MR-{uuid.uuid4().hex[:12].upper()}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=previous_visit.id,
                record_type="Clinical note",
                title="Previous note",
                details="Historical clinical entry.",
                author="Arshath",
                date="2020-05-04",
                source="Hospital EMR",
            )
            session.add(previous_record)
            session.add(Prescription(
                id=f"RX-{uuid.uuid4().hex[:12].upper()}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=previous_visit.id,
                medication="Previous medicine",
                dosage="One tablet",
                frequency="Daily",
                duration="Seven days",
                author="Arshath",
                issued_at="2020-05-04",
                source="Hospital EMR",
            ))
            session.commit()
            previous_visit_id = previous_visit.id

        draft = self.client.post(
            f"/api/patients/{self.patient_id}/consultation-drafts",
            headers=self.headers(),
            json={"request_key": f"existing-{uuid.uuid4().hex}", "department": "General Medicine"},
        ).json()
        extraction = ConsultationExtraction(symptoms=["Intermittent headache"])
        with patch("main.extract_consultation_fields", return_value=extraction):
            extracted = self.client.post(
                f"/api/consultation-drafts/{draft['id']}/extract",
                headers=self.headers(),
                json={"clinical_notes": "Doctor documented an intermittent headache."},
            )
        self.assertEqual(extracted.status_code, 200, extracted.text)
        approval = self.client.post(
            f"/api/consultation-drafts/{draft['id']}/approve",
            headers=self.headers(),
            json={
                "section_decisions": {"symptoms": "approved"},
                "reviewed_extraction": extraction.model_dump(),
            },
        )
        self.assertEqual(approval.status_code, 200, approval.text)
        profile = self.client.get(
            f"/api/patients/{self.patient_id}", headers=self.headers()
        ).json()
        self.assertEqual(len(profile["consultations"]), 2)
        self.assertEqual(profile["consultations"][0]["id"], approval.json()["id"])
        self.assertEqual(profile["consultations"][1]["id"], previous_visit_id)
        self.assertEqual(len(profile["prescriptions"]), 1)
        self.assertEqual(profile["prescriptions"][0]["consultation_id"], previous_visit_id)
        self.assertEqual(len(profile["records"]), 2)
        self.assertTrue(all(record["consultation_id"] is not None for record in profile["records"]))

    def test_archiving_consultation_hides_and_restores_linked_records(self):
        with SessionLocal() as session:
            visit = Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-01-02",
                department="General Medicine",
                doctor="Arshath",
                diagnosis="Recorded diagnosis",
                summary="Consultation note",
            )
            session.add(visit)
            session.flush()
            record = MedicalRecord(
                id=f"MR-{uuid.uuid4().hex[:12].upper()}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                consultation_id=visit.id,
                record_type="Clinical note",
                title="Consultation record",
                details="Doctor-authored note.",
                author="Arshath",
                date="2026-01-02",
                source="Hospital EMR",
            )
            session.add(record)
            session.commit()
            visit_id = visit.id

        denied = self.client.delete(
            f"/api/archive/consultations/{visit_id}",
            headers=self.headers("nurse"),
        )
        self.assertEqual(denied.status_code, 403)
        archived = self.client.delete(
            f"/api/archive/consultations/{visit_id}",
            headers=self.headers(),
        )
        self.assertEqual(archived.status_code, 200, archived.text)
        profile = self.client.get(
            f"/api/patients/{self.patient_id}", headers=self.headers()
        ).json()
        self.assertEqual(profile["consultations"], [])
        self.assertEqual(profile["records"], [])

        restored = self.client.patch(
            f"/api/archive/consultations/{visit_id}",
            headers=self.headers(),
        )
        self.assertEqual(restored.status_code, 200, restored.text)
        profile = self.client.get(
            f"/api/patients/{self.patient_id}", headers=self.headers()
        ).json()
        self.assertEqual(len(profile["consultations"]), 1)
        self.assertEqual(len(profile["records"]), 1)

    def test_archived_patient_and_patient_data_are_hidden_until_restored(self):
        with SessionLocal() as session:
            session.add(Visit(
                patient_id=self.patient_id,
                op_id=self.op_id,
                date="2026-01-02",
                department="General Medicine",
                doctor="Arshath",
                summary="Existing consultation.",
            ))
            session.add(FollowUp(
                id=f"FU-{uuid.uuid4().hex[:12].upper()}",
                patient_id=self.patient_id,
                op_id=self.op_id,
                instruction="Return for review.",
                scheduled="2099-12-31",
                reminder="Pending",
                channel="Patient portal",
                completion="Pending",
                approved_by="Arshath",
            ))
            session.commit()

        archived = self.client.delete(
            f"/api/archive/patients/{self.patient_id}",
            headers=self.headers(),
        )
        self.assertEqual(archived.status_code, 200, archived.text)
        patient_ids = [
            row["id"]
            for row in self.client.get("/api/patients", headers=self.headers()).json()
        ]
        self.assertNotIn(self.patient_id, patient_ids)
        self.assertEqual(
            self.client.get(f"/api/patients/{self.patient_id}", headers=self.headers()).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                "/api/patient/verify",
                json={
                    "patient_identifier": self.patient_id,
                    "spoken_name": "Workflow Test Patient",
                    "consent": True,
                },
            ).status_code,
            403,
        )
        profile = self.client.get(
            f"/api/patients/{self.patient_id}?include_archived=true",
            headers=self.headers(),
        )
        self.assertEqual(profile.status_code, 200, profile.text)
        self.assertTrue(profile.json()["patient"]["archived_at"])
        self.assertEqual(len(profile.json()["consultations"]), 1)
        self.assertEqual(len(profile.json()["followups"]), 1)

        restored = self.client.patch(
            f"/api/archive/patients/{self.patient_id}",
            headers=self.headers(),
        )
        self.assertEqual(restored.status_code, 200, restored.text)
        patient_ids = [
            row["id"]
            for row in self.client.get("/api/patients", headers=self.headers()).json()
        ]
        self.assertIn(self.patient_id, patient_ids)
        profile = self.client.get(
            f"/api/patients/{self.patient_id}", headers=self.headers()
        ).json()
        self.assertEqual(len(profile["consultations"]), 1)
        self.assertEqual(len(profile["followups"]), 1)


if __name__ == "__main__":
    unittest.main()
