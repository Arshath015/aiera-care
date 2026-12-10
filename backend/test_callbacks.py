import json
import os
import re
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from unittest.mock import PropertyMock, patch

from fastapi import Response
from fastapi.testclient import TestClient

_test_database = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(_test_database.name, "callbacks.db").replace("\\", "/"))
os.environ["AIERA_LLM_INTENT"] = "off"  # intent calls are enabled explicitly with mocked completion in focused tests

from jose import jwt  # noqa: E402

import callback_service  # noqa: E402
import caller_numbers  # noqa: E402
import main  # noqa: E402
from main import (  # noqa: E402
    AgentLog,
    Base,
    Callback,
    Conversation,
    Message,
    Patient,
    Prescription,
    SECRET,
    SessionLocal,
    Ticket,
    Visit,
    app,
    engine,
    ensure_schema,
)


def fake_patient_voice_completion(messages, **_kwargs):
    system = messages[0]["content"]
    request = json.loads(messages[-1]["content"])
    if "Classify the patient's latest utterance as an explicit yes" in system:
        phrase = request.get("utterance", "").casefold()
        decision = "yes" if re.search(r"\b(?:yes|please go ahead|kindly let|inform|tell|notify)\b", phrase) else (
            "no" if re.search(r"\b(?:no|not now|don't want)\b", phrase) else "unclear"
        )
        return json.dumps({"decision": decision, "confidence": "high"}), 1
    if "You classify the patient's latest message in a hospital phone call" in system:
        phrase = request.get("latest_message", "").casefold()
        if "next consultation" in phrase:
            decision = {"intent": "followup_question", "confidence": "high"}
        elif "yeah" in phrase and "when will i get back" in phrase:
            decision = {"intent": "response_timeline", "confidence": "high"}
        elif "when will i get back" in phrase and "how much time" in phrase:
            decision = {"intent": "clarify", "confidence": "high", "clarification": "Do you mean the doctor's reply time or your next consultation?"}
        elif re.search(r"\b(?:how long|how soon|when will).*(?:doctor|reply|respond|response)\b", phrase):
            decision = {"intent": "response_timeline", "confidence": "high"}
        elif "doctor call" in phrase or "call me" in phrase:
            decision = {"intent": "callback_question", "confidence": "high"}
        elif re.search(r"\b(?:hello|hi|hey|thanks|thank you|goodbye)\b", phrase):
            decision = {"intent": "smalltalk", "confidence": "high"}
        else:
            decision = {"intent": "out_of_scope", "confidence": "high"}
        return json.dumps(decision), 1

    question = str(request.get("question", "")).casefold()
    patient_name = request.get("authenticated_patient_name", "the patient")
    session = request.get("SESSION_CONTEXT", {})
    guidance = session.get("safety_guidance", {})
    records = request.get("APPROVED_PATIENT_RECORDS", [])
    sources = request.get("OFFICIAL_REFERENCE", [])
    kind = guidance.get("kind")
    if session.get("verification_status") == "pending_verification":
        answer = f"Yes, I can hear you clearly. Before discussing records, are you {patient_name}?"
    elif re.search(r"\b(?:audible|inaudible|hear me|can you hear|are you there|mic working)\b", question):
        answer = f"Yes, I can hear you clearly, {patient_name}. How can I help you today?"
    elif kind == "new_or_worsening_symptom":
        summary = guidance.get("previous_visit_summary")
        comparison = f" Since your last visit for {summary}," if summary else ""
        priority = guidance.get("priority")
        ask = "Shall I raise this as a high-priority request?" if priority == "High" else "Would you like me to flag this for your care team?"
        answer = f"I'm sorry you're dealing with that.{comparison} please see your doctor soon. {ask}"
    elif kind == "care_team_request_status":
        item = guidance.get("request") or {}
        callback_status = (item.get("callback") or {}).get("status")
        if guidance.get("just_confirmed"):
            answer = "I've passed this to your doctor. Your request is with your care team."
        elif guidance.get("pending_offer") and not item:
            answer = "I haven't sent it to your doctor yet. I can't give an exact reply time. Shall I send it now?"
        elif item.get("has_response") and callback_status in ("Pending", "Ringing"):
            answer = "Your doctor has replied to your request, and we're calling you now."
        elif item.get("has_response") and item.get("delivered"):
            answer = "Your doctor replied to your request, and I shared it with you on this call."
        elif guidance.get("intent") == "callback_question":
            answer = "Yes, once your doctor replies, we'll call you back."
        elif not item:
            answer = "No question has been sent to your doctor yet. What would you like to ask your doctor?"
        elif guidance.get("intent") == "confirmation":
            answer = f"Your request is already with your care team ({str(item.get('status') or 'open').lower()}), so there is nothing more to send."
        elif guidance.get("repeat_question"):
            answer = "It's still awaiting doctor review. I don't have an exact time; we'll call when they reply."
        else:
            note = guidance.get("response_time_note")
            answer = (
                f"Your request is open. {note} I can't promise an exact time."
                if note else
                f"Your request is {str(item.get('status') or 'open').lower()}, awaiting doctor review. I can't give an exact time."
            )
    elif kind == "visit_request":
        answer = (
            "Your high-priority concern should be checked right away; please contact the front desk."
            if guidance.get("urgent_request_active") else
            "Please contact the front desk to arrange an appointment."
        )
    elif kind in ("followup_timing", "scheduled_followup"):
        record = guidance.get("approved_record", {})
        match = re.search(r"\b(after|in|within)\s+((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?|weeks?|months?))", record.get("details", ""), re.IGNORECASE)
        if match:
            answer = f"Your doctor advised you to follow up {match.group(1)} {match.group(2)}."
        elif kind == "scheduled_followup":
            answer = f"Your follow-up is scheduled for {record.get('date')}."
        else:
            answer = "I don't see an approved follow-up time in your records."
    elif kind == "prescription_list" and records:
        descriptions = []
        for item in records:
            if item.get("type") != "Prescription":
                continue
            details = [str(item.get("medication") or "").strip()]
            details.extend(
                str(item.get(key)).strip()
                for key in ("dosage", "frequency")
                if item.get(key) and item.get(key) != "not recorded"
            )
            if item.get("duration") and item.get("duration") != "not recorded":
                details.append(f"for {str(item['duration']).strip()}")
            if item.get("instructions") and item.get("instructions") != "not recorded":
                details.append(str(item["instructions"]).strip())
            if all(item.get(key) == "not recorded" for key in ("dosage", "frequency", "duration")):
                details.append("with no dosage, frequency or duration recorded")
            descriptions.append(", ".join(detail for detail in details if detail))
        answer = f"Your doctor prescribed {'; '.join(descriptions)}."
    elif kind == "clinical_review_offer":
        reason = str(guidance.get("reason", "")).casefold()
        if "not found" in reason:
            answer = "I don't see that in your records. Would you like me to ask your care team? [[ASK_CARE_TEAM]]"
        elif "medication change" in reason:
            answer = "I can't recommend changing your medication. Would you like me to ask your care team? [[ASK_CARE_TEAM]]"
        else:
            answer = "Your record doesn't cover that. Would you like me to ask your care team? [[ASK_CARE_TEAM]]"
    elif records and records[0].get("type") == "Prescription":
        item = next((record for record in records if record.get("medication", "").casefold() == "cetirizine"), records[0])
        if "apply" in question:
            answer = f"Yes, your prescription says to apply it {item.get('instructions')}."
        else:
            details = [item.get("medication"), item.get("dosage"), item.get("frequency")]
            if item.get("duration"):
                details.append(f"for {item['duration']}")
            answer = f"Your doctor prescribed {', '.join(value for value in details if value)}."
    elif sources:
        answer = "In general, eczema is a skin condition."
    elif re.search(r"\b(?:no thanks|not now)\b", question):
        answer = "No problem, I haven't sent anything. What else can I help with?"
    elif question.strip() in {"hello", "hi", "hey"}:
        answer = f"Hello, {patient_name}, how can I help you today?"
    else:
        answer = "I can help with that. What would you like to know?"
    return answer, 1


SHORT_RESPONSE = "You may apply the lotion as instructed on your prescription. Please contact the hospital if irritation worsens."
FAKE_WAV = Response(content=b"RIFF....WAVE", media_type="audio/wav")


class CallbackWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database_path = engine.url.database
        if database_path:
            os.makedirs(os.path.dirname(database_path), exist_ok=True)
        engine.dispose()
        Base.metadata.create_all(engine)
        ensure_schema()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        engine.dispose()

    def setUp(self):
        suffix = uuid.uuid4().hex[:6].upper()
        self.phone = f"+91 9{int(suffix, 16) % 10**9:09d}"
        self.patient_id = f"CB-{suffix}"
        self.op_id = f"OP-CB-{suffix}"
        self.other_id = f"CBX-{suffix}"
        self.conversation_id = f"CONV-{suffix}"
        self.ticket_id = f"TKT-{suffix}"
        with SessionLocal() as session:
            for pid, op, name, phone in (
                (self.patient_id, self.op_id, "Arshath Kumar", self.phone),
                (self.other_id, f"OP-{self.other_id}", "Other Person", "+91 91111 22222"),
            ):
                session.add(Patient(
                    id=pid, op_id=op, name=name, age=30, date_of_birth="1995-01-01", address="", gender="Not specified",
                    phone=phone, language="English", registered="2026-01-01", status="Active", allergies="",
                    latest_visit="Not recorded",
                ))
            session.add(Conversation(
                id=self.conversation_id, patient_id=self.patient_id, op_id=self.op_id, channel="Patient phone call",
                language="English", start_time="2026-11-28 10:00", duration="00:40", status="Escalated",
                agent="Doctor Coordination", escalation="Open",
            ))
            session.flush()
            session.add(Message(conversation_id=self.conversation_id, speaker="Patient", text="Can I apply the lotion overnight?", timestamp="10:00:00"))
            session.add(Ticket(
                id=self.ticket_id, patient_id=self.patient_id, op_id=self.op_id, question="Can I apply the lotion overnight?",
                conversation_id=self.conversation_id, reason="Prescription does not specify requested use", priority="Medium",
                department="OP Clinical Team", created="2026-11-28 10:01", status="Open", source="PHONE CALL",
            ))
            session.commit()
        self.tts = patch("main.synthesize_wav", return_value=FAKE_WAV)
        self.tts.start()
        self.llm = patch("main.condense_doctor_response", return_value=None)
        self.llm.start()
        self.voice_llm = patch("main.groq_keys.complete", side_effect=fake_patient_voice_completion)
        self.voice_llm.start()
        self.provider_configured = patch.object(
            type(main.groq_keys),
            "configured",
            new_callable=PropertyMock,
            return_value=True,
        )
        self.provider_configured.start()

    def tearDown(self):
        self.tts.stop()
        self.llm.stop()
        self.voice_llm.stop()
        self.provider_configured.stop()

    # ---- helpers ----

    def staff(self, role="doctor"):
        token = jwt.encode({"sub": "doctor", "name": "Dr Test", "role": role}, SECRET, algorithm="HS256")
        return {"Authorization": f"Bearer {token}"}

    def bearer(self, token):
        return {"Authorization": f"Bearer {token}"}

    def respond(self, text=SHORT_RESPONSE, resolve=False):
        response = self.client.post(f"/api/tickets/{self.ticket_id}/messages", headers=self.staff(), json={"text": text, "resolve": resolve})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["ticket"]

    def callbacks(self):
        with SessionLocal() as session:
            return [(row.id, row.status, row.attempt) for row in session.query(Callback).filter_by(ticket_id=self.ticket_id).order_by(Callback.attempt)]

    def summary(self):
        return self.client.get(f"/api/tickets/{self.ticket_id}", headers=self.staff()).json()["ticket"]["callback"]

    def incoming(self, number=None):
        return self.client.get("/api/callbacks/incoming", params={"number": self.phone if number is None else number}).json()["incoming"]

    def ring_and_accept(self):
        self.respond()
        call = self.incoming()[0]
        accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone})
        self.assertEqual(accepted.status_code, 200, accepted.text)
        return call["id"], accepted.json()

    def verified_session(self, identifier=None):
        callback_id, accepted = self.ring_and_accept()
        verified = self.client.post(
            f"/api/callbacks/{callback_id}/verify", headers=self.bearer(accepted["call_token"]),
            json={"patient_identifier": identifier or self.op_id},
        )
        self.assertEqual(verified.status_code, 200, verified.text)
        return callback_id, accepted, verified.json()

    def rows(self):
        with SessionLocal() as session:
            return [
                {c.name: getattr(row, c.name) for c in Callback.__table__.columns}
                for row in session.query(Callback).filter_by(ticket_id=self.ticket_id).order_by(Callback.attempt)
            ]

    def first_call_unanswered(self):
        """Doctor responds, the phone rings, nobody answers."""
        self.respond()
        call = self.incoming()[0]
        self.age_callback(call["id"], ringing_at=callback_service.RING_SECONDS + 5)
        self.incoming()
        return call["id"]

    def second_call_unanswered(self):
        first = self.first_call_unanswered()
        retry = self.rows()[1]
        self.age_callback(retry["id"], scheduled_for=5)
        call = self.incoming()[0]
        self.age_callback(call["id"], ringing_at=callback_service.RING_SECONDS + 5)
        self.incoming()
        return first, retry["id"]

    def age_callback(self, callback_id, **fields):
        with SessionLocal() as session:
            row = session.get(Callback, callback_id)
            for key, seconds in fields.items():
                setattr(row, key, (datetime.now() - timedelta(seconds=seconds)).isoformat(timespec="seconds"))
            session.commit()

    # ---- doctor response -> automatic callback ----

    def test_saving_a_response_automatically_places_one_simulated_callback(self):
        ticket = self.respond()
        callback = ticket["callback"]
        self.assertEqual(callback["status"], "Pending")
        self.assertEqual(callback["attempt"], 1)
        self.assertEqual(callback["trigger"], "response saved")
        self.assertEqual(callback["number_masked"], caller_numbers.mask_number(self.phone))
        self.assertNotIn(self.phone, str(callback), "the full number is never exposed")
        self.assertEqual(len(self.callbacks()), 1)

    def test_saving_or_editing_the_same_response_repeatedly_never_duplicates_the_callback(self):
        self.respond()
        self.respond()
        self.respond("Edited advice for the patient.")
        self.respond(SHORT_RESPONSE)
        self.assertEqual(len(self.callbacks()), 1)

    def test_editing_before_delivery_updates_the_text_that_will_be_read_without_a_new_call(self):
        self.respond("First draft.")
        self.respond("Final answer: use it as prescribed.")
        call = self.incoming()[0]
        accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone}).json()
        token = self.client.post(
            f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]), json={"patient_identifier": self.op_id},
        ).json()["token"]
        delivered = self.client.post(f"/api/callbacks/{call['id']}/deliver", headers=self.bearer(token)).json()
        self.assertEqual(delivered["full_text"], "Final answer: use it as prescribed.")
        self.assertEqual(len(self.callbacks()), 1)

    def test_simultaneous_saves_still_place_exactly_one_callback(self):
        def save(index):
            return self.client.post(f"/api/tickets/{self.ticket_id}/messages", headers=self.staff(), json={"text": f"Response {index % 2}"}).status_code
        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = list(pool.map(save, range(6)))
        self.assertTrue(all(status == 200 for status in statuses), statuses)
        self.assertEqual(len(self.callbacks()), 1)

    def test_a_chat_or_unsaved_response_does_not_place_a_callback(self):
        self.client.patch(f"/api/tickets/{self.ticket_id}", headers=self.staff(), json={"status": "In Review"})
        self.assertEqual(self.callbacks(), [])

    def test_a_patient_without_a_registered_number_gets_a_failed_callback_not_a_call(self):
        with SessionLocal() as session:
            session.get(Patient, self.patient_id).phone = ""
            session.commit()
        callback = self.respond()["callback"]
        self.assertEqual(callback["status"], "Failed")
        self.assertEqual(callback["failure_reason"], "No registered mobile number on file")
        self.assertEqual(self.incoming(), [])

    # ---- the simulated phone ----

    def test_the_call_only_rings_on_the_patients_registered_number(self):
        self.respond()
        self.assertEqual(self.incoming("+91 90000 00012"), [])
        self.assertEqual(self.incoming("+91 91111 22222"), [])
        self.assertEqual(self.incoming(""), [])
        ringing = self.incoming()
        self.assertEqual(len(ringing), 1)
        self.assertEqual(self.summary()["status"], "Ringing")

    def test_the_incoming_call_shows_identity_only_and_no_medical_information(self):
        self.respond()
        call = self.incoming()[0]
        self.assertEqual(call["caller"], "Aiera Care")
        self.assertEqual(call["patient_name"], "Arshath Kumar")
        blob = str(call)
        for secret in (SHORT_RESPONSE, "lotion", self.op_id, self.patient_id, self.phone):
            self.assertNotIn(secret, blob)

    def test_an_unanswered_call_becomes_no_answer(self):
        self.respond()
        call = self.incoming()[0]
        self.age_callback(call["id"], ringing_at=callback_service.RING_SECONDS + 5)
        self.assertEqual(self.incoming(), [])
        self.assertEqual(self.rows()[0]["status"], "No Answer")

    def test_a_callback_no_phone_picks_up_becomes_no_answer(self):
        self.respond()
        callback_id = self.callbacks()[0][0]
        self.age_callback(callback_id, updated_at=callback_service.PENDING_SECONDS + 5)
        self.assertEqual(self.summary()["status"], "Scheduled")
        self.assertEqual(self.rows()[0]["status"], "No Answer")

    def test_declining_the_call_is_recorded(self):
        self.respond()
        call = self.incoming()[0]
        response = self.client.post(f"/api/callbacks/{call['id']}/decline", json={"number": self.phone})
        self.assertEqual(response.json()["status"], "Declined")
        self.assertEqual(self.summary()["status"], "Declined")
        self.assertEqual(self.incoming(), [])

    def test_another_number_cannot_accept_or_decline_the_call(self):
        self.respond()
        call = self.incoming()[0]
        for action in ("accept", "decline"):
            response = self.client.post(f"/api/callbacks/{call['id']}/{action}", json={"number": "+91 90000 00012"})
            self.assertEqual(response.status_code, 404)
        self.assertEqual(self.summary()["status"], "Ringing")

    def test_a_call_can_only_be_accepted_once(self):
        callback_id, _ = self.ring_and_accept()
        again = self.client.post(f"/api/callbacks/{callback_id}/accept", json={"number": self.phone})
        self.assertEqual(again.status_code, 409)

    # ---- greeting and verification come before any medical information ----

    def test_accepting_greets_by_name_and_asks_for_the_patient_id_without_revealing_the_response(self):
        callback_id, accepted = self.ring_and_accept()
        greeting = " ".join(accepted["greeting_parts"])
        self.assertIn("Arshath", greeting)
        self.assertIn("Aiera Care", greeting)
        self.assertRegex(greeting, r"patient ID")
        self.assertEqual(len(accepted["greeting_parts"]), 2)
        self.assertEqual(accepted["tone"], "calm")
        blob = str(accepted)
        for secret in (SHORT_RESPONSE, "lotion", self.op_id, self.phone):
            self.assertNotIn(secret, blob)
        self.assertEqual(self.summary()["status"], "Accepted")
        with SessionLocal() as session:
            channel = session.get(Conversation, accepted["conversation_id"]).channel
        self.assertEqual(channel, "Callback phone call")

    def test_before_verification_only_the_fixed_lines_can_be_spoken(self):
        callback_id, accepted = self.ring_and_accept()
        headers = self.bearer(accepted["call_token"])
        for line in accepted["greeting_parts"] + accepted["speech"]["retry"] + accepted["speech"]["locked"]:
            ok = self.client.post(f"/api/callbacks/{callback_id}/tts", headers=headers, json={"text": line})
            self.assertEqual(ok.status_code, 200, line)
        for forbidden in (SHORT_RESPONSE, "Your doctor says: " + SHORT_RESPONSE, "Read out the patient's medicine list"):
            denied = self.client.post(f"/api/callbacks/{callback_id}/tts", headers=headers, json={"text": forbidden})
            self.assertEqual(denied.status_code, 403, forbidden)
        self.assertEqual(self.client.post(f"/api/callbacks/{callback_id}/tts", json={"text": accepted["greeting_parts"][0]}).status_code in (401, 403), True)

    def test_a_wrong_id_and_another_patients_real_id_fail_identically(self):
        callback_id, accepted = self.ring_and_accept()
        headers = self.bearer(accepted["call_token"])
        unknown = self.client.post(f"/api/callbacks/{callback_id}/verify", headers=headers, json={"patient_identifier": "NO-SUCH-ID"})
        someone_else = self.client.post(f"/api/callbacks/{callback_id}/verify", headers=headers, json={"patient_identifier": self.other_id})
        self.assertEqual((unknown.status_code, unknown.json()), (someone_else.status_code, someone_else.json()))
        self.assertEqual(unknown.status_code, 403)
        self.assertEqual(unknown.json()["detail"], caller_numbers.ID_NOT_VERIFIED_MESSAGE)
        self.assertNotIn("token", unknown.json())

    def test_three_wrong_ids_end_the_call_as_failed_and_share_nothing(self):
        callback_id, accepted = self.ring_and_accept()
        headers = self.bearer(accepted["call_token"])
        statuses = [
            self.client.post(f"/api/callbacks/{callback_id}/verify", headers=headers, json={"patient_identifier": f"BAD-{n}"}).status_code
            for n in range(3)
        ]
        self.assertEqual(statuses, [403, 403, 429])
        summary = self.summary()
        self.assertEqual((summary["status"], summary["verification_result"]), ("Failed", "Locked"))
        self.assertEqual(summary["verification_attempts"], 3)
        self.assertIsNone(summary["delivered_at"])
        locked = self.client.post(f"/api/callbacks/{callback_id}/verify", headers=headers, json={"patient_identifier": self.op_id})
        self.assertIn(locked.status_code, (409, 429))

    def test_a_correct_id_issues_a_patient_session_but_returns_no_medical_information(self):
        callback_id, accepted, verified = self.verified_session()
        self.assertEqual(verified["patient"]["id"], self.patient_id)
        self.assertTrue(verified["token"])
        for secret in (SHORT_RESPONSE, "lotion"):
            self.assertNotIn(secret, str(verified))
        self.assertEqual(self.summary()["verification_result"], "Verified")

    def test_the_response_is_only_released_to_a_verified_patient_session(self):
        callback_id, accepted = self.ring_and_accept()
        with_call_token = self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=self.bearer(accepted["call_token"]))
        self.assertEqual(with_call_token.status_code, 403)
        unverified_patient = jwt.encode(
            {"sub": self.patient_id, "patient_id": self.patient_id, "name": "Arshath Kumar", "role": "patient", "cb": callback_id},
            SECRET, algorithm="HS256",
        )
        # A genuine patient token for this call that skipped verification still gets nothing.
        refused = self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=self.bearer(unverified_patient))
        self.assertEqual(refused.status_code, 403)
        self.assertEqual(self.client.post(f"/api/callbacks/{callback_id}/deliver").status_code in (401, 403), True)

    def test_a_patient_token_from_another_call_cannot_read_this_response(self):
        callback_id, accepted, verified = self.verified_session()
        other = jwt.encode(
            {"sub": self.other_id, "patient_id": self.other_id, "name": "Other Person", "role": "patient", "cb": callback_id},
            SECRET, algorithm="HS256",
        )
        self.assertEqual(self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=self.bearer(other)).status_code, 403)

    # ---- delivering the exact response ----

    def test_a_short_response_is_read_out_exactly_as_the_doctor_wrote_it(self):
        callback_id, accepted, verified = self.verified_session()
        delivered = self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=self.bearer(verified["token"])).json()
        self.assertEqual(delivered["full_text"], SHORT_RESPONSE)
        self.assertEqual(delivered["spoken_text"], f"Your doctor says: {SHORT_RESPONSE}")
        self.assertFalse(delivered["was_shortened"])
        self.assertIn(delivered["closing"], callback_service.CLOSINGS)

    def test_delivery_updates_the_callback_ticket_and_call_history(self):
        callback_id, accepted, verified = self.verified_session()
        self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=self.bearer(verified["token"]))
        summary = self.summary()
        self.assertIsNotNone(summary["delivered_at"])
        ticket = self.client.get(f"/api/tickets/{self.ticket_id}", headers=self.staff()).json()["ticket"]
        self.assertEqual(ticket["response_state"], "delivered")
        self.assertEqual(ticket["response_delivered_via"], "callback call")
        self.assertEqual(ticket["status"], "Resolved")
        with SessionLocal() as session:
            texts = [row.text for row in session.query(Message).filter_by(conversation_id=accepted["conversation_id"]).order_by(Message.id)]
            events = [row.event for row in session.query(AgentLog).filter_by(conversation_id=self.conversation_id)]
        self.assertIn(f"Your doctor says: {SHORT_RESPONSE}", texts)
        self.assertIn(texts[-1], callback_service.CLOSINGS)
        for event in ("Callback requested", "Callback ringing", "Callback accepted", "Patient ID verified", "Doctor response delivered"):
            self.assertIn(event, events)

    def test_a_long_response_is_summarised_without_changing_its_meaning(self):
        long_text = ("Apply the lotion once at night on the right leg only. Do not cover the area with a bandage. "
                     "Keep the area clean and dry, and wash your hands before and after applying. Stop using it and "
                     "call the hospital if you see swelling, blisters or the redness spreads. Review after 5 days.")
        self.assertGreater(len(long_text), callback_service.SPOKEN_SUMMARY_THRESHOLD)
        self.respond(long_text)
        call = self.incoming()[0]
        accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone}).json()
        token = self.client.post(f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]), json={"patient_identifier": self.patient_id}).json()["token"]
        delivered = self.client.post(f"/api/callbacks/{call['id']}/deliver", headers=self.bearer(token)).json()
        # No safe shortening is available (the model is mocked off), so a note of this length is read in full
        # rather than dropping part of an instruction.
        self.assertFalse(delivered["was_shortened"])
        self.assertEqual(delivered["spoken_text"], f"Your doctor says: {long_text}")
        self.assertEqual(delivered["full_text"], long_text, "the exact response is always kept in full")

    def test_a_summary_that_invents_a_number_is_rejected(self):
        long_text = "Apply it at night. " * 30 + "Review after 5 days."
        spoken, shortened = callback_service.summarize_for_speech(long_text, lambda text: "Apply it twice a day for 10 days.")
        self.assertTrue(shortened)
        self.assertNotIn("10 days", spoken)
        faithful, _ = callback_service.summarize_for_speech(long_text, lambda text: "Apply it at night and review after 5 days.")
        self.assertEqual(faithful, "Apply it at night and review after 5 days.")

    # ---- follow-up conversation, acknowledgement and completion ----

    def test_a_follow_up_escalation_raised_during_the_callback_is_linked_to_the_original_ticket(self):
        callback_id, accepted, verified = self.verified_session()
        with SessionLocal() as session:
            conversation = session.get(Conversation, accepted["conversation_id"])
            conversation.escalation = "Pending confirmation"
            session.add(Message(conversation_id=conversation.id, speaker="Patient", text="Can I take paracetamol with it?", timestamp="10:05:00"))
            session.commit()
        created = self.client.post(
            "/api/patient/voice/escalations", headers=self.bearer(verified["token"]),
            json={"conversation_id": accepted["conversation_id"], "question": "Can I take paracetamol with it?",
                  "confirmation_text": "yes please", "reason": "Combining medicines needs a doctor", "priority": "Medium", "department": "OP Clinical Team"},
        )
        self.assertEqual(created.status_code, 200, created.text)
        follow_up = created.json()["ticket"]
        self.assertEqual(follow_up["related_ticket_id"], self.ticket_id)
        history = self.client.get(f"/api/tickets/{self.ticket_id}/callbacks", headers=self.staff()).json()
        self.assertEqual([item["id"] for item in history["follow_up_tickets"]], [follow_up["id"]])

    def test_acknowledgement_and_a_normal_end_complete_the_callback(self):
        callback_id, accepted, verified = self.verified_session()
        headers = self.bearer(verified["token"])
        self.assertEqual(self.client.post(f"/api/callbacks/{callback_id}/acknowledge", headers=headers).status_code, 409, "nothing delivered yet")
        self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=headers)
        self.assertEqual(self.client.post(f"/api/callbacks/{callback_id}/acknowledge", headers=headers).status_code, 200)
        ended = self.client.post(f"/api/callbacks/{callback_id}/end", headers=headers, json={"duration_seconds": 75}).json()
        self.assertEqual(ended["status"], "Completed")
        summary = self.summary()
        self.assertEqual(summary["status"], "Completed")
        self.assertIsNotNone(summary["acknowledged_at"])
        with SessionLocal() as session:
            conversation = session.get(Conversation, accepted["conversation_id"])
            self.assertEqual((conversation.duration, conversation.status), ("01:15", "Resolved"))

    def test_ending_before_verification_is_a_failed_call_that_shared_nothing(self):
        callback_id, accepted = self.ring_and_accept()
        ended = self.client.post(f"/api/callbacks/{callback_id}/end", headers=self.bearer(accepted["call_token"]), json={"duration_seconds": 5}).json()
        self.assertEqual(ended["status"], "Failed")
        self.assertIn("before the patient was verified", ended["failure_reason"])
        self.assertIsNone(ended["delivered_at"])

    def test_ending_after_verification_but_before_delivery_is_failed(self):
        callback_id, accepted, verified = self.verified_session()
        ended = self.client.post(f"/api/callbacks/{callback_id}/end", headers=self.bearer(verified["token"]), json={"duration_seconds": 9}).json()
        self.assertEqual(ended["status"], "Failed")

    # ---- controlled retry ----

    def test_a_declined_call_can_be_retried_after_the_cooldown_with_a_new_attempt(self):
        self.respond()
        call = self.incoming()[0]
        self.client.post(f"/api/callbacks/{call['id']}/decline", json={"number": self.phone})
        too_soon = self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff())
        self.assertEqual(too_soon.status_code, 409)
        self.assertIn("wait", too_soon.json()["detail"].lower())
        self.age_callback(call["id"], ended_at=callback_service.RETRY_COOLDOWN_SECONDS + 5)
        retried = self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff())
        self.assertEqual(retried.status_code, 200, retried.text)
        self.assertEqual((retried.json()["status"], retried.json()["attempt"], retried.json()["trigger"]), ("Pending", 2, "manual retry"))
        self.assertEqual(len(self.callbacks()), 2)

    def test_retry_is_refused_while_a_call_is_active_or_after_success_or_beyond_the_limit(self):
        self.respond()
        self.assertEqual(self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff()).status_code, 409)
        callback_id, accepted, verified = None, None, None
        call = self.incoming()[0]
        accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone}).json()
        token = self.client.post(f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]), json={"patient_identifier": self.op_id}).json()["token"]
        self.client.post(f"/api/callbacks/{call['id']}/deliver", headers=self.bearer(token))
        self.client.post(f"/api/callbacks/{call['id']}/end", headers=self.bearer(token), json={"duration_seconds": 30})
        self.age_callback(call["id"], ended_at=60)
        done = self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff())
        self.assertEqual(done.status_code, 409)
        self.assertIn("already received", done.json()["detail"])

    def test_retry_is_limited_to_three_attempts_per_response(self):
        self.respond()
        for attempt in range(1, 4):
            ids = [row[0] for row in self.callbacks()]
            latest = ids[-1]
            self.age_callback(latest, created_at=0)
            with SessionLocal() as session:
                row = session.get(Callback, latest)
                row.status, row.ended_at = "No Answer", (datetime.now() - timedelta(seconds=60)).isoformat(timespec="seconds")
                session.commit()
            if attempt < 3:
                again = self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff())
                self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(len(self.callbacks()), 3)
        refused = self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff())
        self.assertEqual(refused.status_code, 409)
        self.assertIn("maximum", refused.json()["detail"].lower())

    def test_an_edited_response_after_a_completed_call_offers_a_retry_but_never_calls_automatically(self):
        callback_id, accepted, verified = self.verified_session()
        headers = self.bearer(verified["token"])
        self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=headers)
        self.client.post(f"/api/callbacks/{callback_id}/end", headers=headers, json={"duration_seconds": 30})
        self.age_callback(callback_id, ended_at=60)
        edited = self.respond("A different instruction after the call.")["callback"]
        self.assertEqual(len(self.callbacks()), 1, "no automatic second call")
        self.assertTrue(edited["response_changed"])
        self.assertTrue(edited["can_retry"])

    def test_only_clinical_staff_can_start_a_retry(self):
        self.respond()
        patient_token = jwt.encode({"sub": self.patient_id, "patient_id": self.patient_id, "name": "x", "role": "patient"}, SECRET, algorithm="HS256")
        self.assertEqual(self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.bearer(patient_token)).status_code, 403)
        self.assertEqual(self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry").status_code in (401, 403), True)

    # ---- history for the doctor ----

    def test_the_ticket_history_shows_status_verification_delivery_acknowledgement_and_transcript(self):
        callback_id, accepted, verified = self.verified_session()
        headers = self.bearer(verified["token"])
        self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=headers)
        self.client.post(f"/api/callbacks/{callback_id}/acknowledge", headers=headers)
        self.client.post(f"/api/callbacks/{callback_id}/end", headers=headers, json={"duration_seconds": 20})
        history = self.client.get(f"/api/tickets/{self.ticket_id}/callbacks", headers=self.staff()).json()
        record = history["callbacks"][0]
        self.assertEqual(record["status"], "Completed")
        self.assertEqual(record["verification_result"], "Verified")
        self.assertIsNotNone(record["delivered_at"])
        self.assertIsNotNone(record["acknowledged_at"])
        self.assertTrue(any("Your doctor says" in message["text"] for message in record["transcript"]))
        self.assertNotIn(self.phone, str(history))
        self.assertNotIn(self.op_id, str(history), "the Patient ID the caller entered is never stored in the history")


    # ---- one automatic retry after 30 minutes, then Not Answered + simulated SMS ----

    def test_an_unanswered_first_call_schedules_exactly_one_retry_thirty_minutes_later(self):
        first = self.first_call_unanswered()
        rows = self.rows()
        self.assertEqual([(row["attempt"], row["status"], row["trigger"]) for row in rows],
                         [(1, "No Answer", "response saved"), (2, "Scheduled", "automatic retry")])
        self.assertEqual(rows[1]["retry_of"], first)
        minutes = (datetime.fromisoformat(rows[1]["scheduled_for"]) - datetime.now()).total_seconds() / 60
        self.assertTrue(29.5 <= minutes <= 30.1, minutes)
        self.assertEqual(callback_service.auto_retry_delay(), timedelta(minutes=30))

    def test_the_retry_delay_can_be_shortened_for_demos(self):
        with patch.dict(os.environ, {"AIERA_CALLBACK_RETRY_MINUTES": "0.5"}):
            self.first_call_unanswered()
        seconds = (datetime.fromisoformat(self.rows()[1]["scheduled_for"]) - datetime.now()).total_seconds()
        self.assertTrue(20 <= seconds <= 31, seconds)

    def test_repeated_refreshes_polls_and_concurrent_reads_never_create_a_second_retry(self):
        from main import process_due_callbacks, schedule_automatic_retry
        self.first_call_unanswered()
        def poll(_):
            self.incoming()
            self.client.get(f"/api/tickets/{self.ticket_id}", headers=self.staff())
            self.client.get(f"/api/tickets/{self.ticket_id}/callbacks", headers=self.staff())
            return True
        with ThreadPoolExecutor(max_workers=6) as pool:
            self.assertTrue(all(pool.map(poll, range(12))))
        with SessionLocal() as session:
            process_due_callbacks(session)
            first = session.query(Callback).filter_by(ticket_id=self.ticket_id, attempt=1).one()
            ticket = session.get(Ticket, self.ticket_id)
            again = schedule_automatic_retry(first, ticket, session)
            session.commit()
            self.assertEqual(again.id, self.rows()[1]["id"])
        self.assertEqual(len(self.rows()), 2)

    def test_the_retry_waits_and_the_phone_shows_its_countdown_and_status(self):
        self.first_call_unanswered()
        data = self.client.get("/api/callbacks/incoming", params={"number": self.phone}).json()
        self.assertEqual(data["incoming"], [], "nothing rings before the retry is due")
        self.assertEqual(data["upcoming"]["status"], "Scheduled")
        self.assertEqual(data["upcoming"]["attempt"], 2)
        self.assertTrue(1700 <= data["upcoming"]["seconds_left"] <= 1800, data["upcoming"])
        self.assertIsNone(data["last"])
        blob = str(data)
        for secret in (SHORT_RESPONSE, "lotion", self.op_id, self.phone):
            self.assertNotIn(secret, blob)
        elsewhere = self.client.get("/api/callbacks/incoming", params={"number": "+91 91111 22222"}).json()
        self.assertEqual((elsewhere["incoming"], elsewhere["upcoming"]), ([], None))

    def test_the_background_job_starts_the_retry_when_it_is_due(self):
        from main import run_callback_scheduler_once
        self.first_call_unanswered()
        self.assertEqual(run_callback_scheduler_once(), 0, "not due yet")
        self.age_callback(self.rows()[1]["id"], scheduled_for=5)
        self.assertEqual(run_callback_scheduler_once(), 1)
        self.assertEqual(self.rows()[1]["status"], "Pending")
        self.assertEqual(run_callback_scheduler_once(), 0, "starting twice must not happen")
        ringing = self.incoming()
        self.assertEqual((len(ringing), ringing[0]["attempt"]), (1, 2))
        self.assertEqual(len(self.rows()), 2)

    def test_the_phone_poll_also_starts_a_due_retry_without_the_background_job(self):
        self.first_call_unanswered()
        self.age_callback(self.rows()[1]["id"], scheduled_for=5)
        ringing = self.incoming()
        self.assertEqual((len(ringing), ringing[0]["attempt"]), (1, 2))

    def test_an_answered_retry_completes_normally(self):
        self.first_call_unanswered()
        self.age_callback(self.rows()[1]["id"], scheduled_for=5)
        call = self.incoming()[0]
        accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone}).json()
        token = self.client.post(f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]), json={"patient_identifier": self.op_id}).json()["token"]
        self.client.post(f"/api/callbacks/{call['id']}/deliver", headers=self.bearer(token))
        ended = self.client.post(f"/api/callbacks/{call['id']}/end", headers=self.bearer(token), json={"duration_seconds": 40}).json()
        self.assertEqual(ended["status"], "Completed")
        self.assertIsNone(self.rows()[1]["sms_status"])
        self.assertEqual(len(self.rows()), 2)

    def test_a_second_unanswered_call_marks_the_callback_not_answered_and_opens_the_sms_option(self):
        first, retry = self.second_call_unanswered()
        rows = self.rows()
        self.assertEqual([(row["attempt"], row["status"]) for row in rows], [(1, "No Answer"), (2, "Not Answered")])
        self.assertEqual(rows[1]["sms_status"], "SMS notification pending")
        self.assertEqual(len(rows), 2, "no third call is scheduled")
        summary = self.summary()
        self.assertEqual((summary["status"], summary["sms_status"], summary["active"]), ("Not Answered", "SMS notification pending", False))
        data = self.client.get("/api/callbacks/incoming", params={"number": self.phone}).json()
        self.assertEqual((data["incoming"], data["upcoming"]), ([], None))
        self.assertEqual(data["last"]["status"], "Not Answered")
        self.assertEqual(data["last"]["sms_status"], "SMS notification pending")

    def test_a_retry_that_no_phone_picks_up_is_also_not_answered(self):
        self.first_call_unanswered()
        retry = self.rows()[1]["id"]
        self.age_callback(retry, scheduled_for=5)
        self.incoming()
        self.age_callback(retry, updated_at=callback_service.PENDING_SECONDS + 5, ringing_at=callback_service.RING_SECONDS + 5)
        self.client.get(f"/api/tickets/{self.ticket_id}/callbacks", headers=self.staff())
        self.assertEqual(self.rows()[1]["status"], "Not Answered")

    def test_requesting_the_sms_follow_up_records_demo_only_and_sends_nothing(self):
        self.second_call_unanswered()
        denied = self.client.post(f"/api/tickets/{self.ticket_id}/callback/sms", headers=self.bearer(jwt.encode({"sub": "p", "role": "patient", "patient_id": self.patient_id, "name": "x"}, SECRET, algorithm="HS256")))
        self.assertEqual(denied.status_code, 403)
        response = self.client.post(f"/api/tickets/{self.ticket_id}/callback/sms", headers=self.staff())
        self.assertEqual(response.status_code, 200, response.text)
        summary = response.json()
        self.assertEqual(summary["sms_status"], "SMS not sent \u2014 demo only")
        again = self.client.post(f"/api/tickets/{self.ticket_id}/callback/sms", headers=self.staff()).json()
        self.assertEqual(again["sms_updated_at"], summary["sms_updated_at"], "requesting twice changes nothing")
        history = self.client.get(f"/api/tickets/{self.ticket_id}/callbacks", headers=self.staff()).json()
        self.assertIn("Aiera Care: Hi Arshath", history["sms_preview"])
        for secret in (SHORT_RESPONSE, "lotion", self.op_id, "prescription"):
            self.assertNotIn(secret, history["sms_preview"])
        with SessionLocal() as session:
            events = [row.event for row in session.query(AgentLog).filter_by(conversation_id=self.conversation_id)]
        self.assertIn("SMS follow-up requested (simulated)", events)

    def test_the_sms_option_only_exists_after_both_calls_went_unanswered(self):
        self.assertEqual(self.client.post(f"/api/tickets/{self.ticket_id}/callback/sms", headers=self.staff()).status_code, 409)
        self.first_call_unanswered()
        self.assertEqual(self.client.post(f"/api/tickets/{self.ticket_id}/callback/sms", headers=self.staff()).status_code, 409)

    def test_a_declined_first_call_does_not_schedule_an_automatic_retry(self):
        self.respond()
        call = self.incoming()[0]
        self.client.post(f"/api/callbacks/{call['id']}/decline", json={"number": self.phone})
        self.assertEqual([row["status"] for row in self.rows()], ["Declined"])

    def test_an_unanswered_manual_retry_does_not_chain_further_automatic_retries(self):
        self.respond()
        call = self.incoming()[0]
        self.client.post(f"/api/callbacks/{call['id']}/decline", json={"number": self.phone})
        self.age_callback(call["id"], ended_at=callback_service.RETRY_COOLDOWN_SECONDS + 5)
        self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff())
        manual = self.incoming()[0]
        self.age_callback(manual["id"], ringing_at=callback_service.RING_SECONDS + 5)
        self.incoming()
        self.assertEqual([(row["status"], row["trigger"]) for row in self.rows()],
                         [("Declined", "response saved"), ("No Answer", "manual retry")])

    def test_editing_the_response_while_the_retry_is_scheduled_updates_the_text_without_a_new_call(self):
        self.first_call_unanswered()
        self.respond("Updated advice while the retry waits.")
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["response_text"], "Updated advice while the retry waits.")
        self.assertEqual(rows[1]["status"], "Scheduled")

    def test_call_now_starts_the_scheduled_retry_early_without_duplicating_it(self):
        self.first_call_unanswered()
        self.assertTrue(self.summary()["can_call_now"])
        started = self.client.post(f"/api/tickets/{self.ticket_id}/callback/call-now", headers=self.staff())
        self.assertEqual(started.status_code, 200, started.text)
        self.assertEqual(started.json()["status"], "Pending")
        self.assertEqual(self.client.post(f"/api/tickets/{self.ticket_id}/callback/call-now", headers=self.staff()).status_code, 409)
        self.assertEqual(self.incoming()[0]["attempt"], 2)
        self.assertEqual(len(self.rows()), 2)
        retry = self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff())
        self.assertEqual(retry.status_code, 409, "no manual retry while one is scheduled or in progress")

    def test_a_scheduled_retry_blocks_a_manual_retry_and_says_when_it_will_run(self):
        self.first_call_unanswered()
        refused = self.client.post(f"/api/tickets/{self.ticket_id}/callback/retry", headers=self.staff())
        self.assertEqual(refused.status_code, 409)
        self.assertIn("scheduled", refused.json()["detail"].lower())
        self.assertIn("scheduled for", self.summary()["retry_reason"])

    def test_both_attempts_are_recorded_with_timestamps_and_a_final_status(self):
        self.second_call_unanswered()
        history = self.client.get(f"/api/tickets/{self.ticket_id}/callbacks", headers=self.staff()).json()
        attempts = {row["attempt"]: row for row in history["callbacks"]}
        self.assertEqual(set(attempts), {1, 2})
        self.assertEqual((attempts[1]["status"], attempts[2]["status"]), ("No Answer", "Not Answered"))
        for row in attempts.values():
            self.assertTrue(row["created_at"] and row["ringing_at"] and row["ended_at"], row)
        self.assertEqual(attempts[2]["trigger"], "automatic retry")
        self.assertTrue(attempts[2]["scheduled_for"])
        with SessionLocal() as session:
            events = [row.event for row in session.query(AgentLog).filter_by(conversation_id=self.conversation_id)]
        for expected in ("Callback requested", "Callback ringing", "Callback no answer", "Callback retry scheduled",
                         "Callback retry started", "Callback not answered"):
            self.assertIn(expected, events)
        self.assertEqual(events.count("Callback retry scheduled"), 1)


    # ---- contextual understanding, complete prescriptions and a natural callback (realistic journey) ----

    def add_clinical_record(self):
        """The same shape as the simulated patient 1001: a consultation that says follow up after 5 days,
        cetirizine with every field, and calamine lotion with only application instructions."""
        with SessionLocal() as session:
            visit = Visit(
                patient_id=self.patient_id, op_id=self.op_id, date="2026-11-28", department="Doctor Consultation",
                doctor="Arshath", diagnosis="suspected contact dermatitis",
                summary="Itching and redness on right leg for 5 days. Follow up after 5 days if not improved.",
                reason="itching and redness on right leg for 5 days",
                clinical_notes="Symptoms worsen after applying lotion. Follow up after 5 days.",
                instructions="stop the suspected lotion and keep the area clean",
            )
            session.add(visit)
            session.flush()
            for name, dose, freq, dur, how in (
                ("cetirizine", "10 milligram tablet", "at night", "3 days", ""),
                ("calamine lotion", "", "", "", "for local application"),
            ):
                session.add(Prescription(
                    id=f"RX-{uuid.uuid4().hex[:10]}", patient_id=self.patient_id, op_id=self.op_id, consultation_id=visit.id,
                    medication=name, dosage=dose, frequency=freq, duration=dur, instructions=how, author="Arshath",
                    doctor_id=None, issued_at="2026-11-28T23:05:24", source="Doctor-approved consultation extraction",
                ))
            session.commit()

    def patient_voice_token(self):
        """A verified patient session token (the caller-number check is covered by test_caller_verification)."""
        token = jwt.encode(
            {"sub": self.patient_id, "patient_id": self.patient_id, "name": "Arshath Kumar", "role": "patient",
             "exp": datetime.utcnow() + timedelta(hours=1)}, SECRET, algorithm="HS256",
        )
        return token, None

    def ask(self, token, conversation_id, text):
        body = {"text": text, "consent": True}
        if conversation_id:
            body["conversation_id"] = conversation_id
        response = self.client.post("/api/patient/voice/session", headers=self.bearer(token), json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_how_long_will_the_doctor_take_is_not_answered_with_the_consultation_follow_up(self):
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        # The escalation from the setUp ticket lives on self.conversation_id, as it would after a confirmed request.
        result = self.ask(token, self.conversation_id, "Hopefully when will I get back from the doctor like how much time it will take?")
        reply = result["reply"].casefold()
        self.assertEqual(result["intent"], "response_timeline")
        self.assertNotIn("5 days", reply)
        self.assertNotIn("follow up", reply)
        self.assertNotIn(self.ticket_id.casefold(), reply, "the reference code is never read aloud")
        self.assertIn("can't give an exact time", reply)
        self.assertIn("awaiting doctor review", reply)
        self.assertNotIn("portal", reply)
        self.assertLessEqual(len(reply.split()), 30)
        self.assertIsNone(result.get("escalation_offer"))

    def test_the_same_words_with_no_pending_request_ask_a_short_clarifying_question(self):
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        # The setUp request is still open (and open requests count across calls), so resolve it first.
        with SessionLocal() as session:
            session.get(Ticket, self.ticket_id).status = "Resolved"
            session.commit()
        with patch.dict(os.environ, {"AIERA_LLM_INTENT": "on"}):
            result = self.ask(token, None, "When will I get back from the doctor, how much time will it take?")
        self.assertEqual(result["intent"], "ambiguous")
        self.assertIn("next consultation", result["reply"])
        self.assertNotIn("5 days", result["reply"])

    def test_a_real_follow_up_question_still_gets_the_consultation_answer(self):
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        result = self.ask(token, None, "When should I come back for the follow up?")
        self.assertEqual(result["intent"], "followup_question")
        self.assertIn("5 days", result["reply"])

    def test_the_prescription_answer_is_complete_and_exact_even_when_speech_recognition_garbles_a_word(self):
        self.add_clinical_record()
        token, conversation = self.patient_voice_token()
        for question in ("What medicine did the doctor prescribe?", "what medicines did the doctor perscribe", "What are my medications?"):
            with self.subTest(question=question):
                result = self.ask(token, conversation, question)
                reply = result["reply"].casefold()
                self.assertEqual(result["intent"], "prescription_list")
                for fact in ("cetirizine", "10 milligram tablet", "at night", "for 3 days", "calamine lotion", "for local application"):
                    self.assertIn(fact, reply)
                self.assertIn("with no dosage, frequency or duration recorded", reply)
                self.assertNotIn("no record", reply.casefold())

    def test_a_specific_medicine_question_gives_the_model_every_structured_field(self):
        self.add_clinical_record()
        token, conversation = self.patient_voice_token()
        with patch("main.groq_keys.complete", return_value=("It is 10 milligram at night for 3 days.", 1)) as complete, patch(
            "main.retrieve_patient_medical_knowledge", return_value=[],
        ):
            result = self.ask(token, conversation, "What is the dosage of cetrizine?")
        prompt = "\n".join(message["content"] for message in complete.call_args.args[0])
        self.assertIn("10 milligram tablet", prompt)
        self.assertIn('"frequency": "at night"', prompt)
        self.assertIn('"duration": "3 days"', prompt)
        self.assertEqual(result["provider"], "Groq")

    def test_after_the_id_matches_the_agent_asks_before_sharing_the_response(self):
        callback_id, accepted, verified = self.verified_session()
        self.assertIn("Arshath", verified["consent_prompt"])
        self.assertIn("Your doctor", verified["consent_prompt"])
        self.assertRegex(verified["consent_prompt"], r"\?$")
        self.assertFalse(verified["urgent"])
        self.assertNotIn(SHORT_RESPONSE, str(verified))
        self.assertEqual(len(accepted["greeting_parts"]), 2)
        self.assertLessEqual(len(" ".join(accepted["greeting_parts"]).split()), 26)
        with SessionLocal() as session:
            texts = [m.text for m in session.query(Message).filter_by(conversation_id=verified["conversation_id"]).order_by(Message.id)]
        self.assertEqual(texts[-1], verified["consent_prompt"])
        self.assertFalse(any(SHORT_RESPONSE in text for text in texts), "nothing is disclosed before the patient agrees")

    def test_the_callback_continues_the_original_call_so_follow_up_questions_keep_their_context(self):
        self.add_clinical_record()
        callback_id, _, verified = self.verified_session()
        token, callback_conversation = verified["token"], verified["conversation_id"]
        self.assertNotEqual(callback_conversation, self.conversation_id)
        self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=self.bearer(token))
        with patch("main.groq_keys.complete", return_value=("Please continue as your doctor said.", 1)) as complete:
            self.ask(token, callback_conversation, "Okay, what did the doctor say about my condition?")
        prompt = "\n".join(message["content"] for message in complete.call_args.args[0])
        self.assertIn("Earlier call - Patient", prompt)
        self.assertIn("Can I apply the lotion overnight?", prompt)
        self.assertIn("Doctor-reviewed note", prompt)
        self.assertIn("apply the lotion as instructed", prompt)

    def test_during_the_callback_a_medicine_question_is_answered_from_the_prescription_not_a_guess(self):
        self.add_clinical_record()
        _, _, verified = self.verified_session()
        result = self.ask(verified["token"], verified["conversation_id"], "What medicine did the doctor prescribe?")
        self.assertIn("cetirizine, 10 milligram tablet, at night, for 3 days", result["reply"].casefold())
        self.assertIn("calamine lotion, for local application", result["reply"].casefold())

    def test_a_model_interpreter_can_place_a_question_keywords_missed_and_must_be_confident(self):
        self.add_clinical_record()
        token, conversation = self.patient_voice_token()
        with patch.dict(os.environ, {"AIERA_LLM_INTENT": "on"}), patch(
            "main.interpret_voice_intent", return_value={"intent": "clarify", "clarification": "Do you mean your lotion or your tablet?"},
        ) as interpret:
            result = self.ask(token, conversation, "And the other one?")
        interpret.assert_called()
        self.assertEqual(result["reply"], "Do you mean your lotion or your tablet?")
        with patch.dict(os.environ, {"AIERA_LLM_INTENT": "on"}), patch("main.groq_keys.complete", return_value=('{"intent": "followup_question", "confidence": "low"}', 1)):
            from main import interpret_voice_intent
            self.assertIsNone(interpret_voice_intent("hmm okay then", [], {"escalations": []}))

    def test_the_message_portal_shows_the_doctors_response_to_a_phone_query(self):
        self.respond("Paracetamol is fine with the lotion, but please do not exceed the usual daily limit.")
        token, _ = self.patient_voice_token()
        listed = self.client.get("/api/patient/tickets", headers=self.bearer(token)).json()
        self.assertIn(self.ticket_id, [item["id"] for item in listed])
        detail = self.client.get(f"/api/patient/tickets/{self.ticket_id}", headers=self.bearer(token)).json()
        self.assertIn("Paracetamol is fine with the lotion", str(detail))

    def test_a_complete_patient_journey_question_escalation_review_callback_and_follow_up(self):
        self.add_clinical_record()
        token, conversation = self.patient_voice_token()
        self.ask(token, self.conversation_id, "How long will the doctor take to reply to my question?")
        ticket = self.respond("Paracetamol is fine with the lotion, but please do not exceed the usual daily limit.")
        self.assertEqual(ticket["callback"]["status"], "Pending")
        call = self.incoming()[0]
        self.assertEqual(call["caller"], "Aiera Care")
        accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone}).json()
        wrong = self.client.post(f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]), json={"patient_identifier": "WRONG"})
        self.assertEqual(wrong.status_code, 403)
        verified = self.client.post(f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]), json={"patient_identifier": self.op_id}).json()
        delivered = self.client.post(f"/api/callbacks/{call['id']}/deliver", headers=self.bearer(verified["token"])).json()
        self.assertEqual(delivered["spoken_text"], "Your doctor says: Paracetamol is fine with the lotion, but please do not exceed the usual daily limit.")
        followup = self.ask(verified["token"], verified["conversation_id"], "What medicine did the doctor prescribe?")
        self.assertIn("cetirizine", followup["reply"].casefold())
        ended = self.client.post(f"/api/callbacks/{call['id']}/end", headers=self.bearer(verified["token"]), json={"duration_seconds": 75}).json()
        self.assertEqual(ended["status"], "Completed")
        history = self.client.get(f"/api/tickets/{self.ticket_id}/callbacks", headers=self.staff()).json()
        transcript = " ".join(item["text"] for item in history["callbacks"][0]["transcript"])
        self.assertIn("cetirizine", transcript.casefold())
        self.assertRegex(transcript, r"(?:hear the response|read it out|what they said)")


    # ---- the conversation loop: one ticket, follow-ups understood from ticket state, no repeated confirmation ----

    def confirm_escalation(self, token, conversation_id, question, offer, text="Yes please"):
        response = self.client.post(
            "/api/patient/voice/escalations", headers=self.bearer(token),
            json={"conversation_id": conversation_id, "question": question, "confirmation_text": text, **offer},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def patient_tickets_in(self, conversation_id):
        with SessionLocal() as session:
            return [row.id for row in session.query(Ticket).filter_by(conversation_id=conversation_id)]

    def test_the_screenshot_conversation_creates_one_ticket_and_never_loops(self):
        """Medication question -> doctor offer -> confirm -> how long -> will the doctor call -> 'Yes, please send'."""
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        question = "Can I take paracetamol along with the lotion?"
        # Ticket creation stays deterministic while natural answers use the contextual answer model.
        with patch.dict(os.environ, {"AIERA_LLM_INTENT": "on"}):
            first = self.ask(token, None, question)
            conversation = first["conversation_id"]
            self.assertIsNotNone(first["escalation_offer"], "the doctor request is offered once")

            created = self.confirm_escalation(token, conversation, question, first["escalation_offer"])
            self.assertTrue(created["created"])
            ticket_id = created["ticket"]["id"]
            self.assertEqual(created["ticket"]["status"], "Open")

            timeline = self.ask(token, conversation, "How long will the doctor take to respond?")
            self.assertEqual(timeline["intent"], "response_timeline")
            self.assertNotIn(ticket_id, timeline["reply"], "the reference code is never read aloud")
            self.assertIn("open", timeline["reply"].casefold())
            self.assertIn("awaiting doctor review", timeline["reply"])
            self.assertIn("exact time", timeline["reply"])
            self.assertNotIn("5 days", timeline["reply"], "the follow-up visit is not the doctor's response time")
            self.assertIsNone(timeline.get("escalation_offer"))

            call = self.ask(token, conversation, "Will the doctor call me?")
            self.assertEqual(call["intent"], "callback_question")
            self.assertIn("call you back", call["reply"])
            self.assertNotIn(ticket_id, call["reply"], "the reference code is never read aloud")
            self.assertIsNone(call.get("escalation_offer"), "no second doctor request is offered")

            again = self.ask(token, conversation, "Yes, please send.")
            self.assertEqual(again["intent"], "confirmation")
            self.assertNotIn(ticket_id, again["reply"], "the reference code is never read aloud")
            self.assertIn("already with your care team", again["reply"])
            self.assertIsNone(again.get("escalation_offer"))

            both = self.ask(token, conversation, "Yes please send, and how long will it take?")
            self.assertEqual(both["intent"], "response_timeline")
            self.assertNotIn(ticket_id, both["reply"], "the reference code is never read aloud")

            status = self.ask(token, conversation, "Any update on my request?")
            self.assertEqual(status["intent"], "escalation_status")
            self.assertNotIn(ticket_id, status["reply"], "the reference code is never read aloud")

        # exactly one ticket, however many times the patient confirmed
        repeat = self.confirm_escalation(token, conversation, question, first["escalation_offer"], "Yes, please send")
        self.assertFalse(repeat["created"])
        self.assertEqual(repeat["ticket"]["id"], ticket_id)
        self.assertEqual(self.patient_tickets_in(conversation), [ticket_id])
        for reply in (timeline["reply"], call["reply"], again["reply"], both["reply"], status["reply"]):
            self.assertNotIn("TKT-", reply)
            self.assertNotIn("I don't see a question", reply)
            self.assertNotIn("send one", reply)
            self.assertLessEqual(len(reply.split()), 32, reply)

    def test_an_open_request_is_still_recognised_when_the_call_has_restarted(self):
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        # The setUp ticket belongs to an earlier conversation; this is a brand-new call.
        result = self.ask(token, None, "How long will it take?")
        self.assertEqual(result["intent"], "response_timeline")
        self.assertIn("awaiting doctor review", result["reply"])
        self.assertNotIn("No question has been sent", result["reply"])

    def test_with_no_request_at_all_the_agent_asks_what_to_send_instead_of_offering_to_send_one(self):
        with SessionLocal() as session:
            session.get(Ticket, self.ticket_id).status = "Closed"
            session.commit()
        token, _ = self.patient_voice_token()
        bare = self.ask(token, None, "Yes, please send.")
        self.assertEqual(bare["intent"], "confirmation")
        self.assertIn("What would you like to ask your doctor?", bare["reply"])
        self.assertIsNone(bare.get("escalation_offer"), "there is nothing pending to confirm")

    def test_when_the_doctor_has_replied_the_agent_reports_the_real_callback_state(self):
        token, _ = self.patient_voice_token()
        self.respond()   # the setUp ticket now has a doctor response and a callback is ringing
        reply = self.ask(token, None, "Will the doctor call me?")["reply"]
        self.assertNotIn(self.ticket_id, reply)
        self.assertIn("calling you now", reply)

    def test_a_configured_response_time_is_quoted_and_never_invented(self):
        token, _ = self.patient_voice_token()
        with patch.dict(os.environ, {"AIERA_ESCALATION_RESPONSE_TIME": "Requests are usually reviewed within one working day."}):
            configured = self.ask(token, None, "How long will the doctor take to respond?")["reply"]
        self.assertIn("usually reviewed within one working day", configured)
        self.assertIn("can't promise an exact time", configured)
        plain = self.ask(token, None, "How long will the doctor take to respond?")["reply"]
        self.assertNotRegex(plain, r"\d+ (?:hours?|days?|minutes?)")

    def test_a_medicine_duration_question_is_not_mistaken_for_a_ticket_question(self):
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        with patch("main.groq_keys.complete", return_value=("Take it at night for three days.", 1)):
            result = self.ask(token, None, "How many days should I take the cetirizine?")
        self.assertNotIn(result["intent"], ("response_timeline", "escalation_status", "callback_question", "confirmation"))


    # ---- conversation state: pending doctor request, pending clarification, no repeated questions ----

    def close_setup_ticket(self):
        with SessionLocal() as session:
            session.get(Ticket, self.ticket_id).status = "Closed"
            session.commit()

    def offer_question(self, token, text="Can I use a different brand of calamine lotion?"):
        """The model says the record does not cover it, so the agent offers to ask the doctor."""
        with patch(
            "main.groq_keys.complete",
            return_value=("The record only notes calamine lotion and does not specify a brand. [[ASK_CARE_TEAM]]", 1),
        ):
            result = self.ask(token, None, text)
        self.assertIsNotNone(result["escalation_offer"])
        return result

    def tickets_for(self, conversation_id):
        return self.patient_tickets_in(conversation_id)

    def test_screenshot_regression_yes_plus_a_question_creates_the_ticket_and_answers_it(self):
        """'Yeah, sure. And how much time will it take for him to respond?' after the doctor offer."""
        self.close_setup_ticket()
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        offered = self.offer_question(token)
        conversation = offered["conversation_id"]
        self.assertEqual(self.tickets_for(conversation), [])

        answer = self.ask(token, conversation, "Yeah, sure. And how much time will it take for him to respond?")
        self.assertIsNotNone(answer["ticket"], "the agreement creates the request from the pending question")
        ticket_id = answer["ticket"]["id"]
        self.assertEqual(answer["ticket"]["status"], "Open")
        self.assertEqual(answer["intent"], "response_timeline")
        self.assertNotIn("Do you mean", answer["reply"], "no clarification when the meaning is clear")
        self.assertIn("awaiting doctor review", answer["reply"])
        self.assertIn("exact time", answer["reply"])
        self.assertNotIn("TKT-", answer["reply"])
        self.assertEqual(self.tickets_for(conversation), [ticket_id])
        with SessionLocal() as session:
            ticket = session.get(Ticket, ticket_id)
            self.assertEqual(ticket.question, "Can I use a different brand of calamine lotion?")
            self.assertEqual(ticket.patient_id, self.patient_id)
            self.assertIsNotNone(ticket.consultation_id)

        # repeating the agreement never makes a second ticket
        for repeat in ("Yes, please send it.", "Yeah sure", "Yes please send"):
            again = self.ask(token, conversation, repeat)
            self.assertIsNone(again.get("escalation_offer"), repeat)
            self.assertNotIn("send one", again["reply"])
            self.assertNotIn("I don't see a question", again["reply"])
        self.assertEqual(self.tickets_for(conversation), [ticket_id])

    def test_a_bare_yes_after_the_offer_creates_the_ticket_and_returns_its_reference(self):
        self.close_setup_ticket()
        token, _ = self.patient_voice_token()
        offered = self.offer_question(token)
        conversation = offered["conversation_id"]
        answer = self.ask(token, conversation, "Yes, please send it.")
        self.assertEqual(answer["intent"], "confirmation")
        self.assertTrue(answer["ticket"]["id"].startswith("TKT-"), "the reference is returned (shown on screen, not read aloud)")
        self.assertRegex(answer["reply"], r"passed this to your doctor|raised this as a high-priority request")
        self.assertNotIn("TKT-", answer["reply"])
        self.assertEqual(self.tickets_for(conversation), [answer["ticket"]["id"]])
        # the explicit endpoint reuses the same request instead of creating another
        reused = self.confirm_escalation(token, conversation, "Can I use a different brand of calamine lotion?", offered["escalation_offer"], "Yes please")
        self.assertFalse(reused["created"])
        self.assertEqual(reused["ticket"]["id"], answer["ticket"]["id"])

    def test_a_clarification_is_asked_once_and_the_answer_is_accepted(self):
        self.close_setup_ticket()
        token, _ = self.patient_voice_token()
        with patch.dict(os.environ, {"AIERA_LLM_INTENT": "on"}):
            first = self.ask(token, None, "When will I get back from the doctor, how much time will it take?")
        self.assertEqual(first["intent"], "ambiguous")
        self.assertIn("next consultation", first["reply"])
        conversation = first["conversation_id"]
        answer = self.ask(token, conversation, "Yeah, how long will the doctor take to reply?")
        self.assertNotIn("next consultation", answer["reply"], "the same clarification is never repeated")
        self.assertEqual(answer["intent"], "response_timeline")
        self.assertIn("No question has been sent to your doctor yet", answer["reply"])

    def test_a_bare_yes_to_a_clarification_accepts_the_first_option_instead_of_asking_again(self):
        self.close_setup_ticket()
        token, _ = self.patient_voice_token()
        with patch.dict(os.environ, {"AIERA_LLM_INTENT": "on"}):
            first = self.ask(token, None, "When will I get back from the doctor, how much time will it take?")
            answer = self.ask(token, first["conversation_id"], "Yeah.")
        self.assertEqual(answer["intent"], "response_timeline")
        self.assertNotIn("Do you mean", answer["reply"])

    def test_the_consultation_answer_to_a_clarification_is_followed_too(self):
        self.close_setup_ticket()
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        with patch.dict(os.environ, {"AIERA_LLM_INTENT": "on"}):
            first = self.ask(token, None, "When will I get back from the doctor, how much time will it take?")
        answer = self.ask(token, first["conversation_id"], "I mean my next consultation.")
        self.assertEqual(answer["intent"], "followup_question")
        self.assertIn("5 days", answer["reply"])

    def test_explicit_reply_wording_is_never_treated_as_ambiguous(self):
        self.close_setup_ticket()
        token, _ = self.patient_voice_token()
        result = self.ask(token, None, "And how much time will it take for him to respond?")
        self.assertEqual(result["intent"], "response_timeline")
        self.assertNotIn("Do you mean", result["reply"])

    def test_while_the_doctor_request_is_pending_a_timing_question_does_not_claim_nothing_was_asked(self):
        self.close_setup_ticket()
        token, _ = self.patient_voice_token()
        offered = self.offer_question(token)
        result = self.ask(token, offered["conversation_id"], "How long will the doctor take to respond?")
        self.assertEqual(result["intent"], "response_timeline")
        self.assertIn("haven't sent it to your doctor yet", result["reply"])
        self.assertIn("Shall I send it now?", result["reply"])
        self.assertIsNone(result["ticket"], "asking about the timing is not an agreement")
        sent = self.ask(token, offered["conversation_id"], "Yes please")
        self.assertIsNotNone(sent["ticket"])

    def test_declining_clears_the_pending_request_and_a_later_yes_creates_nothing(self):
        self.close_setup_ticket()
        token, _ = self.patient_voice_token()
        offered = self.offer_question(token)
        conversation = offered["conversation_id"]
        declined = self.ask(token, conversation, "No thanks")
        self.assertIn("I haven't sent anything", declined["reply"])
        later = self.ask(token, conversation, "Yes please")
        self.assertIsNone(later["ticket"])
        self.assertEqual(self.tickets_for(conversation), [])

    def test_a_confirmation_after_a_medicine_was_discussed_is_still_deterministic(self):
        """'it' in 'send it' reuses the saved offer while the answer remains LLM-generated."""
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        first = self.offer_question(token)
        conversation = first["conversation_id"]
        self.ask(token, conversation, "Yeah, sure. And how much time will it take for him to respond?")
        again = self.ask(token, conversation, "Yes, please send it.")
        self.assertEqual(again["intent"], "confirmation")
        self.assertIn("already with your care team", again["reply"])

    def test_the_answer_prompt_never_grants_permission_the_record_does_not_state(self):
        import inspect
        import main
        source = inspect.getsource(main.generate_patient_voice_answer)
        self.assertIn("is never answered 'yes'", source)
        self.assertIn("Answer 'yes' only when the record itself says so", source)

    def test_a_long_rambling_question_about_buying_another_brand_is_not_answered_with_the_prescription_list(self):
        """The exact utterance from the failing screenshot (a messy transcript containing 'prescribed')."""
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        said = ("And when I'm singing with the medical regarding the brand mentioned by doctor, which is not available in the "
                "medical, they said they have another brand, but it's similar to the one which doctor has prescribed. Can I buy it or not?")
        with patch("main.groq_keys.complete", return_value=("The record doesn't cover buying a different brand. [[ASK_CARE_TEAM]]", 1)) as complete:
            result = self.ask(token, None, said)
        complete.assert_called_once()
        self.assertNotEqual(result["intent"], "prescription_list")
        self.assertNotEqual(result["intent"], "followup_question")
        self.assertNotIn("Your doctor prescribed", result["reply"])
        self.assertEqual(result["reply"], "The record doesn't cover buying a different brand.")
        self.assertIsNotNone(result["escalation_offer"], "the care team is offered instead of guessing")

    def test_a_doctor_request_the_patient_never_answers_expires(self):
        self.close_setup_ticket()
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        offered = self.offer_question(token)
        conversation = offered["conversation_id"]
        for _ in range(6):
            self.ask(token, conversation, "What medicine did the doctor prescribe?")
        stale = self.ask(token, conversation, "Yes please")
        self.assertIsNone(stale["ticket"], "an offer from many turns ago is not silently confirmed")
        self.assertEqual(self.tickets_for(conversation), [])


    # ---- spoken wording of the doctor's note; new symptoms; "when can I come" ----

    NOTE = "yes, they can buy any brand but check the lotion is same as the one i said"

    def deliver_note(self, rewrite):
        """Doctor saves a note, the patient accepts and verifies, and the agent delivers it."""
        with patch("main.condense_doctor_response", return_value=rewrite):
            self.respond(self.NOTE)
            call = self.incoming()[0]
            accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone}).json()
            token = self.client.post(
                f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]),
                json={"patient_identifier": self.op_id},
            ).json()["token"]
            return self.client.post(f"/api/callbacks/{call['id']}/deliver", headers=self.bearer(token)).json()

    def test_the_doctors_note_is_spoken_in_proper_sentences_not_copied_verbatim(self):
        proper = "Your doctor says you can buy any brand, but please make sure it's the same lotion as the one they prescribed."
        delivered = self.deliver_note(proper)
        self.assertEqual(delivered["spoken_text"], proper)
        self.assertEqual(delivered["full_text"], self.NOTE, "the exact note is kept in full for the record and the screen")
        self.assertTrue(delivered["was_shortened"])

    def test_a_rewrite_that_drops_a_warning_is_rejected_and_the_exact_note_is_read(self):
        self.respond  # noqa: B018 (documentation: the note below carries a warning)
        with patch("main.condense_doctor_response", return_value="Your doctor says you can apply the lotion twice a day."):
            self.respond("Apply the lotion twice a day but do not apply it on broken skin.")
            call = self.incoming()[0]
            accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone}).json()
            token = self.client.post(f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]), json={"patient_identifier": self.op_id}).json()["token"]
            delivered = self.client.post(f"/api/callbacks/{call['id']}/deliver", headers=self.bearer(token)).json()
        self.assertIn("do not apply it on broken skin", delivered["spoken_text"])
        self.assertFalse(delivered["was_shortened"])

    def test_a_note_in_the_wrong_voice_gets_the_doctor_attribution(self):
        delivered = self.deliver_note("You can buy any brand, but please check it is the same lotion.")
        self.assertTrue(delivered["spoken_text"].startswith("Your doctor says"))

    def test_a_new_symptom_is_raised_as_high_priority_and_the_patient_is_told_to_see_the_doctor(self):
        """'I'm also bleeding in my right leg a little' after a consultation that only noted redness and itching."""
        self.close_setup_ticket()
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        result = self.ask(token, None, "And I'm also bleeding in my right leg a little I want to do about that")
        self.assertEqual(result["intent"], "new_symptom")
        self.assertEqual(result["escalation_offer"]["priority"], "High")
        reply = result["reply"]
        self.assertIn("itching and redness on right leg", reply, "compared with the last consultation")
        self.assertIn("see your doctor soon", reply)
        self.assertIn("high-priority", reply)
        self.assertNotIn("I don't see that in your records", reply)
        self.assertLessEqual(len(reply.split()), 45)

    def test_agreeing_and_asking_when_to_come_creates_a_high_priority_ticket_and_says_to_come_right_away(self):
        """'Yes, please, and let me know when I can come.' must not answer with the 5-day follow-up advice."""
        self.close_setup_ticket()
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        offered = self.ask(token, None, "I'm also bleeding in my right leg a little, what should I do about it?")
        conversation = offered["conversation_id"]
        answer = self.ask(token, conversation, "Yes, please, and let me know when I can come.")
        self.assertIsNotNone(answer["ticket"])
        self.assertEqual(answer["ticket"]["priority"], "High", "bleeding is a high-priority concern")
        self.assertIn("high-priority", answer["reply"])
        self.assertIn("right away", answer["reply"])
        self.assertIn("front desk", answer["reply"])
        self.assertNotIn("5 days", answer["reply"])
        self.assertNotIn("follow up", answer["reply"])
        self.assertEqual(self.tickets_for(conversation), [answer["ticket"]["id"]])
        with SessionLocal() as session:
            ticket = session.get(Ticket, answer["ticket"]["id"])
            self.assertEqual(ticket.priority, "High")
            self.assertIn("bleeding", ticket.question)

    def test_when_can_i_come_without_urgency_points_to_the_front_desk_and_follow_up_still_uses_the_record(self):
        self.close_setup_ticket()
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        visit = self.ask(token, None, "When can I come to see the doctor?")
        self.assertEqual(visit["intent"], "visit_request")
        self.assertIn("front desk", visit["reply"])
        self.assertNotIn("right away", visit["reply"])
        follow = self.ask(token, None, "When should I come back for the follow up?")
        self.assertEqual(follow["intent"], "followup_question")
        self.assertIn("5 days", follow["reply"])

    def test_a_worsening_symptom_is_raised_as_medium_not_high(self):
        self.close_setup_ticket()
        token, _ = self.patient_voice_token()
        result = self.ask(token, None, "The itching is getting worse")
        self.assertEqual(result["intent"], "new_symptom")
        self.assertEqual(result["escalation_offer"]["priority"], "Medium")

    def test_a_general_health_question_about_bleeding_is_not_a_personal_symptom_report(self):
        self.close_setup_ticket()
        token, _ = self.patient_voice_token()
        result = self.ask(token, None, "What causes bleeding in the skin?")
        self.assertNotEqual(result["intent"], "new_symptom")


    # ================= scenario-based behaviour: the response changes with the actual situation =================

    def set_priority(self, priority):
        with SessionLocal() as session:
            session.get(Ticket, self.ticket_id).priority = priority
            session.commit()

    def answer_and_verify(self, note):
        """Doctor saves the note, the patient answers the call and confirms the Patient ID."""
        self.respond(note)
        call = self.incoming()[0]
        accepted = self.client.post(f"/api/callbacks/{call['id']}/accept", json={"number": self.phone}).json()
        verified = self.client.post(
            f"/api/callbacks/{call['id']}/verify", headers=self.bearer(accepted["call_token"]), json={"patient_identifier": self.op_id},
        ).json()
        return call["id"], accepted, verified

    def stored_texts(self, conversation_id):
        with SessionLocal() as session:
            return [row.text for row in session.query(Message).filter_by(conversation_id=conversation_id).order_by(Message.id)]

    def test_scenario_routine_prescription_clarification(self):
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        with patch("main.groq_keys.complete", return_value=("It's the 10 mg tablet at night.", 1)) as complete, patch(
            "main.retrieve_patient_medical_knowledge", return_value=[],
        ):
            result = self.ask(token, None, "What is the dosage of cetirizine?")
        prompt = "\n".join(message["content"] for message in complete.call_args.args[0])
        self.assertIn("10 milligram tablet", prompt)
        self.assertEqual(result["tone"], "calm")
        self.assertIsNone(result["escalation_offer"])

    def test_scenario_medium_priority_response_asks_permission_first_and_discloses_nothing(self):
        self.set_priority("Medium")
        _, accepted, verified = self.answer_and_verify("Continue the lotion as prescribed and review in a week.")
        self.assertEqual((accepted["severity"], accepted["tone"]), ("medium", "calm"))
        self.assertFalse(verified["urgent"])
        self.assertEqual(verified["tone"], "calm")
        self.assertRegex(verified["consent_prompt"], r"\?$")
        self.assertNotIn("lotion", str(verified))
        self.assertNotIn("delivered", verified)

    def test_scenario_high_priority_visit_is_delivered_immediately_with_no_permission_question(self):
        self.set_priority("High")
        note = "Please come to the hospital immediately so I can examine the bleeding."
        composed = {"spoken": "Arshath, your doctor has reviewed your concern and asks you to come to the hospital immediately for an examination of the bleeding.",
                    "closing": "Please come as soon as you can.", "rewritten": True}
        with patch("main.compose_urgent_delivery", return_value=composed):
            callback_id, accepted, verified = self.answer_and_verify(note)
        self.assertEqual((accepted["severity"], accepted["tone"]), ("high", "urgent"))
        self.assertTrue(verified["urgent"])
        self.assertEqual(verified["tone"], "urgent")
        self.assertNotIn("consent_prompt", verified, "no permission question before urgent advice")
        self.assertEqual(verified["delivered"]["spoken_text"], composed["spoken"])
        self.assertEqual(verified["delivered"]["full_text"], note)
        for pleasantry in ("Would you like", "Thank you", "any other questions"):
            self.assertNotIn(pleasantry, composed["spoken"] + verified["delivered"]["closing"])
        texts = self.stored_texts(verified["conversation_id"])
        self.assertIn(composed["spoken"], texts)
        with SessionLocal() as session:
            self.assertIsNotNone(session.get(Callback, callback_id).delivered_at)
        self.assertNotIn(note, str(accepted), "the urgent message itself is still never spoken before verification")

    def test_scenario_critical_case_uses_the_most_serious_wording_and_exact_words_if_the_model_is_unavailable(self):
        self.set_priority("Critical")
        note = "Go to the emergency department now. Do not drive yourself."
        callback_id, accepted, verified = self.answer_and_verify(note)   # the model is switched off in tests -> exact words
        self.assertEqual((accepted["severity"], accepted["tone"]), ("critical", "urgent"))
        self.assertIn("urgent", " ".join(accepted["greeting_parts"]).casefold())
        spoken = verified["delivered"]["spoken_text"]
        self.assertIn("This is urgent.", spoken)
        self.assertIn("Go to the emergency department now. Do not drive yourself.", spoken, "the doctor's exact instructions, unchanged")
        self.assertNotIn("Would you like", spoken)

    def test_the_severity_comes_from_the_doctors_own_words_even_if_the_ticket_priority_is_low(self):
        self.set_priority("Low")
        _, accepted, verified = self.answer_and_verify("Please come in immediately, the bleeding needs to be seen.")
        self.assertEqual(accepted["severity"], "high")
        self.assertTrue(verified["urgent"])

    def test_the_urgent_wording_is_checked_against_the_note_and_never_adds_or_drops_a_fact(self):
        import types
        import main
        note = "Come to the hospital within 2 hours and do not eat anything."
        def fake(reply):
            return types.SimpleNamespace(configured=True, complete=lambda *a, **k: (reply, 1))
        with patch.dict(os.environ, {"AIERA_LLM_INTENT": "on"}):
            good = '{"spoken": "Arshath, your doctor says to come to the hospital within 2 hours, and not to eat anything.", "closing": ""}'
            with patch("main.groq_keys", fake(good)):
                accepted = main.compose_urgent_delivery("Arshath Kumar", "high", note)
            self.assertTrue(accepted["rewritten"])
            for bad in (
                '{"spoken": "Arshath, your doctor says to come to the hospital within 3 hours, and not to eat anything.", "closing": ""}',
                '{"spoken": "Arshath, your doctor says to come to the hospital within 2 hours.", "closing": ""}',
                '{"spoken": "Arshath, come to the hospital within 2 hours, and not to eat anything", "closing": ""}',
                '{"spoken": "Arshath, come to the hospital within 2 hours and do not eat. It may be a serious infection.", "closing": "Call us in 5 minutes."}',
            ):
                with patch("main.groq_keys", fake(bad)):
                    rejected = main.compose_urgent_delivery("Arshath Kumar", "high", note)
                self.assertFalse(rejected["rewritten"], bad)
                self.assertIn(note, rejected["spoken"], "falls back to the doctor's exact words")

    def test_scenario_a_question_after_hearing_the_response_is_answered_from_the_record_and_the_closing_is_not_fixed(self):
        self.add_clinical_record()
        callback_id, accepted, verified = self.answer_and_verify("Paracetamol is fine with the lotion, but please do not exceed the usual daily limit.")
        delivered = self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=self.bearer(verified["token"])).json()
        self.assertIn(delivered["closing"], callback_service.CLOSINGS)
        follow = self.ask(verified["token"], verified["conversation_id"], "What medicine did the doctor prescribe?")
        self.assertIn("cetirizine", follow["reply"].casefold())
        self.assertEqual(follow["tone"], "calm")

    def test_scenario_a_confused_patient_gets_the_same_facts_in_different_words(self):
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        with patch("main.groq_keys.complete", return_value=("In simple terms, the record doesn't say.", 1)) as complete:
            result = self.ask(token, None, "I don't understand what you mean")
        self.assertEqual(result["intent"], "repeat_request")
        self.assertIn("different, simpler words", "\n".join(message["content"] for message in complete.call_args.args[0]))

    def test_scenario_asking_the_same_question_again_changes_the_answer_instead_of_repeating_it(self):
        token, _ = self.patient_voice_token()
        first = self.ask(token, None, "How long will the doctor take to respond?")
        second = self.ask(token, None, "How long will the doctor take to respond?")
        # a new call has no history, so ask twice in one conversation
        conversation = first["conversation_id"]
        again = self.ask(token, conversation, "How long will the doctor take to respond?")
        self.assertNotEqual(first["reply"], again["reply"], "the repeat gets a shorter, different answer")
        self.assertIn("still", again["reply"])
        self.assertLessEqual(len(again["reply"].split()), len(first["reply"].split()) + 4)

    def test_scenario_the_record_does_not_contain_the_requested_information(self):
        token, _ = self.patient_voice_token()
        result = self.ask(token, None, "What did the doctor say about my allergies?")
        self.assertIn("I don't see that in your records", result["reply"])
        self.assertIsNotNone(result["escalation_offer"], "the care team is offered instead of guessing")

    def test_scenario_an_unanswered_urgent_callback_is_retried_once_then_marked_not_answered(self):
        self.set_priority("High")
        self.respond("Please come to the hospital immediately.")
        call = self.incoming()[0]
        self.age_callback(call["id"], ringing_at=callback_service.RING_SECONDS + 5)
        self.incoming()
        self.assertEqual([row["status"] for row in self.rows()], ["No Answer", "Scheduled"])
        self.age_callback(self.rows()[1]["id"], scheduled_for=5)
        retry = self.incoming()[0]
        self.age_callback(retry["id"], ringing_at=callback_service.RING_SECONDS + 5)
        self.incoming()
        self.assertEqual([row["status"] for row in self.rows()], ["No Answer", "Not Answered"])
        self.assertEqual(self.rows()[1]["sms_status"], "SMS notification pending")
        self.assertEqual(self.rows()[1]["severity"], "high")

    def test_scenario_a_note_with_a_specific_medication_keeps_every_dose_and_warning(self):
        note = "Take cetirizine 10 mg once at night for 3 days and apply calamine lotion twice daily. Do not apply it on broken skin."
        rewrite = ("Your doctor says to take cetirizine 10 mg once at night for 3 days, and apply calamine lotion twice daily, "
                   "but not on broken skin.")
        with patch("main.condense_doctor_response", return_value=rewrite):
            callback_id, accepted, verified = self.answer_and_verify(note)
            delivered = self.client.post(f"/api/callbacks/{callback_id}/deliver", headers=self.bearer(verified["token"])).json()
        self.assertEqual(delivered["spoken_text"], rewrite)
        for fact in ("10 mg", "3 days", "twice daily", "not on broken skin"):
            self.assertIn(fact, delivered["spoken_text"])
        self.assertEqual(delivered["full_text"], note)
        # a rewrite that changes the dose is rejected by the shared check, and the exact note is kept
        spoken, rewritten = callback_service.summarize_for_speech(note, lambda text: "Your doctor says to take cetirizine 20 mg once at night for 3 days.")
        self.assertEqual((spoken, rewritten), (note, False))

    def test_wording_varies_with_the_situation_and_between_calls(self):
        greetings = {tuple(callback_service.greeting_parts("Arshath", "medium", f"CB-{i}")) for i in range(30)}
        self.assertGreater(len(greetings), 1, "routine greetings are not one fixed sentence")
        urgent = {tuple(callback_service.greeting_parts("Arshath", "high", f"CB-{i}")) for i in range(30)}
        critical = {tuple(callback_service.greeting_parts("Arshath", "critical", f"CB-{i}")) for i in range(30)}
        self.assertFalse(urgent & greetings and urgent <= greetings, "urgent calls do not use the routine greeting")
        self.assertTrue(all("urgent" in " ".join(parts).casefold() for parts in critical))
        self.assertGreater(len({callback_service.consent_prompt("Arshath", f"CB-{i}") for i in range(30)}), 1)
        self.assertGreater(len({callback_service.closing_line(f"CB-{i}") for i in range(30)}), 1)

    def test_a_high_priority_symptom_reply_is_spoken_urgently_and_a_routine_one_calmly(self):
        self.close_setup_ticket()
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        urgent = self.ask(token, None, "I'm also bleeding in my right leg a little, what should I do?")
        self.assertEqual(urgent["tone"], "urgent")
        calm = self.ask(token, None, "What medicine did the doctor prescribe?")
        self.assertEqual(calm["tone"], "calm")

    def test_the_voice_style_changes_only_the_pace_not_the_words(self):
        import main
        self.assertLess(main.VOICE_SPEED["urgent"], main.VOICE_SPEED["calm"])
        request = main.LocalTtsRequest(text="Please come in now.", style="urgent")
        self.assertEqual(request.text, "Please come in now.")

    def test_the_agent_log_shows_each_specialist_agent_contributing(self):
        self.close_setup_ticket()
        self.add_clinical_record()
        token, _ = self.patient_voice_token()
        first = self.ask(token, None, "I'm also bleeding in my right leg a little, what should I do?")
        conversation = first["conversation_id"]
        self.ask(token, conversation, "Yes please, and when should I come back for the follow up?")
        self.ask(token, conversation, "What medicine did the doctor prescribe?")
        with SessionLocal() as session:
            agents = {row.agent for row in session.query(AgentLog).filter_by(conversation_id=conversation)}
        for agent in ("Safety and Triage", "Doctor Coordination", "Medical Record Retrieval"):
            self.assertIn(agent, agents)


class CallbackServiceTests(unittest.TestCase):
    def test_closing_phrases_end_the_call_but_real_questions_do_not(self):
        for phrase in ("No", "no thanks", "That's all", "Thank you", "nothing else", "I'm good", "No, that's all doctor"):
            self.assertTrue(callback_service.closing_intent(phrase), phrase)
        for phrase in ("Can I take paracetamol with it", "When should I come back", "no I have another question", "yes"):
            self.assertFalse(callback_service.closing_intent(phrase), phrase)

    def test_a_shortened_note_may_not_drop_a_warning_word_or_a_number(self):
        long_text = ("Apply the lotion twice a day for 10 days after washing the area. Do not apply it on broken skin. "
                     "If the redness spreads or you develop a fever, contact the hospital the same day and do not wait.")
        self.assertGreater(len(long_text), callback_service.SPOKEN_SUMMARY_THRESHOLD)
        dropped_warning, _ = callback_service.summarize_for_speech(long_text, lambda text: "Apply the lotion twice a day for 10 days and contact us if it spreads.")
        self.assertNotEqual(dropped_warning, "Apply the lotion twice a day for 10 days and contact us if it spreads.")
        dropped_number, _ = callback_service.summarize_for_speech(long_text, lambda text: "Apply the lotion twice a day, not on broken skin, and call if it spreads or you get a fever.")
        self.assertNotIn("twice a day, not on broken skin", dropped_number)
        faithful = "Apply it twice a day for 10 days, not on broken skin; if redness spreads or you get a fever, do not wait to contact the hospital."
        kept, shortened = callback_service.summarize_for_speech(long_text, lambda text: faithful)
        self.assertEqual((kept, shortened), (faithful, True))

    def test_response_hash_ignores_case_and_spacing_only(self):
        self.assertEqual(callback_service.response_hash("Apply  it."), callback_service.response_hash("apply it."))
        self.assertNotEqual(callback_service.response_hash("Apply it."), callback_service.response_hash("Apply it twice."))

    def test_greeting_names_the_patient_and_never_contains_the_response(self):
        for severity in callback_service.SEVERITIES:
            parts = callback_service.greeting_parts("Arshath Kumar", severity, "CB-1")
            self.assertIn("Arshath", parts[0])
            self.assertNotIn("Kumar", " ".join(parts))
            self.assertTrue(set(parts) <= callback_service.all_greeting_lines("Arshath Kumar"))
        self.assertIn("there", callback_service.greeting_parts("", "medium", "x")[0])


if __name__ == "__main__":
    unittest.main()
