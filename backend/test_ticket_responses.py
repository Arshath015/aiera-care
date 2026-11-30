import os
import tempfile
import unittest
import uuid

from fastapi.testclient import TestClient

_test_database = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
# These suites exercise the post-verification flow; the registered-number check has its own tests.
os.environ["AIERA_REQUIRE_REGISTERED_CALLER"] = "false"
os.environ["AIERA_LLM_INTENT"] = "off"  # tests never call a live language model
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(_test_database.name, "responses.db").replace("\\", "/"))

from jose import jwt  # noqa: E402

from main import (  # noqa: E402
    Base,
    Conversation,
    Message,
    Patient,
    SessionLocal,
    engine,
    Ticket,
    app,
    ensure_schema,
)

STATUSES = ["Open", "Assigned", "In Review", "Awaiting Patient", "Resolved", "Closed", "Reopened"]
SECRET = os.getenv("AIERA_SECRET", "local-development-secret")


class DoctorResponseWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # When another test module in the same run has already cleaned up its temporary database
        # directory, recreate the schema so these tests are independent of run order.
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
        suffix = uuid.uuid4().hex[:8].upper()
        self.patient_id = f"RESP-{suffix}"
        self.op_id = f"OP-RESP-{suffix}"
        self.conversation_id = f"CONV-{suffix}"
        self.ticket_id = f"TKT-{suffix}"
        with SessionLocal() as session:
            session.add(Patient(
                id=self.patient_id, op_id=self.op_id, name="Response Patient", age=40,
                date_of_birth="1986-01-01", address="", gender="Not specified", phone="",
                language="English", registered="2026-01-01", status="Active", allergies="",
                latest_visit="Not recorded",
            ))
            session.add(Conversation(
                id=self.conversation_id, patient_id=self.patient_id, op_id=self.op_id,
                channel="Patient phone call", language="English", start_time="2026-11-28 10:00",
                duration="00:40", status="Escalated", agent="Doctor Coordination", escalation="Open",
            ))
            session.flush()
            session.add(Message(
                conversation_id=self.conversation_id, speaker="Patient",
                text="Can I apply the lotion overnight?", timestamp="10:00:00",
            ))
            session.add(Ticket(
                id=self.ticket_id, patient_id=self.patient_id, op_id=self.op_id,
                question="Can I apply the lotion overnight?", conversation_id=self.conversation_id,
                reason="Prescription does not specify requested use", priority="Medium",
                department="OP Clinical Team", assignee=None, created="2026-11-28 10:01",
                status="Open", doctor_response=None, source="PHONE CALL", ai_summary=None,
            ))
            session.commit()

    def staff(self, role="doctor"):
        token = jwt.encode({"sub": "doctor", "name": "Dr Arshath", "role": role}, SECRET, algorithm="HS256")
        return {"Authorization": f"Bearer {token}"}

    def patient(self):
        token = jwt.encode(
            {"sub": self.patient_id, "name": "Response Patient", "role": "patient", "patient_id": self.patient_id},
            SECRET, algorithm="HS256",
        )
        return {"Authorization": f"Bearer {token}"}

    def ticket(self):
        return self.client.get(f"/api/tickets/{self.ticket_id}", headers=self.staff()).json()["ticket"]

    def conversation_status(self):
        with SessionLocal() as session:
            conversation = session.get(Conversation, self.conversation_id)
            return conversation.status, conversation.escalation

    def verify_by_phone(self):
        response = self.client.post(
            "/api/patient/verify", json={"patient_identifier": self.patient_id, "consent": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    # ---- status lifecycle ----

    def test_every_ticket_status_can_be_set_inline_and_persists(self):
        for status in STATUSES:
            with self.subTest(status=status):
                response = self.client.patch(
                    f"/api/tickets/{self.ticket_id}", headers=self.staff(), json={"status": status},
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["status"], status)
                self.assertEqual(self.ticket()["status"], status)

    def test_invalid_status_is_rejected(self):
        response = self.client.patch(
            f"/api/tickets/{self.ticket_id}", headers=self.staff(), json={"status": "Done"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.ticket()["status"], "Open")

    def test_nurse_can_change_status_but_patient_cannot(self):
        nurse = self.client.patch(
            f"/api/tickets/{self.ticket_id}", headers=self.staff("nurse"), json={"status": "In Review"},
        )
        self.assertEqual(nurse.status_code, 200, nurse.text)
        patient = self.client.patch(
            f"/api/tickets/{self.ticket_id}", headers=self.patient(), json={"status": "Resolved"},
        )
        self.assertEqual(patient.status_code, 403)
        self.assertEqual(self.ticket()["status"], "In Review")

    def test_resolving_and_reopening_a_phone_ticket_updates_its_call_conversation(self):
        self.client.patch(f"/api/tickets/{self.ticket_id}", headers=self.staff(), json={"status": "Resolved"})
        self.assertEqual(self.conversation_status(), ("Resolved", "None"))
        self.client.patch(f"/api/tickets/{self.ticket_id}", headers=self.staff(), json={"status": "Reopened"})
        self.assertEqual(self.conversation_status()[0], "Escalated")

    # ---- doctor response ----

    def test_doctor_response_is_linked_to_ticket_and_call_without_altering_the_transcript(self):
        response = self.client.post(
            f"/api/tickets/{self.ticket_id}/messages", headers=self.staff(),
            json={"text": "You may apply the lotion as instructed on your prescription."},
        )
        self.assertEqual(response.status_code, 200, response.text)
        ticket = response.json()["ticket"]
        self.assertEqual(ticket["status"], "Awaiting Patient")
        self.assertEqual(ticket["response_by"], "Dr Arshath")
        self.assertEqual(ticket["response_state"], "pending")
        self.assertEqual(ticket["conversation_id"], self.conversation_id)
        detail = self.client.get(f"/api/tickets/{self.ticket_id}", headers=self.staff()).json()
        self.assertEqual(len(detail["messages"]), 1, "the original call transcript must not change")

    def test_send_and_resolve_marks_the_ticket_resolved_but_still_deliverable(self):
        response = self.client.post(
            f"/api/tickets/{self.ticket_id}/messages", headers=self.staff(),
            json={"text": "Please continue as prescribed.", "resolve": True},
        )
        self.assertEqual(response.json()["ticket"]["status"], "Resolved")
        self.assertEqual(response.json()["ticket"]["response_state"], "pending")
        self.assertEqual(self.conversation_status(), ("Resolved", "None"))
        greeting = self.verify_by_phone()
        self.assertEqual(len(greeting["care_team_updates"]), 1)

    # ---- delivery to the patient ----

    def respond(self, text="You may apply the lotion as instructed on your prescription."):
        self.client.post(f"/api/tickets/{self.ticket_id}/messages", headers=self.staff(), json={"text": text})

    def test_next_verified_call_announces_the_response_naturally_and_only_twice(self):
        self.respond()
        first = self.verify_by_phone()
        self.assertEqual(
            first["greeting"],
            "Welcome, Response Patient. Your doctor has responded to your previous question. "
            "Would you like me to read the response?",
        )
        update = first["care_team_updates"][0]
        self.assertEqual(update["ticket_id"], self.ticket_id)
        self.assertEqual(update["responded_by"], "Dr Arshath")
        self.assertEqual(self.ticket()["response_state"], "announced")

        second = self.verify_by_phone()
        self.assertEqual(len(second["care_team_updates"]), 1)
        third = self.verify_by_phone()
        self.assertEqual(third["care_team_updates"], [], "a response is announced at most twice")
        self.assertEqual(third["greeting"], "Welcome, Response Patient. How can I help?")

    def test_two_pending_responses_are_announced_together_in_plural_wording(self):
        self.respond()
        second_ticket = f"{self.ticket_id}-B"
        with SessionLocal() as session:
            session.add(Ticket(
                id=second_ticket, patient_id=self.patient_id, op_id=self.op_id,
                question="When should I come back?", conversation_id=self.conversation_id,
                reason="Follow-up timing", priority="Low", department="OP Clinical Team",
                created="2026-11-28 10:05", status="Open", source="PHONE CALL",
            ))
            session.commit()
        self.client.post(f"/api/tickets/{second_ticket}/messages", headers=self.staff(), json={"text": "Come back in a week."})
        greeting = self.verify_by_phone()
        self.assertEqual(
            greeting["greeting"],
            "Welcome, Response Patient. Your doctor has responded to 2 of your previous questions. "
            "Would you like me to read them?",
        )
        self.assertEqual(len(greeting["care_team_updates"]), 2)

    def test_reading_the_response_by_voice_marks_it_delivered_and_resolves_the_phone_ticket(self):
        self.respond()
        self.verify_by_phone()
        delivered = self.client.post(
            f"/api/patient/voice/responses/{self.ticket_id}/deliver", headers=self.patient(),
        )
        self.assertEqual(delivered.status_code, 200, delivered.text)
        body = delivered.json()
        self.assertIn("apply the lotion", body["response"])
        self.assertEqual(body["ticket"]["response_state"], "delivered")
        self.assertEqual(body["ticket"]["response_delivered_via"], "phone call")
        self.assertEqual(body["ticket"]["status"], "Resolved")
        self.assertEqual(self.conversation_status(), ("Resolved", "None"))
        again = self.verify_by_phone()
        self.assertEqual(again["care_team_updates"], [], "a delivered response is never announced again")

    def test_portal_view_acknowledges_the_response_and_shows_question_and_answer(self):
        self.respond()
        detail = self.client.get(f"/api/patient/tickets/{self.ticket_id}", headers=self.patient()).json()
        self.assertEqual([message["speaker"] for message in detail["messages"]], ["Patient", "Dr Arshath"])
        self.assertEqual(detail["ticket"]["response_state"], "pending")
        acknowledged = self.client.post(
            f"/api/patient/tickets/{self.ticket_id}/acknowledge", headers=self.patient(),
        ).json()
        self.assertTrue(acknowledged["delivered"])
        self.assertEqual(acknowledged["ticket"]["response_delivered_via"], "patient portal")
        self.assertEqual(self.verify_by_phone()["care_team_updates"], [])
        repeat = self.client.post(
            f"/api/patient/tickets/{self.ticket_id}/acknowledge", headers=self.patient(),
        ).json()
        self.assertFalse(repeat["delivered"], "acknowledging twice must not re-record delivery")

    def test_chat_verification_does_not_count_as_a_voice_announcement(self):
        self.respond()
        response = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.patient_id, "consent": True, "channel": "chat"},
        )
        self.assertEqual(response.json()["care_team_updates"], [])
        self.assertEqual(self.ticket()["response_state"], "pending")

    def test_a_new_response_after_delivery_is_announced_again(self):
        self.respond("First answer.")
        self.client.post(f"/api/patient/voice/responses/{self.ticket_id}/deliver", headers=self.patient())
        self.respond("Updated answer.")
        update = self.verify_by_phone()["care_team_updates"][0]
        self.assertEqual(update["response"], "Updated answer.")

    def test_a_patient_cannot_read_another_patients_response(self):
        self.respond()
        other = jwt.encode(
            {"sub": "other", "name": "Other", "role": "patient", "patient_id": "SOMEONE-ELSE"}, SECRET, algorithm="HS256",
        )
        response = self.client.post(
            f"/api/patient/voice/responses/{self.ticket_id}/deliver", headers={"Authorization": f"Bearer {other}"},
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.ticket()["response_state"], "pending")


if __name__ == "__main__":
    unittest.main()
