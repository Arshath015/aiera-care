import os
import tempfile
import unittest
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

_test_database = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(_test_database.name, "caller.db").replace("\\", "/"))

from jose import jwt  # noqa: E402

import caller_numbers  # noqa: E402
from main import (  # noqa: E402
    AgentLog,
    AuditLog,
    Base,
    Conversation,
    Patient,
    SECRET,
    SessionLocal,
    _caller_failures,
    apply_demo_caller_numbers,
    app,
    engine,
    ensure_schema,
)

REGISTERED = caller_numbers.DEMO_CALLER_NUMBERS[0]["number"]
UNREGISTERED_A = caller_numbers.DEMO_CALLER_NUMBERS[1]["number"]
UNREGISTERED_B = caller_numbers.DEMO_CALLER_NUMBERS[2]["number"]


def make_patient(session, patient_id, op_id, name, phone):
    session.add(Patient(
        id=patient_id, op_id=op_id, name=name, age=30, date_of_birth="1995-01-01", address="",
        gender="Not specified", phone=phone, language="English", registered="2026-01-01",
        status="Active", allergies="", latest_visit="Not recorded",
    ))


class RegisteredCallerVerificationTests(unittest.TestCase):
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
        self.env = patch.dict(os.environ, {"AIERA_REQUIRE_REGISTERED_CALLER": "true"})
        self.env.start()
        _caller_failures.clear()
        suffix = uuid.uuid4().hex[:6].upper()
        # A per-test "registered" mobile so earlier tests' patients can never share it.
        self.registered_number = f"+91 9{int(suffix, 16) % 10**9:09d}"
        self.owner_id = f"OWN-{suffix}"
        self.owner_op = f"OP-OWN-{suffix}"
        self.other_id = f"OTH-{suffix}"
        self.other_op = f"OP-OTH-{suffix}"
        with SessionLocal() as session:
            make_patient(session, self.owner_id, self.owner_op, "Caller Owner", self.registered_number)
            make_patient(session, self.other_id, self.other_op, "Someone Else", "+91 91111 11111")
            session.commit()

    def tearDown(self):
        self.env.stop()

    # ---- helpers ----

    def caller(self, number):
        response = self.client.post("/api/patient/call/caller", json={"caller_number": number})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def verify(self, number, identifier, token=None):
        token = token or self.caller(number)["caller_token"]
        return self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": identifier, "consent": True, "caller_token": token},
        )

    def test_blank_identifiers_are_generated(self):
        token = jwt.encode({"sub": "doctor", "name": "Doctor", "role": "doctor"}, SECRET, algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}
        created = []
        for name in ("Auto One", "Auto Two"):
            response = self.client.post("/api/patients", json={"name": name}, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            created.append(response.json())
        first, second = created
        self.assertGreaterEqual(int(first["id"]), 1001)
        self.assertEqual(int(second["id"]), int(first["id"]) + 1)
        for patient in created:
            self.assertRegex(patient["op_id"], r"^[1-9][0-9]{7}$")
        self.assertNotEqual(first["op_id"], second["op_id"])
        # Remove them so Patient ID 1001 does not leak into the demo-number test.
        with SessionLocal() as session:
            session.query(Patient).filter(Patient.id.in_([item["id"] for item in created])).delete()
            session.commit()

    # ---- the four required scenarios ----

    def test_registered_number_and_correct_id_authenticates_and_greets(self):
        check = self.caller(self.registered_number)
        self.assertTrue(check["registered"])
        self.assertIsNone(check["message"])
        for identifier in (self.owner_id, self.owner_op):
            response = self.verify(self.registered_number, identifier, check["caller_token"])
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual(body["patient"]["id"], self.owner_id)
            self.assertEqual(body["greeting"], "Welcome, Caller Owner. How can I help?")
            self.assertTrue(body["token"])

    def test_registered_number_with_an_incorrect_id_is_rejected_generically(self):
        response = self.verify(self.registered_number, "NO-SUCH-ID")
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["detail"], caller_numbers.ID_NOT_VERIFIED_MESSAGE)
        self.assertNotIn("token", response.json())
        self.assertNotIn("not registered", response.text.casefold())

    def test_unregistered_number_with_the_correct_id_gets_no_access(self):
        for number in (UNREGISTERED_A, UNREGISTERED_B):
            for identifier in (self.owner_id, self.owner_op):
                with self.subTest(number=number, identifier=identifier):
                    response = self.verify(number, identifier)
                    self.assertEqual(response.status_code, 403)
                    self.assertEqual(response.json(), {"detail": caller_numbers.NOT_REGISTERED_MESSAGE})

    def test_unregistered_number_with_another_patients_id_gets_no_access(self):
        response = self.verify(UNREGISTERED_A, self.other_id)
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json(), {"detail": caller_numbers.NOT_REGISTERED_MESSAGE})

    # ---- no leakage ----

    def test_an_unregistered_caller_gets_the_same_answer_for_real_and_unknown_ids(self):
        answers = {
            (identifier, self.verify(UNREGISTERED_A, identifier).text)
            for identifier in (self.owner_id, self.other_op, "NO-SUCH-ID", "1011", "")
            if identifier
        }
        self.assertEqual({text for _, text in answers}, {self.verify(UNREGISTERED_A, "x").text})

    def test_unregistered_callers_never_create_a_call_session(self):
        with SessionLocal() as session:
            before = session.query(Conversation).count()
        self.verify(UNREGISTERED_A, self.owner_id)
        with SessionLocal() as session:
            self.assertEqual(session.query(Conversation).count(), before)

    def test_a_registered_callers_attempt_with_another_patients_real_id_looks_like_an_unknown_id(self):
        real_other = self.verify(self.registered_number, self.other_id)
        unknown = self.verify(self.registered_number, "NO-SUCH-ID")
        self.assertEqual(real_other.status_code, unknown.status_code)
        self.assertEqual(real_other.json(), unknown.json())

    # ---- ordering and token integrity ----

    def test_patient_verification_requires_the_caller_check_first(self):
        response = self.client.post(
            "/api/patient/verify", json={"patient_identifier": self.owner_id, "consent": True},
        )
        self.assertEqual(response.status_code, 403)
        self.assertNotIn("Caller Owner", response.text)

    def test_a_forged_or_tampered_caller_token_is_rejected(self):
        forged = jwt.encode({"role": "caller", "n": "9876543210", "registered": True}, "wrong-secret", algorithm="HS256")
        self.assertEqual(self.verify(self.registered_number, self.owner_id, forged).status_code, 403)
        genuine = self.caller(UNREGISTERED_A)["caller_token"]
        tampered = jwt.encode(
            {"role": "caller", "n": caller_numbers.normalize_number(self.registered_number), "registered": True},
            "not-the-server-secret", algorithm="HS256",
        )
        self.assertEqual(self.verify(self.registered_number, self.owner_id, tampered).status_code, 403)
        self.assertEqual(self.verify(UNREGISTERED_A, self.owner_id, genuine).status_code, 403)

    def test_a_patient_token_cannot_be_used_as_a_caller_token(self):
        patient_token = self.verify(self.registered_number, self.owner_id).json()["token"]
        response = self.verify(self.registered_number, self.owner_id, patient_token)
        self.assertEqual(response.status_code, 403)

    def test_the_caller_token_grants_no_patient_access_by_itself(self):
        token = self.caller(self.registered_number)["caller_token"]
        response = self.client.post(
            "/api/patient/voice/tts", headers={"Authorization": f"Bearer {token}"}, json={"text": "hello"},
        )
        self.assertEqual(response.status_code, 403)
        records = self.client.post(
            "/api/patient/voice/session", headers={"Authorization": f"Bearer {token}"},
            json={"text": "what medicine", "consent": True},
        )
        self.assertIn(records.status_code, (403, 422))

    def test_chat_portal_verification_is_unaffected(self):
        response = self.client.post(
            "/api/patient/verify",
            json={"patient_identifier": self.owner_id, "spoken_name": "Caller Owner", "consent": True, "channel": "chat"},
        )
        self.assertEqual(response.status_code, 200, response.text)

    def test_the_check_is_enforced_by_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AIERA_REQUIRE_REGISTERED_CALLER", None)
            response = self.client.post(
                "/api/patient/verify", json={"patient_identifier": self.owner_id, "consent": True},
            )
        self.assertEqual(response.status_code, 403)

    # ---- number handling ----

    def test_number_formats_are_normalized(self):
        for spelling in (self.registered_number, self.registered_number.replace(" ", ""),
                         self.registered_number.replace("+91 ", "0"), self.registered_number.replace("+", ""),
                         self.registered_number[4:]):
            with self.subTest(spelling=spelling):
                self.assertTrue(self.caller(spelling)["registered"])
        for bad in ("", "123", "not a number"):
            with self.subTest(bad=bad):
                self.assertFalse(self.caller(bad)["registered"])

    def test_caller_directory_lists_active_patients_and_unregistered_demo_numbers(self):
        with SessionLocal() as session:
            make_patient(session, "DIR-1002", "OP-DIR-1002", "Farwyz", "9976814652")
            make_patient(session, "DIR-INACTIVE", "OP-DIR-INACTIVE", "Inactive Patient", "9976814653")
            session.query(Patient).filter_by(id="DIR-INACTIVE").update({"status": "Inactive"})
            make_patient(session, "DIR-ARCHIVED", "OP-DIR-ARCHIVED", "Archived Patient", "9976814654")
            session.query(Patient).filter_by(id="DIR-ARCHIVED").update({"archived_at": "2026-01-01"})
            make_patient(session, "DIR-DELETED", "OP-DIR-DELETED", "Deleted Patient", "9976814655")
            session.query(Patient).filter_by(id="DIR-DELETED").update({"deleted_at": "2026-01-01"})
            session.commit()

        numbers = self.client.get("/api/patient/call/demo-numbers").json()
        farwyz = next(item for item in numbers if item.get("id") == "DIR-1002")
        self.assertEqual(
            {key: farwyz[key] for key in ("id", "name", "phone", "op_id")},
            {"id": "DIR-1002", "name": "Farwyz", "phone": "9976814652", "op_id": "OP-DIR-1002"},
        )
        self.assertEqual(farwyz["label"], "Farwyz (ID DIR-1002)")
        self.assertFalse(any(item.get("id") in {"DIR-INACTIVE", "DIR-ARCHIVED", "DIR-DELETED"} for item in numbers))
        unregistered = [item for item in numbers if "Unregistered number" in item["label"]]
        self.assertEqual(len(unregistered), 2)
        self.assertTrue(all("(demo)" in item["label"] for item in unregistered))
        self.assertEqual(len({item["number"] for item in unregistered}), 2)

    def test_the_demo_registered_number_is_stored_on_the_configured_mock_patient(self):
        with SessionLocal() as session:
            patient = session.query(Patient).filter_by(op_id="1011").first()
            if not patient:
                make_patient(session, "DEMO-1011", "1011", "Demo Patient", "")
                session.commit()
        apply_demo_caller_numbers()
        self.assertTrue(self.caller(REGISTERED)["registered"])
        self.assertFalse(self.caller(UNREGISTERED_A)["registered"])
        self.assertFalse(self.caller(UNREGISTERED_B)["registered"])
        self.assertEqual(self.verify(REGISTERED, "1011").status_code, 200)
        self.assertEqual(self.verify(UNREGISTERED_A, "1011").status_code, 403)

    # ---- lockout ----

    def test_three_wrong_ids_lock_the_call_without_confirming_anything(self):
        statuses = [self.verify(self.registered_number, f"WRONG-{index}").status_code for index in range(3)]
        self.assertEqual(statuses, [403, 403, 429])
        # Even the correct ID is refused while locked, and the response reveals nothing about it.
        locked = self.verify(self.registered_number, self.owner_id)
        self.assertEqual(locked.status_code, 429)
        self.assertEqual(locked.json()["detail"], caller_numbers.TOO_MANY_ATTEMPTS_MESSAGE)

    def test_a_correct_id_resets_the_failure_count(self):
        self.verify(self.registered_number, "WRONG-1")
        self.verify(self.registered_number, "WRONG-2")
        self.assertEqual(self.verify(self.registered_number, self.owner_id).status_code, 200)
        self.assertEqual(self.verify(self.registered_number, "WRONG-3").status_code, 403)

    # ---- call activity logs ----

    def test_logs_show_the_verification_result_without_sensitive_details(self):
        masked = caller_numbers.mask_number(self.registered_number)
        self.assertEqual(self.verify(UNREGISTERED_A, self.owner_id).status_code, 403)
        success = self.verify(self.registered_number, self.owner_id)
        conversation_id = success.json()["conversation_id"]
        self.verify(self.registered_number, "NO-SUCH-ID")
        with SessionLocal() as session:
            audits = [row.action for row in session.query(AuditLog).order_by(AuditLog.id.desc()).limit(12)]
            agent_logs = [(row.agent, row.event, row.outcome) for row in
                          session.query(AgentLog).filter(AgentLog.conversation_id == conversation_id)]
        joined = " | ".join(audits)
        self.assertIn("is not registered", joined)
        self.assertIn("Patient ID verification failed for registered caller", joined)
        self.assertIn(masked, " | ".join(outcome for _, _, outcome in agent_logs))
        self.assertTrue(any(event == "Registered caller number verified" for _, event, _ in agent_logs))
        sensitive = [self.registered_number, self.registered_number.replace(" ", ""), UNREGISTERED_A,
                     self.owner_id, self.owner_op, "NO-SUCH-ID", "Caller Owner"]
        everything = joined + " | ".join(" ".join(entry) for entry in agent_logs)
        for value in sensitive:
            self.assertNotIn(value, everything, f"{value!r} must not appear in call activity logs")


if __name__ == "__main__":
    unittest.main()
