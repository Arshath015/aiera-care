import json
import os
import tempfile
import unittest
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

_test_database = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(_test_database.name, "safety.db").replace("\\", "/"))

from jose import jwt  # noqa: E402

import main  # noqa: E402
from main import (  # noqa: E402
    Base, Patient, SECRET, SessionLocal, Ticket, app, classify_patient_escalation_confirmation,
    correct_contextual_medical_transcription, engine, ensure_schema,
)
from patient_voice_graph import classify_intent, split_confirmation  # noqa: E402
from safety_rules import assess_urgency  # noqa: E402

CASES = {
    "Critical": [
        "I am having trouble breathing after the tablet.", "I can't breathe properly", "I am not able to breathe",
        "Breathing has become very difficult", "I'm short of breath", "My tongue is swollen", "My lips and face are swelling",
        "I have chest pain", "There is a tightness in my chest", "My mother passed out", "He is unconscious",
        "She is having convulsions", "I think it is a stroke", "I cannot feel the left side of my body",
        "The bleeding won't stop", "I am bleeding heavily", "I am vomiting blood", "I swallowed all my tablets",
        "I want to kill myself", "Yes, and I also have chest pain",
    ],
    "High": [
        "There is pus coming out of the rash.", "My leg is bleeding now", "I have a fever", "The foot is swollen",
        "The rash is spreading", "White liquid is coming from the sore", "It has a foul smell", "I keep vomiting",
        "I have hives", "I have severe pain in the leg", "I can't walk on it", "I see red streaks on my leg",
        "I am feeling giddy", "No fever, but my leg is bleeding",
    ],
    "Medium": ["The itching is getting worse", "It is more painful today"],
    None: [
        "No fever and no bleeding.", "I do not have any chest pain", "There is no swelling", "I never had a seizure, not any",
        "The fever has gone", "The bleeding stopped", "What causes fever?", "Did the doctor say anything about swelling?",
        "Will this tablet make me dizzy?", "How hard should I rub the lotion?", "What medicine did the doctor prescribe?",
        "Can I buy a different brand of calamine lotion?", "Yes, please send it", "Thank you, bye",
    ],
}


class UrgencyRuleTests(unittest.TestCase):
    def test_each_phrase_gets_the_expected_level(self):
        for expected, phrases in CASES.items():
            for phrase in phrases:
                with self.subTest(phrase=phrase):
                    self.assertEqual(assess_urgency(phrase), expected)

    def test_the_agent_routes_by_that_level(self):
        for phrase in CASES["Critical"]:
            with self.subTest(phrase=phrase):
                self.assertEqual(classify_intent(phrase)["intent"], "emergency")
        for phrase in CASES["High"]:
            with self.subTest(phrase=phrase):
                result = classify_intent(phrase)
                self.assertEqual((result["intent"], result["severity"]), ("new_symptom", "High"))

    def test_the_prescription_note_added_for_retrieval_is_ignored(self):
        self.assertIsNone(assess_urgency("how often? [Previously discussed prescription: fever tablet]"))


class EmergencyCallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
        self.patient_id = f"SAFE-{suffix}"
        with SessionLocal() as session:
            session.add(Patient(
                id=self.patient_id, op_id=f"OP-{suffix}", name="Safety Test", age=30, date_of_birth="1995-01-01",
                address="", gender="Not specified", phone="", language="English", registered="2026-01-01",
                status="Active", allergies="", latest_visit="Not recorded",
            ))
            session.commit()
        token = jwt.encode({"sub": self.patient_id, "patient_id": self.patient_id, "name": "Safety Test", "role": "patient"},
                           SECRET, algorithm="HS256")
        self.headers = {"Authorization": f"Bearer {token}"}
        self.completion_patch = patch("main.groq_keys.complete", side_effect=self.complete_voice)
        self.completion_patch.start()
        self.addCleanup(self.completion_patch.stop)

    @staticmethod
    def complete_voice(messages, **_kwargs):
        request = json.loads(messages[-1]["content"])
        guidance = request.get("SESSION_CONTEXT", {}).get("safety_guidance", {})
        kind = guidance.get("kind")
        if kind == "possible_emergency":
            return "Please call 112 or go to the nearest emergency department now.", 1
        if kind == "new_or_worsening_symptom":
            return (
                "I'm sorry you're dealing with that. Please have your doctor check it soon. "
                "Would you like me to raise this as a high-priority request?",
                1,
            )
        if kind == "care_team_request_status" and guidance.get("just_confirmed"):
            return "I've sent your concern to your doctor as a high-priority request.", 1
        return "I'm here to help.", 1

    def say(self, text, conversation_id=None):
        response = self.client.post("/api/patient/voice/session", headers=self.headers,
                                    json={"text": text, "consent": True, "conversation_id": conversation_id})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def tickets(self):
        with SessionLocal() as session:
            return [(t.priority, t.question) for t in session.query(Ticket).filter_by(patient_id=self.patient_id).all()]

    def test_an_emergency_gives_guidance_and_alerts_the_doctor_without_waiting_for_yes(self):
        result = self.say("I am having trouble breathing after the tablet.")
        self.assertEqual(result["intent"], "emergency")
        self.assertIn("112", result["reply"])
        self.assertIn("alerted your doctor", result["reply"])
        self.assertEqual(result["tone"], "urgent")
        self.assertEqual(result["ticket"]["priority"], "Critical")
        self.assertIsNone(result["escalation_offer"])
        self.assertEqual([priority for priority, _ in self.tickets()], ["Critical"])

    def test_repeating_the_same_emergency_does_not_duplicate_the_alert(self):
        first = self.say("I have chest pain")
        self.say("I have chest pain", first["conversation_id"])
        self.assertEqual(len(self.tickets()), 1)

    def test_a_high_symptom_still_asks_before_sending_and_is_raised_as_high(self):
        first = self.say("There is pus coming out of the rash.")
        self.assertEqual(first["escalation_offer"]["priority"], "High")
        self.assertEqual(self.tickets(), [])
        self.say("Yes please", first["conversation_id"])
        self.assertEqual([priority for priority, _ in self.tickets()], ["High"])


class RealCallRegressionTests(unittest.TestCase):
    """Phrases taken from a real test call that went wrong."""

    def test_a_yes_with_a_hesitation_word_first_is_still_a_yes(self):
        for phrase in ("Oh, yes, please", "Um, yes please", "Well, okay, send it", "Uh yeah sure", "Alright, yes"):
            with self.subTest(phrase=phrase):
                self.assertEqual(split_confirmation(phrase), (True, ""))
                self.assertIs(classify_patient_escalation_confirmation(phrase), True)
        for phrase in ("Oh no", "Oh, what is my dose?", "So no, thanks"):
            with self.subTest(phrase=phrase):
                self.assertFalse(split_confirmation(phrase)[0])
        self.assertIs(classify_patient_escalation_confirmation("Oh, no"), False)

    def test_a_misheard_pus_is_corrected_only_in_that_context(self):
        hints = ["rash", "skin"]
        for heard in ("There is push coming out of the rash.", "That is the VUS coming out of the rash.",
                      "first coming off top of the rash", "push coming up top of the rails"):
            with self.subTest(heard=heard):
                fixed = correct_contextual_medical_transcription(heard, hints)
                self.assertIn("pus coming", fixed.lower())
                self.assertEqual(assess_urgency(fixed), "High")
        unchanged = "What should I do first? I will push the tablet out of the strip."
        self.assertEqual(correct_contextual_medical_transcription(unchanged, hints), unchanged)


class CallOfferThenYesTests(unittest.TestCase):
    setUpClass = classmethod(EmergencyCallTests.setUpClass.__func__)
    tearDownClass = classmethod(EmergencyCallTests.tearDownClass.__func__)
    setUp, say, tickets = EmergencyCallTests.setUp, EmergencyCallTests.say, EmergencyCallTests.tickets
    complete_voice = staticmethod(EmergencyCallTests.complete_voice)

    def test_a_hesitant_yes_sends_the_request(self):
        first = self.say("There is pus coming out of the rash.")
        second = self.say("Oh, yes, please", first["conversation_id"])
        self.assertEqual(second["ticket"]["priority"], "High")
        self.assertEqual([priority for priority, _ in self.tickets()], ["High"])


if __name__ == "__main__":
    unittest.main()
