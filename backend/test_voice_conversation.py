import unittest

from patient_voice_graph import (
    classify_intent,
    conversational_reply,
    is_followup_question,
    run_patient_voice_graph,
)


def _run(question, records=None):
    def no_llm(*_args):
        raise AssertionError("This question should be answered without the language model")

    return run_patient_voice_graph(
        question,
        patient_name="Asha",
        consultation_id=1,
        language="English",
        retrieve_records=lambda _q, _n: records or [],
        retrieve_knowledge=lambda _q, _r: [],
        generate_answer=no_llm,
    )


class ConversationalRepliesTest(unittest.TestCase):
    def test_acknowledgements_thanks_and_greetings_get_short_replies_without_escalation(self):
        for phrase in ("okay", "Thank you", "thanks a lot", "got it", "hello", "no thanks", "bye"):
            with self.subTest(phrase=phrase):
                result = _run(phrase)
                self.assertEqual(result["intent"], "smalltalk")
                self.assertIsNone(result.get("escalation_offer"))
                self.assertTrue(result["reply"])

    def test_thanks_is_not_answered_with_the_presence_check_reply(self):
        self.assertNotIn("hear you", conversational_reply("thank you"))
        self.assertIn("hear you", conversational_reply("can you hear me"))

    def test_real_questions_are_not_treated_as_smalltalk(self):
        for question in (
            "when should I see you again",
            "should I clean my foot before applying the lotion",
            "can I take this medicine after food",
        ):
            with self.subTest(question=question):
                self.assertIsNone(conversational_reply(question))


class FollowUpTest(unittest.TestCase):
    def test_spoken_follow_up_phrasings_are_recognised(self):
        for question in (
            "When should I come back?",
            "when is my next visit",
            "after how many days should I come back",
            "when do I need to see the doctor again",
        ):
            with self.subTest(question=question):
                self.assertTrue(is_followup_question(question))
                self.assertEqual(classify_intent(question)["intent"], "followup_question")

    def test_follow_up_timing_in_the_consultation_is_answered_directly(self):
        records = [{
            "type": "Approved consultation",
            "details": "Eczema on foot. Apply lotion twice daily. Come back after 5 days for review.",
        }]
        result = _run("after how many days should I come back", records)
        self.assertEqual(result["reply"], "Your doctor advised you to follow up after 5 days.")
        self.assertIsNone(result.get("escalation_offer"))

    def test_scheduled_follow_up_date_is_read_out(self):
        records = [{
            "type": "Doctor-approved follow-up",
            "title": "2026-12-05",
            "date": "2026-12-05",
            "details": "Review skin condition",
        }]
        result = _run("when is my follow up", records)
        self.assertIn("2026-12-05", result["reply"])
        self.assertIsNone(result.get("escalation_offer"))

    def test_missing_follow_up_gets_a_specific_short_reply_then_an_offer(self):
        result = _run("when is my follow up")
        self.assertEqual(result["reply"], "I don't see a follow-up date in your records.")
        self.assertIsNotNone(result["escalation_offer"])


class ResponseStyleTest(unittest.TestCase):
    def test_a_schedule_question_about_a_prescribed_medicine_is_not_a_medication_change_request(self):
        for question in ("When should I take the cetirizine and for how many days?", "How many days should I take it?"):
            with self.subTest(question=question):
                self.assertNotEqual(classify_intent(question, {"medicines": ["cetirizine"]})["intent"], "medication_change")
        for question in ("Should I stop the cetirizine?", "Can I double my dose?", "should I take extra"):
            with self.subTest(question=question):
                self.assertEqual(classify_intent(question)["intent"], "medication_change")

    def test_combining_with_another_medicine_always_goes_to_the_care_team_without_the_model(self):
        records = [{"type": "Prescription", "medication": "calamine lotion", "instructions": "for local application"}]
        result = _run("Can I take paracetamol along with my lotion?", records)
        self.assertIsNotNone(result["escalation_offer"])

    def test_the_care_team_marker_becomes_an_offer_and_is_removed_from_the_reply(self):
        records = [{"type": "Prescription", "medication": "calamine lotion", "instructions": "for local application"}]
        result = run_patient_voice_graph(
            "Can I use my lotion overnight?",
            patient_name="Asha", consultation_id=7, language="English",
            retrieve_records=lambda _q, _n: records, retrieve_knowledge=lambda _q, _r: [],
            generate_answer=lambda *_a: ("It only says local application. [[ASK_CARE_TEAM]]", "Groq"),
        )
        self.assertEqual(result["reply"], "It only says local application.")
        self.assertEqual(result["escalation_offer"]["consultation_id"], 7)

    def test_an_answer_without_the_marker_makes_no_offer(self):
        records = [{"type": "Prescription", "medication": "calamine lotion", "instructions": "for local application"}]
        result = run_patient_voice_graph(
            "Should I clean my foot before applying the lotion?",
            patient_name="Asha", consultation_id=7, language="English",
            retrieve_records=lambda _q, _n: records, retrieve_knowledge=lambda _q, _r: [],
            generate_answer=lambda *_a: ("Yes, keep the area clean first.", "Groq"),
        )
        self.assertNotIn("escalation_offer", {key for key, value in result.items() if value})

    def test_a_complete_answer_that_carries_the_marker_by_mistake_makes_no_doctor_request(self):
        records = [{"type": "Prescription", "medication": "cetirizine", "dosage": "10 mg tablet", "frequency": "at night", "duration": "3 days"}]
        result = run_patient_voice_graph(
            "When should I take the cetirizine and for how many days?",
            patient_name="Asha", consultation_id=7, language="English",
            retrieve_records=lambda _q, _n: records, retrieve_knowledge=lambda _q, _r: [],
            generate_answer=lambda *_a: ("Take it at night for three days. [[ASK_CARE_TEAM]]", "Groq"),
            context={"medicines": ["cetirizine"]},
        )
        self.assertEqual(result["reply"], "Take it at night for three days.")
        self.assertFalse(result.get("escalation_offer"))

    def test_a_worried_patient_gets_a_brief_kind_opening_not_a_curt_refusal(self):
        worried = _run("I am worried, my leg is still itching. What should I do?")
        self.assertTrue(worried["reply"].startswith("I'm sorry you're dealing with that."))
        self.assertIsNotNone(worried["escalation_offer"])
        calm = _run("What should I do about my history?")
        self.assertFalse(calm["reply"].startswith("I'm sorry"))

    def test_the_streamed_text_never_shows_the_marker_even_when_it_arrives_in_pieces(self):
        from main import hide_care_team_marker
        shown = []
        feed = hide_care_team_marker(shown.append)
        for piece in ("It only says local", " application. [[ASK", "_CARE", "_TEAM]]"):
            feed(piece)
        self.assertEqual("".join(shown), "It only says local application. ")
        shown.clear()
        feed = hide_care_team_marker(shown.append)
        for piece in ("Use [brackets] ", "freely [x"):
            feed(piece)
        feed("")
        self.assertIn("[brackets]", "".join(shown))

    def test_the_answer_prompt_asks_for_direct_brief_grounded_replies_and_no_extras(self):
        import inspect
        import main
        source = inspect.getsource(main.generate_patient_voice_answer)
        for rule in (
            "answer only that", "one or two short", "Do not repeat the question", "explain how a medicine works",
            "general advice", "Never add steps", "ASK_CARE_TEAM_MARKER", "one short clarifying question",
        ):
            self.assertIn(rule, source)


if __name__ == "__main__":
    unittest.main()
