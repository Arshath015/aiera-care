from datetime import datetime
import unittest
from unittest.mock import patch

import httpx

from medical_knowledge import MedicalKnowledgeService


class MedicalKnowledgeTests(unittest.TestCase):
    def test_medlineplus_results_are_cleaned_cited_and_cached(self):
        body = """<?xml version="1.0"?>
        <nlmSearchResult><list><document url="https://medlineplus.gov/eczema.html">
        <content name="title">Eczema</content>
        <content name="FullSummary">&lt;p&gt;Itchy skin.&lt;/p&gt;</content>
        </document></list></nlmSearchResult>"""
        response = httpx.Response(
            200,
            text=body,
            request=httpx.Request("GET", "https://wsearch.nlm.nih.gov/ws/query"),
        )
        service = MedicalKnowledgeService()
        with patch("medical_knowledge.httpx.get", return_value=response) as get:
            results = service.retrieve(topic="eczema")
            cached = service.retrieve(topic="eczema")
        self.assertEqual(results[0]["source"], "MedlinePlus")
        self.assertEqual(results[0]["title"], "Eczema")
        self.assertEqual(results[0]["url"], "https://medlineplus.gov/eczema.html")
        self.assertEqual(results[0]["content"], "Itchy skin.")
        datetime.fromisoformat(results[0]["retrieved_at"])
        self.assertEqual(cached, results)
        get.assert_called_once()

    def test_langchain_reference_tool_uses_cached_official_retrieval(self):
        service = MedicalKnowledgeService()
        with patch.object(service, "retrieve", return_value=[{
            "source": "DailyMed",
            "title": "Calamine lotion",
            "url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=test",
            "content": "Directions: Apply locally.",
            "retrieved_at": "2026-11-29T00:00:00+00:00",
        }]) as retrieve:
            results = service.retrieve_with_tool(medication="calamine lotion")
        self.assertEqual(results[0]["source"], "DailyMed")
        retrieve.assert_called_once_with(topic="", medication="calamine lotion")

    def test_dailymed_returns_specific_label_sections_and_official_source(self):
        index_response = httpx.Response(
            200,
            json={"data": [{
                "title": "CALAMINE LOTION",
                "setid": "test-set-id",
            }]},
            request=httpx.Request("GET", "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"),
        )
        label = """<document xmlns="urn:hl7-org:v3">
          <component><structuredBody><component><section>
            <title>Active ingredient</title><text>Calamine 8%</text>
          </section></component><component><section>
            <title>Directions</title><text>Apply to affected area.</text>
          </section></component></structuredBody></component>
        </document>"""
        label_response = httpx.Response(
            200,
            content=label.encode(),
            request=httpx.Request("GET", "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/test-set-id.xml"),
        )
        service = MedicalKnowledgeService()
        with patch("medical_knowledge.httpx.get", side_effect=[index_response, label_response]) as get:
            results = service.retrieve(medication="calamine lotion")
            cached = service.retrieve(medication="calamine lotion")
        self.assertEqual(results[0]["source"], "DailyMed")
        self.assertEqual(results[0]["title"], "CALAMINE LOTION")
        self.assertIn("Directions: Apply to affected area.", results[0]["content"])
        self.assertEqual(
            results[0]["url"],
            "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=test-set-id",
        )
        self.assertEqual(cached, results)
        self.assertEqual(get.call_count, 2)


if __name__ == "__main__":
    unittest.main()
