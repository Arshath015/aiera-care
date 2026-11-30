import html
from html.parser import HTMLParser
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
from urllib.parse import quote

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)
MEDLINEPLUS_URL = "https://wsearch.nlm.nih.gov/ws/query"
DAILYMED_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
CACHE_TTL_SECONDS = 6 * 60 * 60


class MedicalReferenceSearchInput(BaseModel):
    topic: str = Field(default="", description="General medical topic to search on MedlinePlus")
    medication: str = Field(default="", description="Medication name to search in DailyMed")


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        text = data.strip()
        if text:
            self.parts.append(text)


def _plain_text(value: str) -> str:
    parser = _TextExtractor()
    parser.feed(html.unescape(value))
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def _content_text(document, name: str) -> str:
    for item in document.findall("content"):
        if item.get("name") == name:
            return _plain_text("".join(item.itertext()))
    return ""


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


class MedicalKnowledgeService:
    def __init__(self):
        self._cache = {}
        self._lock = threading.Lock()
        self.search_tool = StructuredTool.from_function(
            func=self._search_tool,
            name="trusted_medical_reference_search",
            description="Retrieve bounded medical references from MedlinePlus and official DailyMed labels.",
            args_schema=MedicalReferenceSearchInput,
        )

    def _search_tool(self, topic: str = "", medication: str = "") -> str:
        return json.dumps(self.retrieve(topic=topic, medication=medication), ensure_ascii=False)

    def retrieve_with_tool(self, *, topic: str = "", medication: str = "") -> list[dict[str, str]]:
        return json.loads(self.search_tool.invoke({"topic": topic, "medication": medication}))

    def retrieve(self, *, topic: str = "", medication: str = "") -> list[dict[str, str]]:
        if topic and medication:
            with ThreadPoolExecutor(max_workers=2) as executor:
                topic_result = executor.submit(self._cached, "medlineplus", topic, self._search_medlineplus)
                medication_result = executor.submit(self._cached, "dailymed", medication, self._search_dailymed)
                return topic_result.result() + medication_result.result()
        results = []
        if topic:
            results.extend(self._cached("medlineplus", topic, self._search_medlineplus))
        if medication:
            results.extend(self._cached("dailymed", medication, self._search_dailymed))
        return results

    def _cached(self, source: str, query: str, fetch):
        key = (source, query.casefold())
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(key)
            if cached and cached[0] > now:
                return cached[1]
        try:
            result = fetch(query)
        except (httpx.HTTPError, ET.ParseError, ValueError) as reason:
            logger.warning("Medical reference lookup failed source=%s error_type=%s", source, type(reason).__name__)
            result = []
        with self._lock:
            self._cache[key] = (now + CACHE_TTL_SECONDS, result)
        return result

    @staticmethod
    def _search_medlineplus(query: str) -> list[dict[str, str]]:
        response = httpx.get(
            MEDLINEPLUS_URL,
            params={"db": "healthTopics", "term": query, "retmax": 2},
            timeout=3.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        root = ET.fromstring(response.text)
        results = []
        retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for document in root.findall(".//document")[:2]:
            title = _content_text(document, "title")
            url = document.get("url", "")
            summary = _content_text(document, "FullSummary") or _content_text(document, "snippet")
            if title and url.startswith("https://medlineplus.gov/") and summary:
                results.append({
                    "source": "MedlinePlus",
                    "title": title[:180],
                    "url": url,
                    "content": summary[:700],
                    "retrieved_at": retrieved_at,
                })
        return results

    @staticmethod
    def _search_dailymed(medication: str) -> list[dict[str, str]]:
        response = httpx.get(
            f"{DAILYMED_URL}/spls.json",
            params={"drug_name": medication, "page": 1, "pageSize": 10},
            timeout=3.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        entries = response.json().get("data", [])
        if not isinstance(entries, list):
            return []

        wanted = set(re.findall(r"[a-z0-9]+", medication.casefold()))
        candidates = [
            item for item in entries
            if isinstance(item, dict) and item.get("setid") and item.get("title")
        ]
        if "lotion" in wanted:
            lotions = [item for item in candidates if "lotion" in item["title"].casefold()]
            if lotions:
                candidates = lotions
        if "plus" not in wanted:
            single_ingredient = [
                item for item in candidates
                if " plus " not in item["title"].casefold()
            ]
            if single_ingredient:
                candidates = single_ingredient
        candidates.sort(
            key=lambda item: sum(
                token in re.findall(r"[a-z0-9]+", item["title"].casefold())
                for token in wanted
                if token not in {"the", "and", "of"}
            ),
            reverse=True,
        )
        if not candidates:
            return []

        label = candidates[0]
        set_id = quote(str(label["setid"]), safe="")
        detail = httpx.get(
            f"{DAILYMED_URL}/spls/{set_id}.xml",
            timeout=4.0,
            follow_redirects=True,
        )
        detail.raise_for_status()
        root = ET.fromstring(detail.content)
        sections = []
        wanted_sections = {
            "active ingredient", "purpose", "uses", "warnings", "directions",
            "other information",
        }
        for section in root.iter():
            if _local_name(section.tag) != "section":
                continue
            title = next(
                (child for child in section if _local_name(child.tag) == "title"),
                None,
            )
            if title is None:
                continue
            section_title = re.sub(r"\s+", " ", "".join(title.itertext())).strip()
            if section_title.casefold() not in wanted_sections:
                continue
            text_node = next(
                (child for child in section if _local_name(child.tag) == "text"),
                None,
            )
            content = _plain_text("".join(text_node.itertext())) if text_node is not None else ""
            if content:
                sections.append(f"{section_title}: {content[:360]}")
            if len(sections) == 4:
                break

        if not sections:
            return []
        return [{
            "source": "DailyMed",
            "title": str(label["title"])[:180],
            "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}",
            "content": " ".join(sections)[:1400],
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }]


medical_knowledge = MedicalKnowledgeService()
