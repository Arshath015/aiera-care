"""Rule-based urgency detection for what a patient says.

These rules deliberately lean towards caution: a missed emergency is far worse than an unnecessary escalation.
They are not a clinical triage system and must be reviewed by a clinician before real patient use.
"""
import re
from typing import Optional

_BREATH = r"breath(?:e|es|ed|ing)?"

_EMERGENCY = re.compile("|".join((
    # breathing
    rf"\b(?:trouble|difficult(?:y|ies)?|problems?|hard time|hard|struggl\w+|unable|not able|can ?not|can'?t|couldn'?t)\b"
    rf"[^.?!,;]{{0,24}}?\b{_BREATH}\b",
    rf"\b{_BREATH}\b[^.?!,;]{{0,16}}?\b(?:is |has become |getting |very )?(?:hard|difficult)\b",
    r"\b(?:short(?:ness)? of breath|breathless\w*|gasping|choking|suffocat\w+)\b",
    # airway and severe allergy
    r"\b(?:throat|tongue|lips?|face)\b[^.?!,;]{0,24}?\b(?:swell\w*|swollen|clos(?:ing|ed)|tight\w*)\b",
    r"\b(?:swell\w*|swollen|tight\w*)\b[^.?!,;]{0,16}?\b(?:throat|tongue|lips?|face)\b",
    r"\b(?:anaphyla\w+|severe allergic reaction)\b",
    # heart and brain
    r"\bchest\b[^.?!,;]{0,16}?\b(?:pain\w*|pressure|tight\w*|crush\w*|heavy)\b",
    r"\b(?:pain\w*|pressure|tightness|crushing|heaviness)\b[^.?!,;]{0,16}?\bchest\b",
    r"\b(?:unconscious|unresponsive|passed out|pass(?:ing)? out|collaps\w+|not waking(?: up)?|won'?t wake)\b",
    r"\b(?:seizures?|convulsi\w+|fits? attack|having a fit)\b",
    r"\b(?:stroke|face (?:is )?droop\w*|slurred speech|speech (?:is )?slurred)\b",
    r"\b(?:can ?not|can'?t|unable to)\b[^.?!,;]{0,10}?\b(?:move|feel)\b[^.?!,;]{0,24}?\b(?:arm|leg|side|face|body)\b",
    r"\b(?:sudden(?:ly)?)\b[^.?!,;]{0,24}?\b(?:blind|lost (?:my )?(?:vision|sight)|can'?t see)\b",
    # heavy bleeding, poisoning, self-harm
    r"\b(?:severe|heavy|heavily|a lot of|lots of|uncontroll\w+)\b[^.?!,;]{0,16}?\b(?:bleed\w*|blood)\b",
    r"\bbleed\w*\b[^.?!,;]{0,30}?\b(?:heavily|a lot|(?:will|does|is) ?not stop\w*|won'?t stop\w*|doesn'?t stop\w*|not stopping)\b",
    r"\b(?:vomit\w*|cough\w*|throw\w* up)\b[^.?!,;]{0,12}?\bblood\b",
    r"\b(?:overdos\w+|poison\w*)\b",
    r"\b(?:took|taken|swallowed|had)\b[^.?!,;]{0,8}?\b(?:too many|too much|all (?:the|my))\b[^.?!,;]{0,16}?\b(?:tablets?|pills?|medicines?|syrup|dose)\b",
    r"\b(?:kill myself|suicid\w+|end my life|hurt(?:ing)? myself|harm(?:ing)? myself)\b",
)), re.IGNORECASE)

_HIGH = re.compile("|".join((
    r"\b(?:bleed\w*|blood|pus|discharge|ooz\w+|swell\w*|swollen|spreading|spread|blister\w*|fever\w*|faint\w*|"
    r"dizz\w+|numb\w*|ulcer\w*|open wound|infect\w+|burst|vomit\w*|throwing up|hives|peeling|giddy|giddiness)\b",
    r"\b(?:high temperature|temperature is (?:high|up))\b",
    r"\b(?:leak\w*|coming (?:out|off|up))\b[^.?!,;]{0,30}?\b(?:wound|rash|skin|sore|leg|foot|ear|eye)\b",
    r"\b(?:yellow|green|white)\b[^.?!,;]{0,10}?\b(?:fluid|liquid)\b",
    r"\b(?:bad|foul)\b[^.?!,;]{0,6}?\bsmell\w*",
    r"\b(?:severe|unbearable|terrible|extreme)\b[^.?!,;]{0,16}?\b(?:pain|itch\w*|headache|burning)\b",
    r"\b(?:can ?not|can'?t|unable to)\b[^.?!,;]{0,8}?\b(?:walk|stand|eat|drink|swallow|urinate|pass urine)\b",
    r"\b(?:red (?:lines?|streaks?)|turn\w+ black|black skin|yellow eyes)\b",
)), re.IGNORECASE)

_MEDIUM = re.compile(r"\b(?:worse|worsening|burning|more painful)\b", re.IGNORECASE)

# "no fever", "I don't have any trouble breathing": a negation shortly before the words, in the same clause.
_NEGATION = re.compile(
    r"(?:\b(?:no|not|never|without|none|deny|don'?t|doesn'?t|didn'?t|isn'?t|aren'?t|haven'?t|hasn'?t)\b)"
    r"(?!\s+(?:sure|only))(?:\s+(?:have|having|had|feel|feeling|any|a|an|the|got|getting|more|signs?|of|in|my))*\s*$",
    re.IGNORECASE,
)
# "the swelling has gone", "fever stopped": the symptom is reported as over.
_RESOLVED = re.compile(
    r"^\s*(?:has |have |is |was |all )*(?:gone|stopped|resolved|settled|subsided|disappeared|cleared|better now)\b",
    re.IGNORECASE,
)
# Questions about knowledge or about the record are not a report of what is happening to the patient.
_NOT_A_REPORT = re.compile(
    r"\b(?:what (?:causes|is|are)|why (?:do|does)|how (?:to|do you) (?:stop|treat|prevent))\b|"
    r"\b(?:did|does|has) (?:the |my )?doctor (?:say|said|mention\w*|write|written|note\w*)\b|"
    r"^(?:will|would|can|could|does|do|is|are)\b[^.?!]{0,40}\b(?:cause|make me|lead to|side effects?)\b",
    re.IGNORECASE,
)
_CLAUSES = re.compile(r"[.?!,;]+|\bbut\b|\bhowever\b|\balthough\b", re.IGNORECASE)
_RETRIEVAL_NOTE = re.compile(r"\s*\[previously discussed prescription:[^\]]*\]\s*$", re.IGNORECASE)


def _reported(pattern: re.Pattern, clause: str) -> bool:
    for match in pattern.finditer(clause):
        if _NEGATION.search(clause[: match.start()]):
            continue
        if _RESOLVED.search(clause[match.end():]):
            continue
        return True
    return False


def assess_urgency(text: str) -> Optional[str]:
    """Return "Critical", "High", "Medium" or None for one thing the patient said."""
    cleaned = _RETRIEVAL_NOTE.sub("", (text or "").replace("’", "'"))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or _NOT_A_REPORT.search(cleaned):
        return None
    clauses = [clause.strip() for clause in _CLAUSES.split(cleaned) if clause.strip()]
    for pattern, level in ((_EMERGENCY, "Critical"), (_HIGH, "High"), (_MEDIUM, "Medium")):
        if any(_reported(pattern, clause) for clause in clauses):
            return level
    return None
