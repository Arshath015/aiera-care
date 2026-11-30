"""Rules for the simulated doctor-to-patient callback.

There is no real telephony in this demo. A "callback" is a shared record that the Doctor Console
creates and the Patient Callback Console (a second browser tab acting as the patient's phone)
rings on. Nothing here places a real call or sends an SMS.
"""
import hashlib
import os
import re
from datetime import datetime, timedelta
from typing import Callable, Optional

STATUSES = ("Pending", "Scheduled", "Ringing", "Accepted", "Declined", "No Answer", "Not Answered", "Completed", "Failed")
# "Scheduled" is the one automatic retry waiting for its time; it blocks duplicate callbacks like a live call does.
ACTIVE_STATUSES = ("Pending", "Scheduled", "Ringing", "Accepted")
RETRYABLE_STATUSES = ("Declined", "No Answer", "Failed", "Not Answered")
AUTO_RETRY_TRIGGER = "automatic retry"
INITIAL_TRIGGER = "response saved"
SMS_PENDING = "SMS notification pending"
SMS_DEMO_ONLY = "SMS not sent — demo only"

RING_SECONDS = 30            # how long the patient's phone rings before it becomes "No Answer"
PENDING_SECONDS = 60         # a callback no phone picked up in this long becomes "No Answer"
ACCEPTED_IDLE_SECONDS = 300  # an accepted call with no end signal for this long is a dropped call
MAX_ATTEMPTS = 3             # callbacks per ticket and doctor response
RETRY_COOLDOWN_SECONDS = 15
MAX_VERIFICATION_ATTEMPTS = 3
SPOKEN_SUMMARY_THRESHOLD = 160  # characters; a shorter note is read out exactly as written
FULL_READ_LIMIT = 420           # a longer note with no safe shortening is read in part, with the rest on screen

CLOSING_QUESTION = "Do you have any other questions?"
RETRY_LINE = "Sorry, I couldn't verify that Patient ID. Please check it and try again."
LOCKED_LINE = "Sorry, I couldn't verify your details. For your security, this call will now end. Please contact the hospital for help."
GOODBYE_LINE = "Thank you for your time. Take care, goodbye."


def auto_retry_delay() -> timedelta:
    """How long after an unanswered first call the single automatic retry is placed (default 30 minutes).
    AIERA_CALLBACK_RETRY_MINUTES shortens it for demos and tests."""
    try:
        minutes = float(os.getenv("AIERA_CALLBACK_RETRY_MINUTES", "30"))
    except ValueError:
        minutes = 30.0
    return timedelta(minutes=max(0.0, minutes))


def sms_preview(patient_name: str) -> str:
    """The simulated SMS text. It carries no medical information and is never actually sent."""
    return (f"Aiera Care: Hi {first_name(patient_name)}, your doctor has replied to your question. "
            "Please call the hospital to hear it.")


def first_name(full_name: str) -> str:
    parts = (full_name or "").strip().split()
    return parts[0] if parts else "there"


SEVERITIES = ("routine", "medium", "high", "critical")
_RANK = {name: index for index, name in enumerate(SEVERITIES)}
_PRIORITY_TO_SEVERITY = {"Low": "routine", "Medium": "medium", "High": "high", "Critical": "critical"}
_CRITICAL_CUES = re.compile(
    r"\b(?:emergency|ambulance|112|life[- ]threatening|unconscious|severe bleeding|call (?:an? )?ambulance|go to (?:the )?(?:er|emergency))\b",
    re.IGNORECASE,
)
_URGENT_CUES = re.compile(
    r"\b(?:immediately|right away|straight away|at once|without delay|urgent\w*|as soon as possible|asap|today itself|"
    r"come (?:to|in)\b.{0,25}\b(?:now|today)|visit\b.{0,25}\b(?:now|today|immediately))\b",
    re.IGNORECASE,
)


def severity_for(priority: Optional[str], note: Optional[str]) -> str:
    """How urgently the doctor's message must be delivered: the ticket's priority, raised when the doctor's own words
    say so ("come immediately", "go to the emergency"). It never goes below the ticket priority."""
    level = _PRIORITY_TO_SEVERITY.get(priority or "", "medium")
    text = note or ""
    if _CRITICAL_CUES.search(text):
        found = "critical"
    elif _URGENT_CUES.search(text):
        found = "high"
    else:
        found = "routine"
    return found if _RANK[found] > _RANK[level] else level


def is_urgent(severity: Optional[str]) -> bool:
    return severity in ("high", "critical")


def _pick(options: list[str], seed: str) -> str:
    return options[int(hashlib.sha256((seed or "").encode("utf-8")).hexdigest(), 16) % len(options)]


def _greeting_pools(name: str) -> dict[str, list[list[str]]]:
    n = first_name(name)
    return {
        "calm": [
            [f"Hi {n}, this is Aiera Care. I'm calling about the question you sent to your doctor.", "Could you please confirm your patient ID?"],
            [f"Hello {n}, Aiera Care here, following up on your earlier question.", "May I have your patient ID to confirm it's you?"],
            [f"Hi {n}, it's Aiera Care. Your doctor's team has looked at what you asked.", "Please tell me your patient ID so I can continue."],
        ],
        "high": [
            [f"Hi {n}, this is Aiera Care with an important message from your doctor.", "Please confirm your patient ID so I can share it."],
            [f"{n}, it's Aiera Care. Your doctor has an important update for you.", "I need your patient ID first."],
        ],
        "critical": [
            [f"{n}, this is Aiera Care with an urgent message from your doctor.", "Please confirm your patient ID right now."],
        ],
    }


def greeting_parts(patient_name: str, severity: str = "medium", seed: str = "") -> list[str]:
    """What the agent says on answering. Its tone follows the urgency, it varies between calls, and it reveals nothing
    about the response."""
    pools = _greeting_pools(patient_name)
    pool = pools["critical"] if severity == "critical" else pools["high"] if severity == "high" else pools["calm"]
    return list(_pick([" || ".join(parts) for parts in pool], seed).split(" || "))


def all_greeting_lines(patient_name: str) -> set[str]:
    return {line for pool in _greeting_pools(patient_name).values() for parts in pool for line in parts}


def consent_prompt(patient_name: str, seed: str = "") -> str:
    """Said right after the patient ID matches (routine and medium cases): no medical detail yet, just whether they
    want to hear the reply."""
    n = first_name(patient_name)
    return _pick([
        f"Thank you, {n}. Your doctor has reviewed your earlier concern. Would you like to hear the response?",
        f"Thanks, {n}, that matches. Your doctor has looked at your question. Shall I go through what they said?",
        f"That's confirmed, {n}. Your doctor has replied to your concern. Would you like me to read it out?",
    ], seed)


CLOSINGS = [
    CLOSING_QUESTION, "Does that make sense?", "Is there anything you'd like me to go over again?",
    "How are you feeling about that?", "Anything else I can help with?",
]


def closing_line(seed: str = "") -> str:
    return _pick(CLOSINGS, seed)


_FRAMING_WORDS = {"doctor", "reviewed", "concern", "please", "message", "update", "urgent", "important", "anything", "itself", "should"}


def invented_words(note: str, spoken: str, patient_name: str = "") -> set[str]:
    """Content words in the spoken message that the doctor's note does not contain (a diagnosis, a cause, a new instruction
    would show up here). Framing words and the patient's name do not count; word forms ("examine"/"examination") match."""
    note_stems = {word[:5] for word in re.findall(r"[a-z]+", note.casefold())}
    name = patient_name.casefold()
    return {
        word for word in re.findall(r"[a-z]+", spoken.casefold())
        if len(word) >= 5 and word[:5] not in note_stems and word not in _FRAMING_WORDS and word != name
    }


def valid_urgent_delivery(note: str, spoken: str, patient_name: str = "") -> bool:
    """The urgent message is spoken only if it is complete, adds no quantity the doctor did not give, keeps the ones they
    did, keeps every warning, and adds no content (diagnosis, cause, instruction) that is not in the note."""
    spoken = (spoken or "").strip()
    return bool(
        spoken and spoken[-1] in ".!?" and len(spoken.split()) <= 70
        and _numbers(note) <= _numbers(spoken) and _numbers(spoken) <= _numbers(note)
        and keeps_warnings(note, spoken)
        and len(invented_words(note, spoken, first_name(patient_name) if patient_name else "")) < 2
    )


def urgent_fallback(patient_name: str, severity: str, note: str) -> str:
    """If the model is unavailable or its wording fails the check, the doctor's exact words, with a serious opener."""
    n = first_name(patient_name)
    opener = "This is urgent." if severity == "critical" else "This is important."
    return f"{n}, {opener} Your doctor says: {re.sub(chr(10), ' ', (note or '').strip())}"


def allowed_pre_verification_lines(patient_name: str) -> set[str]:
    """The only texts the callback token may have synthesized before the patient is verified."""
    return {*all_greeting_lines(patient_name), RETRY_LINE, LOCKED_LINE, GOODBYE_LINE}


NOT_NOW_LINE = "No problem. Just ask me whenever you'd like to hear it. Is there anything else I can help with?"


def response_hash(text: Optional[str]) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").strip()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
}
_NOT_FAMILY = {"not", "no", "never", "dont", "cannot", "cant", "without", "donot", "wont", "shouldnt", "mustnt"}


def _numbers(value: str) -> set[str]:
    """Every quantity in the text, with spelled-out numbers ("four") counted the same as digits ("4")."""
    found = set(re.findall(r"\d+(?:\.\d+)?", value))
    for word in re.findall(r"[a-z]+", value.casefold()):
        if word in _NUMBER_WORDS:
            found.add(str(_NUMBER_WORDS[word]))
    return found


def _negations(value: str) -> set[str]:
    """Warning words: any form of not/no/never/don't counts as one, plus 'stop' and 'avoid'."""
    text = value.casefold().replace("\u2019", "'")
    words = [re.sub(r"[^a-z]", "", word) for word in re.findall(r"[a-z']+", text)]
    labels = set()
    if any(word in _NOT_FAMILY for word in words) or "n't" in text:
        labels.add("not")
    if "stop" in words or "stopped" in words:
        labels.add("stop")
    if "avoid" in words:
        labels.add("avoid")
    return labels


def keeps_warnings(original: str, candidate: str) -> bool:
    needed, kept = _negations(original), _negations(candidate)
    if "avoid" in needed and "avoid" not in kept and "not" in kept:
        needed = needed - {"avoid"}   # "do not ..." says the same as "avoid ..."
    return needed <= kept


def extractive_summary(text: str, limit: int = SPOKEN_SUMMARY_THRESHOLD) -> str:
    """Lead sentences that fit the limit; never rewrites a word of the doctor's text."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
    kept: list[str] = []
    for sentence in sentences:
        if kept and len(" ".join(kept + [sentence])) > limit:
            break
        kept.append(sentence)
    summary = " ".join(kept) if kept else text.strip()[:limit].rsplit(" ", 1)[0]
    return summary


def summarize_for_speech(text: str, condense: Optional[Callable[[str], Optional[str]]] = None) -> tuple[str, bool]:
    """Return (text_to_speak, was_shortened).

    The doctor's note is written for the record, not for speech ("yes, they can buy any brand but check ..."). The language
    model rewrites it as something a person would say to the patient, and the rewrite is used only if it keeps every number
    and warning of the original; otherwise the note is read exactly as written (or, if very long, by its lead sentences).
    The exact note is always shown on screen.
    """
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if condense and clean:
        try:
            candidate = re.sub(r"[\u00a0\u202f\u2009\s]+", " ", (condense(clean) or "")).strip()
        except Exception:
            candidate = ""
        # A shorter version is spoken only if it is complete (not cut off) and keeps every quantity and warning.
        # A long note must come out shorter; a short one may grow a little when it is put into proper sentences.
        size_ok = len(candidate) < len(clean) if len(clean) > SPOKEN_SUMMARY_THRESHOLD else len(candidate) <= len(clean) * 1.5 + 30
        if (candidate and candidate[-1] in ".!?" and size_ok
                and _numbers(clean) <= _numbers(candidate) and _numbers(candidate) <= _numbers(clean)
                and keeps_warnings(clean, candidate)):
            return candidate, True
    if len(clean) <= FULL_READ_LIMIT:
        # No safe way to shorten it: reading the whole note is safer than dropping part of an instruction.
        return clean, False
    return extractive_summary(clean) + " The full response is shown on your screen.", True


def parse_time(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def expired(status: str, created_at: Optional[str], ringing_at: Optional[str], answered_at: Optional[str],
            updated_at: Optional[str], now: datetime) -> Optional[tuple[str, str]]:
    """If a callback has timed out return (new_status, reason); otherwise None."""
    if status == "Pending":
        # Measured from when it became due (updated_at), so a scheduled retry gets its full window.
        created = parse_time(updated_at) or parse_time(created_at)
        if created and now - created > timedelta(seconds=PENDING_SECONDS):
            return "No Answer", "No patient phone was online to receive the callback"
    elif status == "Ringing":
        started = parse_time(ringing_at)
        if started and now - started > timedelta(seconds=RING_SECONDS):
            return "No Answer", "The call rang but was not answered"
    elif status == "Accepted":
        last = parse_time(updated_at) or parse_time(answered_at)
        if last and now - last > timedelta(seconds=ACCEPTED_IDLE_SECONDS):
            return "Failed", "The call dropped before it was ended"
    return None


def closing_intent(text: str) -> bool:
    """True when the patient is saying they have no more questions ("no", "that's all", "thanks")."""
    phrase = re.sub(r"[^a-z\s]", " ", (text or "").casefold().replace("'", ""))
    phrase = re.sub(r"\s+", " ", phrase).strip()
    return bool(re.fullmatch(
        r"(?:no|nope|nah|no thanks|no thank you|nothing|nothing else|not really|that is all|thats all|thats it|"
        r"that is it|im good|i am good|im fine|i am fine|all good|okay thanks|ok thanks|thanks|thank you|"
        r"thank you so much|okay thank you|ok thank you|no that is all|no thats all|no i dont|no i do not)"
        r"(?: (?:doctor|bye|goodbye))?", phrase,
    ))
