import difflib
import re
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from safety_rules import assess_urgency


class PatientVoiceState(TypedDict, total=False):
    question: str
    retrieval_question: str
    patient_name: str
    language: str
    consultation_id: int | None
    intent: str
    needs_records: bool
    needs_knowledge: bool
    requires_judgment: bool
    records: list[dict[str, Any]]
    sources: list[dict[str, str]]
    reply: str
    escalation_offer: dict[str, Any] | None
    provider: str
    context: dict[str, Any]
    clarify_kind: str
    severity: str
    classify_with_llm: Callable[[str], dict[str, Any] | None] | None
    retrieve_records: Callable[[str, str], list[dict[str, Any]]]
    retrieve_knowledge: Callable[[str, list[dict[str, Any]]], list[dict[str, str]]]
    generate_answer: Callable[[str, list[dict[str, Any]], list[dict[str, str]], str], str | tuple[str, str]]


_MEDICATION_CHANGE_TERMS = (
    "increase my dose", "change my dose", "change dosage", "stop medicine",
    "stop medication", "skip my medication", "take extra", "double my dose",
    "double my medication", "double medication", "double my medicine",
    "increase my medication", "take double",
    "reduce my dose", "should i take", "should i stop", "can i stop",
    "change my medicine", "change my medication", "what dose",
)
_MEDICAL_TERMS = (
    "medicine", "medicines", "medication", "medications", "prescription",
    "tablet", "pill", "ointment", "lotion", "calamine", "cream", "moisturizer",
    "drug", "drugs", "allergy", "allergies", "symptom", "diagnosis",
    "treatment", "pain", "fever", "rash", "cough", "blood pressure",
    "medical record", "consultation", "doctor", "follow-up", "follow up",
    "instruction", "my history", "my records", "eczema", "diabetes",
    "migraine", "asthma", "infection", "cancer", "cold", "flu", "skin",
    "itch", "itching", "nausea", "diarrhea", "vomiting", "sore throat",
    "blood sugar", "heart rate",
)
_RECORD_TERMS = (
    "my ", "my allergy", "my allergies", "prescription", "doctor prescribed",
    "doctor prescribe", "doctor gave", "doctor said", "doctor told", "doctor say",
    "what did the doctor",
    "medical record", "my history", "my records", "consultation",
    "follow-up", "follow up", "appointment", "instruction",
)
_COMBINATION = re.compile(
    r"\b(?:along with|together with|combine|combined|mix|mixing|same time|on top of|alongside|interact|interaction)\b",
    re.IGNORECASE,
)
ASK_CARE_TEAM_MARKER = "[[ASK_CARE_TEAM]]"
VOICE_RESPONSE_STYLE = (
    "Use a warm, human front-desk tone with a brief empathetic opening when appropriate. Summarize records in plain language; "
    "never read chart text or jargon verbatim. Keep replies to two or three short spoken sentences and 45 words maximum, "
    "preserve clear high-priority care-team guidance, and ask at most one follow-up question."
)
_NOT_COVERED = re.compile(
    r"\b(?:not|no|isn't|doesn't|don't|only (?:says|notes|lists|mentions|includes)|nothing|unclear|unable|cannot|can't|depends)\b|n't\b",
    re.IGNORECASE,
)
_WORRY = re.compile(
    r"\b(?:worried|worry|worrying|scared|afraid|anxious|nervous|hurts?|hurting|painful|in pain|getting worse|worse|bothering|"
    r"uncomfortable|not going away|won't go away)\b",
    re.IGNORECASE,
)
_PERSONAL_ACTION = re.compile(
    r"\b(?:can|may|should|is it safe|is it okay|is it ok)\b.{0,100}"
    r"\b(?:apply|use|take|stop|continue|combine|mix|increase|reduce|skip|clean|wash|"
    r"double|change|exercise|eat|drink|buy|purchase|switch|substitute|replace)\b",
    re.IGNORECASE,
)
_FOLLOWUP_DURATION = re.compile(
    r"\b(?:(?:follow[\s-]?up|review|revisit|return|come back|come again|contact|see|visit)\b[^.!?]{0,100}?"
    r"\b(after|in|within)\s+((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"\s+(?:days?|weeks?|months?))|"
    r"\b(after|in|within)\s+((?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"\s+(?:days?|weeks?|months?))\b[^.!?]{0,80}?\b(?:follow[\s-]?up|review|revisit|return|come back|come again|contact|see|visit)\b)",
    re.IGNORECASE,
)


def _contains_term(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


# "When will I hear back from the doctor / how long will the reply take" asks about the answer to a question the
# patient already sent. It is NOT a question about a consultation follow-up visit.
_WAIT_VERB = re.compile(
    r"\b(?:get(?:ting)? back|hear(?:ing)? (?:back|from)|(?:get|receive|have) (?:a |the |an |my )?(?:reply|response|answer)|"
    r"respon(?:d|se|ds)|repl(?:y|ies|ied)|call(?:s)? (?:me )?back|call ?back|answer(?:s)? (?:me|my))\b"
)
_WAIT_TIMING = re.compile(
    r"\b(?:when|how long|how much time|how soon|how many (?:minutes|hours|days)|what time|how late|take|taking|time|soon|long|wait|waiting)\b"
)
_WAIT_SUBJECT = re.compile(r"\b(?:doctor|doctors|care team|clinician|team|they|him|her|them|hospital|it|aiera|someone|nurse)\b")
_EXPLICIT_REPLY_WORDS = re.compile(r"\b(?:respon(?:d|ds|se|ses)|repl(?:y|ies|ied)|answer(?:s|ed)?)\b", re.IGNORECASE)
_EXPLICIT_FOLLOWUP = (
    "next consultation", "next consult", "next review", "next checkup", "next check-up",
    "follow-up", "follow up", "followup", "next appointment", "next visit", "review date",
    "review visit", "revisit", "come back", "come again", "come for", "appointment", "consultation",
)
_STATUS_ASK = re.compile(
    r"\b(?:did|has|have|was|is|were)\b.{0,40}\b(?:my )?(?:question|request|message|concern|query|ticket)\b.{0,40}"
    r"\b(?:go|gone|sent|send|reach|reached|received|get|got|pass|passed|delivered|reviewed|seen|read)\b|"
    r"\b(?:status|update)\b.{0,30}\b(?:my )?(?:question|request|query|concern|ticket)\b|"
    r"\b(?:has|have|did)\b.{0,15}\b(?:the )?(?:doctor|doctors|care team)\b.{0,25}\b(?:seen|read|reviewed|replied|responded|answered|looked)\b",
)
_CALLBACK_ASK = re.compile(
    r"\b(?:will|would|does|do|is|are|can|could|should)\b.{0,30}\b(?:call|ring|phone|contact|reach|call ?back|get back|ring back)\b"
    r".{0,25}\b(?:me|us|back|again)\b|\b(?:call me|ring me|phone me)\b|\bwill i (?:get|receive) a (?:call|callback|phone call)\b|"
    r"\bwill (?:someone|anyone|somebody)\b.{0,15}\b(?:call|contact|ring)\b",
    re.IGNORECASE,
)
_STATUS_MORE = re.compile(
    r"\b(?:any|what(?:'s| is)|got any) (?:the )?(?:update|updates|news|progress|reply|response)\b|"
    r"\b(?:has|have)\b.{0,12}\b(?:the )?(?:doctor|doctors|anyone|care team|they)\b.{0,20}\b(?:replied|responded|called|answered)\b|"
    r"\bis (?:it|that|my (?:request|question|ticket)) (?:done|sent|open|pending|resolved)\b",
    re.IGNORECASE,
)
# With a request already sent, a bare "how long will it take?" / "what happens now?" is about that request.
_WAIT_ABOUT_TICKET = re.compile(
    r"\bhow (?:long|much time|soon)\b.{0,25}\b(?:will|would|does|is|do|are)\b.{0,15}\b(?:it|this|that|they|he|she|the doctor|the doctors|"
    r"the team|the care team)\b|"
    r"\bhow (?:long|much time|soon)\b.{0,15}\b(?:it|this|that|they)\b.{0,10}\b(?:will|would)\b.{0,10}\b(?:take|be)\b|"
    r"\bhow (?:long|much time|soon)\b.{0,15}\b(?:to wait|until|for (?:a|the) (?:reply|response|answer))\b|"
    r"\bhow long (?:do|should|must) i (?:wait|expect)\b|"
    r"\bwhen (?:will|do|can)\b.{0,25}\b(?:hear|get|know|receive)\b.{0,10}\b(?:back|a reply|a response|an answer|from)\b|"
    r"\bwhen will (?:it|this|that) be (?:done|ready|answered|reviewed)\b|"
    r"\bhow many (?:hours|days|minutes)\b.{0,25}\b(?:will|would)\b.{0,10}\b(?:it|they|the doctor)\b",
    re.IGNORECASE,
)
_WHAT_NEXT = re.compile(r"\bwhat (?:happens|will happen|do i do|should i expect)\b.{0,12}\b(?:now|next|then)\b|\bwhat now\b", re.IGNORECASE)
_CONFIRM_START = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|okay|ok|please|go ahead|do it|absolutely|of course|"
    r"(?:kindly )?(?:inform|tell|notify) (?:my |the )?(?:doctor|care team)|"
    r"let (?:my |the )?(?:doctor|care team) know|"
    r"(?:raise|escalate) (?:the |a )?(?:high[- ]priority )?(?:request|concern|it|this|that))\b",
    re.IGNORECASE,
)
# "Oh, yes, please" is still a yes: hesitation words before the answer are ignored.
LEADING_FILLERS = re.compile(r"^(?:(?:oh|uh+|um+|hm+|ah|er|well|so|alright|all right)\b[\s,.!\-]*)+", re.IGNORECASE)
_CONFIRM_WORDS = re.compile(
    r"^(?:(?:yes|yeah|yep|yup|sure|okay|ok|absolutely|of course|please|kindly|go ahead|do it|and|also|then|"
    r"let (?:my |the )?(?:doctor|care team) know|"
    r"(?:inform|tell|notify) (?:my |the )?(?:doctor|care team)|"
    r"raise (?:the |a )?(?:high[- ]priority )?(?:request|concern|it|this|that)|"
    r"raise (?:it|this|that) as (?:a )?high[- ]priority(?: request)?|"
    r"escalate (?:the )?(?:request|concern|it|this|that)|"
    r"send(?: it| that| this| my question| my concern)?|ask(?: him| her| them| my doctor| the doctor| the care team)?|"
    r"forward(?: it| that)?|pass(?: it| that| this)? on)\b[\s,.\-]*)+",
    re.IGNORECASE,
)


def split_confirmation(text: str) -> tuple[bool, str]:
    """"Yes, please send, and how long will it take?" -> (True, "how long will it take?").
    A bare "Yes please" -> (True, ""). Anything not starting like a yes -> (False, text)."""
    original = re.sub(r"\s+", " ", text or "").strip()
    cleaned = LEADING_FILLERS.sub("", original)
    if not _CONFIRM_START.match(cleaned):
        return False, original
    matched = _CONFIRM_WORDS.match(cleaned)
    rest = cleaned[matched.end():].strip(" ,.-") if matched else ""
    # Two stray words ("yes I do") are still just an agreement; a real follow-up has more to it or is a question.
    if len(rest.split()) < 3 and "?" not in rest:
        rest = ""
    return True, rest


# The patient did not understand or wants it again: explain the same facts differently, never repeat the same words.
_CONFUSED = re.compile(
    r"\b(?:i )?(?:don't|do not|didn't|did not|couldn't|could not) (?:understand|get (?:it|that)|catch (?:that|it)|follow)\b|"
    r"\bwhat do you mean\b|\b(?:can|could) you (?:repeat|say (?:that|it) again|explain|simplify)\b|\bsay (?:that|it) again\b|"
    r"\b(?:i'm|i am|im) (?:confused|lost)\b|\b(?:that's|that is|this is) (?:confusing|not clear|unclear)\b|^(?:pardon|sorry|what|huh)\??$",
    re.IGNORECASE,
)
# "When can I come?" / "can I come now?": a request to visit, not the follow-up advice in the consultation.
_VISIT_REQUEST = re.compile(
    r"\b(?:when|can|could|may|should|how soon)\b.{0,25}\b(?:i )?(?:come|visit|come in|drop in|see (?:the )?doctor|get (?:an )?appointment|"
    r"book(?: an)? appointment|meet (?:the )?doctor)\b",
    re.IGNORECASE,
)
# Words that make a question about buying, swapping or substituting a medicine, not a request to list the prescription.
_SUBSTITUTE = re.compile(
    r"\b(?:buy|purchase|available|brand|brands|another|different|similar|instead|substitute|alternative|equivalent|replace|"
    r"switch|stock|pharmacy|chemist|shop|cheaper|generic)\b",
    re.IGNORECASE,
)
_PRESCRIPTION_LIST = re.compile(
    r"\b(?:what|which|list|tell me|name|remind me|show)\b.{0,50}\b(?:medicines?|medications?|meds|tablets?|pills?|drugs?|prescriptions?|prescribed|prescribe)\b|"
    r"\b(?:medicines?|medications?|meds|tablets?|pills?|drugs?)\b.{0,40}\b(?:did|has|have|was|were|am|are|is)\b.{0,40}\b(?:prescrib\w*|perscrib\w*|given|gave|give|taking|take|on)\b|"
    r"\b(?:what|which)\b.{0,25}\b(?:did|has|have|does|do)\b.{0,25}\b(?:the )?doctor\b.{0,25}\b(?:prescrib\w*|perscrib\w*|give|gave|given|put)\b|"
    r"\bmy (?:medicines?|medications?|prescriptions?|meds)\b"
)


def is_response_wait_question(question: str) -> bool:
    lower = re.sub(r"\s+", " ", question.casefold()).strip()
    if not (_WAIT_VERB.search(lower) and _WAIT_SUBJECT.search(lower)):
        return False
    if _WAIT_TIMING.search(lower):
        return True
    return False


def is_followup_question(question: str) -> bool:
    lower = re.sub(r"\s+", " ", question.casefold()).strip()
    if is_response_wait_question(lower) and not any(term in lower for term in _EXPLICIT_FOLLOWUP):
        return False
    if any(term in lower for term in (
        "follow-up", "follow up", "followup", "next appointment", "next visit", "next consultation", "review date",
        "check back", "come back", "come again", "come for", "review visit", "revisit",
    )):
        return True
    # The loose "when ... doctor" rule is only for short, direct questions; a long rambling utterance that happens to
    # contain "when" is not a follow-up-visit question.
    return bool(
        len(lower.split()) <= 14
        and not _SUBSTITUTE.search(lower)
        and re.search(r"\b(?:when|how soon|how many days|how long|again|next|after how many)\b", lower)
        and re.search(r"\b(?:contact|call|see|visit|doctor|care team|clinician|return|come|review)\b", lower)
    )


_ACKNOWLEDGEMENT = re.compile(
    r"^(?:ok(?:ay)?|alright|all right|got it|understood|i see|i understand|fine|great|good|cool|"
    r"sure|right|makes sense|that(?:'s| is| makes) (?:fine|clear|great|good|all|sense)|"
    r"no(?: thanks| thank you)?|nope|nothing else|that(?:'s| is) all|that will be all|i(?:'m| am) (?:good|fine|done))"
    r"(?:\s+(?:thanks|thank you))?$"
)
_CLOSING = re.compile(r"\b(?:bye|goodbye|good bye|have a (?:good|nice) day)\b")
_THANKS = re.compile(r"\b(?:thanks|thank you|thankyou|appreciate it)\b")
_GREETING = re.compile(r"\b(?:hello|hi|hey|good (?:morning|afternoon|evening))\b")
_PRESENCE = re.compile(
    r"\b(?:(?:in)?audible|hear me|(?:can|could) you hear(?: me)?|do you hear me|are you there|is anyone there|"
    r"sound(?:s)? (?:okay|ok|good|fine|clear)|(?:(?:the|my) )?(?:mic|microphone)(?: is)? "
    r"(?:working|okay|ok|good|fine|on))\b"
)


_SMALLTALK = {
    "presence": ["Yes, I can hear you. What would you like help with?", "I can hear you fine. How can I help?", "Yes, I'm here. What do you need?"],
    "closing": ["Take care. You can call again anytime if you need anything.", "Take care, and call again whenever you need.", "Goodbye for now, and look after yourself."],
    "done": ["Alright. Take care, and call again if you need anything.", "Okay, take care. We're here if you need us.", "Alright then, take care."],
    "ack": ["Alright. Is there anything else I can help with?", "Okay. Let me know if there's anything else.", "Sure. What else can I do for you?"],
    "thanks": ["You're welcome. Is there anything else I can help with?", "Happy to help. Anything else?", "Of course. Let me know if you need anything else."],
    "greeting": ["Hello, how can I help you today?", "Hi there, what can I help you with?", "Hello, what can I help you with?"],
}


def vary(options: list[str], seed: int = 0) -> str:
    """Pick a wording by the turn number, so consecutive turns never repeat the same line."""
    return options[int(seed) % len(options)]


def conversational_reply(question: str, seed: int = 0, patient_name: str = "") -> str | None:
    """Short natural reply for greetings, thanks and acknowledgements; never raises a ticket. The wording varies from
    turn to turn."""
    lower = re.sub(r"[^a-z' ]+", " ", question.casefold())
    lower = re.sub(r"\s+", " ", lower).strip()
    if _PRESENCE.search(lower):
        if patient_name.strip():
            return f"Yes, I can hear you clearly, {patient_name.strip()}. How can I help you today?"
        return vary(_SMALLTALK["presence"], seed)
    if _CLOSING.search(lower):
        return vary(_SMALLTALK["closing"], seed)
    if _ACKNOWLEDGEMENT.match(lower):
        if lower.startswith(("no", "nothing", "that's all", "that is all", "that will be all", "i'm done", "i am done")):
            return vary(_SMALLTALK["done"], seed)
        return vary(_SMALLTALK["ack"], seed)
    if _THANKS.search(lower) and len(lower.split()) <= 6:
        return vary(_SMALLTALK["thanks"], seed)
    if _GREETING.search(lower) and len(lower.split()) <= 5:
        if patient_name.strip():
            return f"Hello, {patient_name.strip()}, how can I help you today?"
        return vary(_SMALLTALK["greeting"], seed)
    return None


def ticket_ack(urgent: bool, seed: int = 0) -> str:
    """Said when a doctor request has just been created; the wording follows the priority."""
    if urgent:
        return vary(["Done, I've raised this as a high-priority request.", "I've marked this high priority and sent it to your doctor's team."], seed)
    return vary(["Done, I've passed this to your doctor's team.", "All set, your doctor's team has it now.", "I've sent that to your doctor's team."], seed)


_GENERIC_FORMS = {"tablet", "tablets", "lotion", "cream", "syrup", "capsule", "ointment", "drops", "gel"}


def mentions_known_medicine(lower: str, names: list[Any]) -> bool:
    """True when the question names a medicine the patient is prescribed, tolerating speech-recognition spelling."""
    tokens = re.findall(r"[a-z]{4,}", lower)
    for name in names:
        for part in re.findall(r"[a-z]{4,}", str(name or "").casefold()):
            if part in _GENERIC_FORMS:
                continue
            if difflib.get_close_matches(part, tokens, n=1, cutoff=0.8):
                return True
    return False


def _has_escalation(context: dict[str, Any] | None) -> bool:
    """A request exists (sent), or one is waiting for the patient's yes (pending offer)."""
    return bool(context and (context.get("escalations") or context.get("pending_offer")))


# The retrieval question may carry a "[Previously discussed prescription: ...]" note so a follow-up knows which medicine it
# means. It is not something the patient said, so agreement detection must ignore it.
_RETRIEVAL_NOTE = re.compile(r"\s*\[previously discussed prescription:[^\]]*\]\s*$", re.IGNORECASE)


def classify_intent(question: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
    lower = re.sub(r"\s+", " ", question.casefold()).strip()
    urgency = assess_urgency(lower)
    if urgency == "Critical":
        return {"intent": "emergency", "needs_records": False, "needs_knowledge": False, "requires_judgment": True}
    if conversational_reply(lower) is not None:
        return {"intent": "smalltalk", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}
    if _CONFUSED.search(lower):
        return {"intent": "repeat_request", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}
    if urgency:
        return {"intent": "new_symptom", "severity": urgency, "needs_records": False, "needs_knowledge": False, "requires_judgment": True}
    # Agreement ("yes, please send"), optionally with a question attached ("... and how long will it take?").
    confirmed, rest = split_confirmation(_RETRIEVAL_NOTE.sub("", lower))
    if confirmed:
        if not rest:
            return {"intent": "confirmation", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}
        inner = classify_intent(rest, context)
        return {**inner, "rest": rest, "confirmed": True}
    explicit_followup = any(term in lower for term in _EXPLICIT_FOLLOWUP)
    # How long until the doctor answers the question I already sent? Context decides what is meant.
    if is_response_wait_question(lower) and not explicit_followup:
        if _has_escalation(context) or _EXPLICIT_REPLY_WORDS.search(lower):
            return {"intent": "response_timeline", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}
        return {"intent": "ambiguous", "needs_records": False, "needs_knowledge": False, "requires_judgment": False,
                "clarify_kind": "timing"}
    if _VISIT_REQUEST.search(lower) and not explicit_followup and not re.search(r"\b(?:back|follow|review|again)\b", lower):
        return {"intent": "visit_request", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}
    if _has_escalation(context) and not explicit_followup and (_WAIT_ABOUT_TICKET.search(lower) or _WHAT_NEXT.search(lower)):
        intent = "escalation_status" if _WHAT_NEXT.search(lower) else "response_timeline"
        return {"intent": intent, "needs_records": False, "needs_knowledge": False, "requires_judgment": False}
    if _CALLBACK_ASK.search(lower) and _has_escalation(context) and not explicit_followup:
        return {"intent": "callback_question", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}
    if (_STATUS_ASK.search(lower) or _STATUS_MORE.search(lower)) and _has_escalation(context):
        return {"intent": "escalation_status", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}
    # "What medicines did the doctor prescribe?" is a short list request. A long, rambling utterance that happens to
    # contain "prescribed", or one about buying / swapping a brand, is a different question and goes to the answer model.
    if (_PRESCRIPTION_LIST.search(lower) and not _PERSONAL_ACTION.search(lower) and not _SUBSTITUTE.search(lower)
            and len(lower.split()) <= 14):
        return {"intent": "prescription_list", "needs_records": True, "needs_knowledge": False, "requires_judgment": False}
    if is_followup_question(lower):
        return {"intent": "followup_question", "needs_records": True, "needs_knowledge": False, "requires_judgment": False}
    if re.search(r"\b(?:talk|speak|connect|call|need|want)\b.{0,35}\b(?:doctor|clinician|care team)\b", lower) or re.search(
        r"\b(?:doctor|clinician|care team)\s+please\b", lower
    ):
        return {"intent": "doctor_request", "needs_records": True, "needs_knowledge": False, "requires_judgment": True}
    # "When should I take it / how many days" asks for the prescribed schedule, which the record answers; it is not
    # a request to change the medicine.
    schedule_question = bool(re.search(r"\b(?:when|what time|how (?:many|long|often|much)|which)\b", lower))
    change_terms = tuple(
        term for term in _MEDICATION_CHANGE_TERMS if not (schedule_question and term in ("should i take", "what dose"))
    )
    if _contains_term(lower, change_terms):
        return {"intent": "medication_change", "needs_records": True, "needs_knowledge": False, "requires_judgment": True}

    personal_action = bool(_PERSONAL_ACTION.search(lower))
    medication_safety_question = any(term in lower for term in (
        "safe for me", "is it safe", "is this safe", "will this interact",
        "side effect for me", "allergic to this",
    ))
    names_prescribed_medicine = mentions_known_medicine(lower, (context or {}).get("medicines", []))
    medication_question = _contains_term(lower, (
        "medicine", "medication", "prescription", "tablet", "pill",
        "ointment", "lotion", "calamine", "cream", "moisturizer",
        "drug", "dose", "dosage", "prescrib",
    )) or names_prescribed_medicine
    medical_question = medication_question or _contains_term(lower, _MEDICAL_TERMS) or personal_action
    # A question about a medicine the patient is prescribed is a question about their own prescription.
    needs_records = _contains_term(lower, _RECORD_TERMS) or personal_action or medication_safety_question or names_prescribed_medicine
    knowledge_question = any(term in lower for term in (
        "what is", "what are", "what does", "what do", "side effect",
        "effect", "interact", "why do i take",
    ))
    needs_knowledge = not re.search(r"\b(?:clean|wash)\b", lower) and (
        (medication_question and (personal_action or knowledge_question or medication_safety_question)) or (
            medical_question and any(term in lower for term in (
                "what is", "what are", "why", "cause", "side effect", "effect",
                "symptom", "rash", "fever", "pain", "allergy",
            ))
        )
    )
    if medical_question:
        return {
            "intent": "personal_medication" if personal_action and medication_question else "medical_question",
            "needs_records": needs_records,
            "needs_knowledge": needs_knowledge,
            "requires_judgment": personal_action or medication_safety_question or any(term in lower for term in (
                "why do i have", "what is causing", "what caused my", "diagnose",
            )),
        }
    return {"intent": "out_of_scope", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}


_LLM_INTENTS = {
    "response_timeline": {"needs_records": False, "needs_knowledge": False, "requires_judgment": False},
    "callback_question": {"needs_records": False, "needs_knowledge": False, "requires_judgment": False},
    "escalation_status": {"needs_records": False, "needs_knowledge": False, "requires_judgment": False},
    "prescription_list": {"needs_records": True, "needs_knowledge": False, "requires_judgment": False},
    "followup_question": {"needs_records": True, "needs_knowledge": False, "requires_judgment": False},
    "medical_question": {"needs_records": True, "needs_knowledge": False, "requires_judgment": False},
    "doctor_request": {"needs_records": True, "needs_knowledge": False, "requires_judgment": True},
}
CLARIFY_TIMING = (
    "Do you mean how long the doctor will take to reply to your question, "
    "or when your next consultation is?"
)


def _interpret_with_llm(state: PatientVoiceState, question: str):
    """Keywords found nothing (or were unsure). Let the language model read the question in the context of the
    conversation. It may only choose from a fixed set of intents or ask one short clarifying question."""
    interpret = state.get("classify_with_llm")
    if not interpret:
        return None
    try:
        decision = interpret(state["question"])
    except Exception:
        return None
    if not isinstance(decision, dict):
        return None
    intent = str(decision.get("intent", "")).strip()
    if intent == "clarify":
        clarification = str(decision.get("clarification") or "").strip()
        if clarification and not (state.get("context") or {}).get("clarified"):
            return {"intent": "ambiguous", "needs_records": False, "needs_knowledge": False,
                    "requires_judgment": False, "reply": clarification[:240], "clarify_kind": "llm"}
        return None
    if intent in ("response_timeline", "callback_question", "escalation_status") and not _has_escalation(state.get("context")):
        return None   # never answer about a ticket that does not exist
    if intent in _LLM_INTENTS:
        return {"intent": intent, **_LLM_INTENTS[intent]}
    return None


_CONSULTATION_WORDS = re.compile(
    r"\b(?:consultation|consultations|appointment|visit|follow[\s-]?up|check[\s-]?up|review|come back|see him|next)\b", re.IGNORECASE,
)


def resolve_pending_clarification(pending: dict[str, Any], answer: str) -> dict[str, Any] | None:
    """The patient answered a clarification question: turn the answer into the intent it chose. Never asks again; a
    bare "yes" accepts the first option that was offered."""
    if pending.get("kind") != "timing":
        return None
    if _CONSULTATION_WORDS.search(answer) and not _EXPLICIT_REPLY_WORDS.search(answer):
        return {"intent": "followup_question", "needs_records": True, "needs_knowledge": False, "requires_judgment": False}
    return {"intent": "response_timeline", "needs_records": False, "needs_knowledge": False, "requires_judgment": False}


def _classify(state: PatientVoiceState):
    question = state.get("retrieval_question", state["question"]).strip()
    context = state.get("context")
    # An emergency is never read as the answer to an earlier clarification question.
    if assess_urgency(state["question"]) == "Critical":
        return {"intent": "emergency", "needs_records": False, "needs_knowledge": False, "requires_judgment": True}
    pending = (context or {}).get("pending_clarification")
    if pending:
        # Resolve the answer against what was asked before interpreting it on its own.
        resolved = resolve_pending_clarification(pending, state["question"])
        if resolved:
            return {**resolved, "retrieval_question": pending.get("question") or question}
        # A model-asked clarification: read the original question together with the answer, and do not ask again.
        question = f"{pending.get('question', '')} {state['question']}".strip()
        context = {**(context or {}), "clarified": True}
        state = {**state, "context": context}
    classified = classify_intent(question, context)
    update: dict[str, Any] = {}
    if classified.get("rest"):
        # "Yes please send, and how long will it take?": the second half is the question to answer now.
        update["retrieval_question"] = classified.pop("rest")
        classified.pop("confirmed", None)
        question = update["retrieval_question"]
    # Clear ticket actions and status questions never need a model call: skip the interpreter for them.
    if classified["intent"] in ("out_of_scope", "ambiguous") and not classified.get("reply"):
        interpreted = _interpret_with_llm(state, question)
        if interpreted:
            classified = interpreted
    if classified["intent"] == "smalltalk":
        return {**update, **classified,
                "reply": conversational_reply(
                    question,
                    int((context or {}).get("variant_seed", 0)),
                    state.get("patient_name", ""),
                ) or "What would you like help with?"}
    if classified["intent"] == "ambiguous":
        return {**update, **classified, "reply": classified.get("reply") or CLARIFY_TIMING}
    if classified["intent"] == "out_of_scope":
        return {
            **update,
            **classified,
            "reply": "I can help with your visit records, prescriptions and general health questions. What would you like to know?",
        }
    return {**update, **classified}


def _route_after_classification(state: PatientVoiceState):
    if state.get("reply"):
        return "finish"
    if state["intent"] in ("emergency", "response_timeline", "escalation_status", "callback_question", "confirmation",
                           "new_symptom", "visit_request"):
        return "safety_check"
    return "retrieve_records"


def _retrieve_records(state: PatientVoiceState):
    if not state.get("needs_records"):
        return {"records": []}
    records = state["retrieve_records"](
        state.get("retrieval_question", state["question"]),
        state.get("patient_name", ""),
    )
    return {"records": records}


def _route_after_records(state: PatientVoiceState):
    return "retrieve_knowledge" if state.get("needs_knowledge") else "safety_check"


def _retrieve_knowledge(state: PatientVoiceState):
    return {"sources": state["retrieve_knowledge"](
        state.get("retrieval_question", state["question"]),
        state.get("records", []),
    )}


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


_VISIT_SYMPTOM_LABELS = (
    (re.compile(r"\bitch(?:ing|y|iness)?\b", re.IGNORECASE), "itching"),
    (re.compile(r"\bredness\b", re.IGNORECASE), "redness"),
    (re.compile(r"\brash(?:es)?\b", re.IGNORECASE), "rash"),
    (re.compile(r"\bswell(?:ing|ed)?\b", re.IGNORECASE), "swelling"),
    (re.compile(r"\bbleed(?:ing)?\b", re.IGNORECASE), "bleeding"),
    (re.compile(r"\b(?:pain|painful|ache|aching)\b", re.IGNORECASE), "pain"),
    (re.compile(r"\bfever\b", re.IGNORECASE), "fever"),
    (re.compile(r"\b(?:irritation|irritated)\b", re.IGNORECASE), "skin irritation"),
    (re.compile(r"\b(?:burning|burns)\b", re.IGNORECASE), "burning"),
    (re.compile(r"\b(?:dryness|dry skin)\b", re.IGNORECASE), "dry skin"),
    (re.compile(r"\b(?:cough|coughing)\b", re.IGNORECASE), "cough"),
    (re.compile(r"\bheadache\b", re.IGNORECASE), "headache"),
)
_VISIT_BODY_AREAS = (
    (re.compile(r"\b(?:right |left |both )?legs?\b", re.IGNORECASE), "leg"),
    (re.compile(r"\b(?:right |left |both )?feet?\b", re.IGNORECASE), "foot"),
    (re.compile(r"\b(?:right |left |both )?arms?\b", re.IGNORECASE), "arm"),
    (re.compile(r"\b(?:right |left |both )?hands?\b", re.IGNORECASE), "hand"),
    (re.compile(r"\b(?:lower |upper )?back\b", re.IGNORECASE), "back"),
    (re.compile(r"\bstomach\b", re.IGNORECASE), "stomach"),
    (re.compile(r"\bchest\b", re.IGNORECASE), "chest"),
    (re.compile(r"\bthroat\b", re.IGNORECASE), "throat"),
    (re.compile(r"\b(?:right |left )?eyes?\b", re.IGNORECASE), "eye"),
    (re.compile(r"\b(?:right |left )?ears?\b", re.IGNORECASE), "ear"),
)


def _summarize_visit_reason(value: Any) -> str | None:
    """Reduce a chart reason to a safe, short spoken symptom label; never echo the database field."""
    text = _clean(value).casefold()
    if not text:
        return None
    symptom_matches = sorted(
        (match.start(), label)
        for pattern, label in _VISIT_SYMPTOM_LABELS
        if (match := pattern.search(text))
    )
    if not symptom_matches:
        return None
    symptoms = list(dict.fromkeys(label for _, label in symptom_matches))[:2]
    area_matches = [
        (match.start(), match.group(0).strip())
        for pattern, label in _VISIT_BODY_AREAS
        if (match := pattern.search(text))
    ]
    area = min(area_matches, key=lambda match: match[0])[1] if area_matches else None
    if area:
        area = re.sub(r"\blegs?\b", "leg", area, flags=re.IGNORECASE)
        area = re.sub(r"\bfeet\b", "foot", area, flags=re.IGNORECASE)
        area = re.sub(r"\bhands\b", "hand", area, flags=re.IGNORECASE)
        area = re.sub(r"\barms\b", "arm", area, flags=re.IGNORECASE)
    if len(symptoms) > 1:
        summary = " and ".join(symptoms)
        return f"{summary} on {area}" if area else summary
    return f"{area} {symptoms[0]}" if area else symptoms[0]


def describe_prescription(record: dict[str, Any]) -> str:
    """One spoken description built only from the structured prescription fields; anything missing is named."""
    name = _clean(record.get("medication") or record.get("title")) or "a medicine"
    dosage = _clean(record.get("dosage"))
    frequency = _clean(record.get("frequency"))
    duration = _clean(record.get("duration"))
    instructions = _clean(record.get("instructions")).rstrip(".")
    pieces = [piece for piece in (dosage, frequency) if piece]
    if duration:
        pieces.append(duration if re.match(r"(?:for|until|till|x)\b", duration, re.IGNORECASE) else f"for {duration}")
    if instructions:
        pieces.append(instructions)
    missing = [label for label, value in (("dosage", dosage), ("frequency", frequency), ("duration", duration)) if not value]
    if not instructions and len(missing) == 3:
        missing.append("instructions")
    text = f"{name}" + (f", {', '.join(pieces)}" if pieces else "")
    if missing:
        listed = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + f" or {missing[-1]}"
        text += f", with no {listed} recorded"
    return text


def prescription_list_reply(records: list[dict[str, Any]]) -> str | None:
    prescriptions = [record for record in records if record.get("type") == "Prescription"]
    if not prescriptions:
        return None
    if len(prescriptions) == 1:
        return f"Your doctor prescribed {describe_prescription(prescriptions[0])}."
    described = ". ".join((lambda text: text[:1].upper() + text[1:])(describe_prescription(item)) for item in prescriptions)
    return f"Your doctor prescribed {len(prescriptions)} medicines. {described}."


def _new_symptom_reply(state: PatientVoiceState) -> dict[str, Any]:
    """A new or worsening symptom: advise seeing the doctor, compare with the last consultation, and ask the patient
    to confirm a request that is raised with the right priority (High for bleeding, swelling, pus, fever...)."""
    context = state.get("context") or {}
    severity = state.get("severity") or "High"
    last = context.get("last_consultation") or {}
    basis = _summarize_visit_reason(last.get("reason") or last.get("diagnosis"))
    since = (
        f"Since this is new compared with your last visit for {basis}, "
        if basis else "Since this is worth checking, "
    )
    seed = int(context.get("variant_seed", 0))
    opener = vary(["I'm sorry you're dealing with that.", "That sounds uncomfortable, and I'm sorry.", "I'm sorry to hear that."], seed)
    if severity == "High":
        ask = vary(["Shall I raise this as a high-priority request?", "Shall I mark this high priority and send it to your care team?"], seed)
        reply = f"{opener} {since}please see your doctor soon to have it checked. {ask}"
    else:
        reply = f"{opener} {since}it's best to let your doctor know. Shall I send this to your care team?"
    return {
        "reply": reply,
        "escalation_offer": {
            "reason": f"New or worsening symptom reported by the patient: {state.get('question', '')}"[:200],
            "priority": severity,
            "department": "OP Clinical Team",
            "consultation_id": state.get("consultation_id"),
        },
    }


def _escalation_reply(state: PatientVoiceState) -> dict[str, Any]:
    """Answers about a request that already exists (status, how long, will they call) from the structured ticket
    state only. Nothing here asks the patient to create a ticket that exists, and no time is ever invented."""
    context = state.get("context") or {}
    items = context.get("escalations") or []
    intent = state["intent"]
    if not items and context.get("pending_offer"):
        note = context.get("response_time_note")
        return {"reply": "I haven't sent it to your doctor yet. Once it's sent, we'll call you back when they reply, "
                         "though I can't give an exact time. Shall I send it now?"}
    if not items:
        if intent == "confirmation":
            return {"reply": "I'm not sure which question you'd like me to pass on. What would you like to ask your doctor?"}
        return {"reply": "No question has been sent to your doctor yet. What would you like to ask them?"}
    open_items = [item for item in items if item.get("status") not in ("Resolved", "Closed")]
    latest = (open_items or items)[0]
    status = str(latest.get("status") or "Open").lower()
    callback = latest.get("callback") or {}
    callback_status = callback.get("status")

    if latest.get("has_response") and latest.get("delivered"):
        return {"reply": f"Your doctor has already replied to your request, and I shared it with you on this call."}
    if latest.get("has_response"):
        if callback_status in ("Pending", "Ringing"):
            return {"reply": f"Your doctor has replied to your request, and we're calling you now."}
        if callback_status == "Scheduled":
            return {"reply": f"Your doctor has replied to your request. We missed you, and a retry call is already scheduled."}
        if callback_status == "Not Answered":
            return {"reply": f"Your doctor has replied to your request, but we couldn't reach you. Please call the hospital to hear it."}
        return {"reply": f"Your doctor has replied to your request. We'll call you to share it."}

    note = context.get("response_time_note")
    if intent == "callback_question":
        reply = f"Yes. Once your doctor replies, we'll call you back on your registered number."
    elif intent == "confirmation":
        reply = f"Your request is already with your care team ({status}), so there's nothing more to send."
    elif intent == "escalation_status":
        reply = f"Your request has reached your care team and is {status}, awaiting doctor review."
        if context.get("repeat_question"):
            reply = "There's no change yet. It's still with your doctor, and we'll call you as soon as they reply."
    elif context.get("repeat_question"):
        reply = "It's still awaiting your doctor's review, and I don't have an exact time yet. We'll call you once they reply."
    else:
        reply = f"Your request is {status}, awaiting doctor review. I can't give an exact time, and we'll call you back once they reply."
        if note:
            reply = f"Your request is {status}. {note} I can't promise an exact time, and we'll call you back once they reply."
    return {"reply": reply}


def _offer(state: PatientVoiceState, reason: str, priority: str = "Medium", department: str = "OP Clinical Team"):
    lowered = reason.casefold()
    if "medication change" in lowered:
        reply = "I can't recommend changing your medication."
    elif "doctor" in lowered and "requested" in lowered:
        reply = "Of course, your doctor can help with that."
    elif "follow-up" in lowered:
        reply = "I don't see a follow-up date in your records."
    elif "not found" in lowered:
        reply = "I don't see that in your records."
    elif "reference" in lowered:
        reply = "I couldn't find a reliable source for that."
    elif "does not specify" in lowered:
        reply = "Your prescription doesn't cover that."
    else:
        reply = "That depends on your condition, so your doctor should decide."
    if _WORRY.search(state.get("retrieval_question", state["question"])) and "emergency" not in lowered:
        reply = f"I'm sorry you're dealing with that. {reply}"
    return {
        "reply": reply,
        "escalation_offer": {
            "reason": reason,
            "priority": priority,
            "department": department,
            "consultation_id": state.get("consultation_id"),
        },
    }


def _safety_check(state: PatientVoiceState):
    intent = state["intent"]
    if intent == "emergency":
        return {
            "reply": "This could be an emergency. Call 112 now or go to the nearest emergency department. Ask someone nearby to stay with you; do not wait for a reply here.",
            "escalation_offer": {
                "reason": "Possible emergency symptoms",
                "priority": "Critical",
                "department": "Emergency",
                "consultation_id": state.get("consultation_id"),
            },
        }
    if intent in ("response_timeline", "escalation_status", "callback_question", "confirmation"):
        return _escalation_reply(state)
    if intent == "new_symptom":
        return _new_symptom_reply(state)
    if intent == "visit_request":
        context = state.get("context") or {}
        urgent = any(
            item.get("priority") in ("High", "Critical") and item.get("status") not in ("Resolved", "Closed")
            for item in context.get("escalations", [])
        ) or ((context.get("pending_offer") or {}).get("offer", {}).get("priority") in ("High", "Critical"))
        if urgent:
            return {"reply": "You can come in right away, or check with the front desk to arrange an appointment."}
        return {"reply": "You can check with the front desk to arrange an appointment."}
    if intent == "prescription_list":
        reply = prescription_list_reply(state.get("records", []))
        if reply:
            return {"reply": reply}
        return _offer(state, "Requested prescription was not found in approved patient records")
    if intent == "doctor_request":
        return _offer(state, "Patient requested doctor assistance")
    if intent == "medication_change":
        return _offer(state, "Medication change request", "High")
    if intent == "followup_question":
        for record in state.get("records", []):
            if record.get("type") not in ("Approved consultation", "Doctor-approved follow-up"):
                continue
            match = _FOLLOWUP_DURATION.search(record.get("details", ""))
            if match:
                preposition = match.group(1) or match.group(3)
                duration = match.group(2) or match.group(4)
                return {"reply": f"Your doctor advised you to follow up {preposition} {duration}."}
        scheduled = next(
            (record for record in state.get("records", [])
             if record.get("type") == "Doctor-approved follow-up" and str(record.get("date") or "").strip()),
            None,
        )
        if scheduled:
            instruction = str(scheduled.get("details") or "").strip().rstrip(".")
            when = str(scheduled["date"]).strip()
            return {"reply": f"Your follow-up is scheduled for {when}." + (f" {instruction}." if instruction else "")}
        return _offer(state, "No approved follow-up timing was found in the patient record")

    records = state.get("records", [])
    sources = state.get("sources", [])
    question = state.get("retrieval_question", state["question"]).casefold()
    if intent == "personal_medication":
        # How to use the patient's own prescribed medicine is answered by the model from the approved record,
        # in the style rules of the answer prompt. Safety stays deterministic: a request to combine or add another
        # medicine, or no matching prescription at all, goes to the care team instead of being answered.
        question = state.get("retrieval_question", state["question"]).casefold()
        has_prescription = any(record["type"] == "Prescription" for record in records)
        if has_prescription and not _COMBINATION.search(question):
            return {}
        return _offer(state, "Patient-specific medication guidance requires clinical review", "High")

    if intent == "medical_question":
        if state.get("needs_records") and not records:
            return _offer(state, "Requested information was not found in approved patient records")
        if state.get("needs_knowledge") and not sources and not records:
            if not state.get("requires_judgment"):
                # A plain general question with no reference found: say so, don't open a doctor request.
                return {"reply": "I couldn't find a reliable source for that. Could you rephrase it, or tell me which medicine or condition you mean?"}
            return _offer(state, "Reliable medical reference information was unavailable")
        if state.get("requires_judgment"):
            return _offer(state, "Question requires clinical judgment", "High")
    return {}


def _route_after_safety(state: PatientVoiceState):
    return "finish" if state.get("reply") else "generate_answer"


def _generate_answer(state: PatientVoiceState):
    generated = state["generate_answer"](
        state["question"],
        state.get("records", []),
        state.get("sources", []),
        state.get("language", "English"),
    )
    if isinstance(generated, tuple):
        reply, provider = generated
    else:
        reply, provider = generated, "Groq"
    reply = re.sub(r"[   ]", " ", reply)
    result: dict[str, Any] = {"reply": reply, "provider": provider}
    if ASK_CARE_TEAM_MARKER in reply:
        result["reply"] = reply.replace(ASK_CARE_TEAM_MARKER, "").strip()
    if ASK_CARE_TEAM_MARKER in reply and _NOT_COVERED.search(result["reply"]):
        # The model said the record does not answer this (or it needs the doctor's judgement): offer the care team.
        # A complete answer that merely carries the marker by mistake is not turned into a doctor request.
        result["escalation_offer"] = {
            "reason": "The approved patient record does not answer the patient's question",
            "priority": "Medium",
            "department": "OP Clinical Team",
            "consultation_id": state.get("consultation_id"),
        }
    return result


def _build_graph():
    graph = StateGraph(PatientVoiceState)
    graph.add_node("classify_intent", _classify)
    graph.add_node("retrieve_patient_records", _retrieve_records)
    graph.add_node("retrieve_medical_knowledge", _retrieve_knowledge)
    graph.add_node("safety_check", _safety_check)
    graph.add_node("generate_answer", _generate_answer)
    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        _route_after_classification,
        {"finish": END, "safety_check": "safety_check", "retrieve_records": "retrieve_patient_records"},
    )
    graph.add_conditional_edges(
        "retrieve_patient_records",
        _route_after_records,
        {"retrieve_knowledge": "retrieve_medical_knowledge", "safety_check": "safety_check"},
    )
    graph.add_edge("retrieve_medical_knowledge", "safety_check")
    graph.add_conditional_edges(
        "safety_check",
        _route_after_safety,
        {"finish": END, "generate_answer": "generate_answer"},
    )
    graph.add_edge("generate_answer", END)
    return graph.compile()


_patient_voice_graph = _build_graph()


def run_patient_voice_graph(
    question: str,
    *,
    retrieval_question: str | None = None,
    patient_name: str,
    consultation_id: int | None,
    language: str,
    retrieve_records: Callable[[str, str], list[dict[str, Any]]],
    retrieve_knowledge: Callable[[str, list[dict[str, Any]]], list[dict[str, str]]],
    generate_answer: Callable[[str, list[dict[str, Any]], list[dict[str, str]], str], str | tuple[str, str]],
    context: dict[str, Any] | None = None,
    classify_with_llm: Callable[[str], dict[str, Any] | None] | None = None,
) -> PatientVoiceState:
    return _patient_voice_graph.invoke({
        "context": context or {},
        "classify_with_llm": classify_with_llm,
        "question": question,
        "retrieval_question": retrieval_question or question,
        "patient_name": patient_name,
        "consultation_id": consultation_id,
        "language": language,
        "retrieve_records": retrieve_records,
        "retrieve_knowledge": retrieve_knowledge,
        "generate_answer": generate_answer,
    })
