"""Demo caller-number configuration for the registered-number check.

This is a demo: the browser cannot know a caller's real phone number, so the call screen sends a
*simulated* caller ID chosen from the numbers below. The registered number is the contact number
already stored on mock patient 1001; the two unregistered numbers are dummies. Edit this file to
change them. No SMS is ever sent.
"""
import os
import re

# One registered number (the mock patient's own contact number) and two unregistered dummy numbers.
DEMO_CALLER_NUMBERS = [
    {
        "key": "registered",
        # Override locally with AIERA_DEMO_CALLER_NUMBER in backend/.env; never commit a real number.
        "number": os.getenv("AIERA_DEMO_CALLER_NUMBER") or "+91 90000 00011",
        "label": "Registered mobile (demo)",
        # The existing mock patient this number is registered to. The first identifier (Patient ID or
        # OP ID) that matches a patient record is used; the number is stored in that patient's
        # `phone` field when the backend starts.
        "registered_patient_identifiers": ["1001", "281120261001", "1011"],
    },
    {"key": "unregistered_a", "number": "+91 90000 00012", "label": "Unregistered number A (demo)"},
    {"key": "unregistered_b", "number": "+91 90000 00013", "label": "Unregistered number B (demo)"},
]

NOT_REGISTERED_MESSAGE = (
    "Sorry, we couldn't find this phone number in our hospital records. "
    "Please contact the hospital or visit the hospital to register or update your mobile number."
)
ID_NOT_VERIFIED_MESSAGE = "Patient identity could not be verified. Check your ID and registered name."
TOO_MANY_ATTEMPTS_MESSAGE = "Too many unsuccessful attempts. Please call again later or contact the hospital."

MAX_ID_ATTEMPTS = 3
LOCKOUT_SECONDS = 10 * 60


def normalize_number(value: str | None) -> str:
    """Reduce any phone-number spelling to its last ten digits (Indian mobile length)."""
    digits = re.sub(r"\D", "", value or "")
    return digits[-10:] if len(digits) >= 10 else digits


def mask_number(value: str | None) -> str:
    """Log-safe form of a number: only the last four digits."""
    digits = normalize_number(value)
    return f"ending {digits[-4:]}" if len(digits) >= 4 else "unknown number"


def public_demo_numbers():
    return [{"number": item["number"], "label": item["label"]} for item in DEMO_CALLER_NUMBERS]
