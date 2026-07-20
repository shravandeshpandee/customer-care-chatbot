import re

REQUIRED_FIELDS = {
    "track_order": ["order_id"],
    "cancel_order": ["order_id"],
    "change_order": ["order_id"],
    "track_refund": ["order_id"],
    "get_refund": ["order_id"],
    "check_invoice": ["order_id"],
    "get_invoice": ["order_id"],
    "payment_issue": ["order_id"],
    "recover_password": ["email"]
}

# ======================================================
# Order ID Extraction
# ======================================================
#
# Priority order:
#   1. Explicit keyword context: "order id 12345", "order #12345",
#      "order number: ABC-123" — the keyword is mandatory here so
#      we never grab an unrelated word by accident.
#   2. A "#" immediately followed by an ID-looking token.
#   3. Any standalone token in the message that both (a) is at
#      least 4 characters and (b) contains at least one digit.
#      This catches real IDs mentioned without a keyword, while
#      excluding plain small numbers like "5 days" or "2 items"
#      (too short) and plain words (no digit).
#   4. The whole message, if it's nothing but a bare ID-looking
#      token — covers the case where the user is simply replying
#      to "please provide your order_id" with just the number.

_KEYWORD_PATTERN = re.compile(
    r'order\s*(?:id|number|no\.?)\s*[:#]?\s*([A-Za-z0-9\-]{3,})',
    re.IGNORECASE
)

_HASH_PATTERN = re.compile(r'#\s*([A-Za-z0-9\-]{3,})')

_DIGIT_TOKEN_PATTERN = re.compile(
    r'\b(?=[A-Za-z0-9\-]{4,}\b)(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9\-]{4,}\b'
)

_EMAIL_PATTERN = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+')


def _extract_order_id(query):
    match = _KEYWORD_PATTERN.search(query)
    if match:
        return match.group(1)

    match = _HASH_PATTERN.search(query)
    if match:
        return match.group(1)

    match = _DIGIT_TOKEN_PATTERN.search(query)
    if match:
        return match.group(0)

    stripped = query.strip()
    if re.fullmatch(r'[A-Za-z0-9\-]{3,}', stripped):
        return stripped

    return None


def extract_entities(query):
    entities = {}

    order_id = _extract_order_id(query)
    if order_id:
        entities["order_id"] = order_id

    email_match = _EMAIL_PATTERN.search(query)
    if email_match:
        entities["email"] = email_match.group(0)

    return entities


def check_missing(intent, entities):
    required = REQUIRED_FIELDS.get(intent, [])
    missing = [f for f in required if f not in entities]
    return missing