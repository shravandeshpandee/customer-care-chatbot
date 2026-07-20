import os
from datetime import datetime, timezone

from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "chatbot_db")

client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)

try:
    client.admin.command("ping")
    print(f"Connected to MongoDB ({DB_NAME})")
except Exception as e:
    raise RuntimeError(
        "Could not connect to MongoDB. Check MONGO_URI in your .env, "
        "and if you're using Atlas, confirm your IP is whitelisted "
        f"under Network Access. Original error: {e}"
    )

db = client[DB_NAME]
conversations = db["conversations"]

conversations.create_index([("user_id", 1), ("status", 1)])


def _now():
    return datetime.now(timezone.utc)


def _get_active_conversation(user_id):
    return conversations.find_one({"user_id": user_id, "status": "active"})


def _ensure_active_conversation(user_id):
    """
    Returns the active conversation document for this user, creating
    one if it doesn't exist yet. Safe to call repeatedly — only
    inserts on the very first call for a given user.
    """
    conversations.update_one(
        {"user_id": user_id, "status": "active"},
        {
            "$setOnInsert": {
                "user_id": user_id,
                "status": "active",
                "created_at": _now(),
                "messages": [],
                "pending_slot_fill": None
            }
        },
        upsert=True
    )

    return _get_active_conversation(user_id)


# ======================================================
# Slot-filling state
# ======================================================
# Same interface as the old in-memory dict version:
#   get_state(user_id)      -> dict or None
#   set_state(user_id, state)
#   clear_state(user_id)
# main.py does not need to change how it calls these.

def get_state(user_id):
    convo = _get_active_conversation(user_id)

    if not convo:
        return None

    return convo.get("pending_slot_fill")


def set_state(user_id, state):
    _ensure_active_conversation(user_id)

    conversations.update_one(
        {"user_id": user_id, "status": "active"},
        {"$set": {"pending_slot_fill": state, "updated_at": _now()}}
    )


def clear_state(user_id):
    # Only clears the pending slot-fill flag — unlike the old dict
    # version, this does NOT delete the conversation itself, since
    # we're now keeping message history around.
    conversations.update_one(
        {"user_id": user_id, "status": "active"},
        {"$set": {"pending_slot_fill": None, "updated_at": _now()}}
    )


# ======================================================
# Message history
# ======================================================

def log_message(user_id, role, text, intent=None, confidence=None, sources=None):
    _ensure_active_conversation(user_id)

    message = {
        "role": role,
        "text": text,
        "timestamp": _now()
    }

    if intent is not None:
        message["intent"] = intent
    if confidence is not None:
        message["confidence"] = confidence
    if sources is not None:
        message["sources"] = sources

    conversations.update_one(
        {"user_id": user_id, "status": "active"},
        {
            "$push": {"messages": message},
            "$set": {"updated_at": _now()}
        }
    )


def get_history(user_id, limit=50):
    convo = _get_active_conversation(user_id)

    if not convo:
        return []

    return convo.get("messages", [])[-limit:]