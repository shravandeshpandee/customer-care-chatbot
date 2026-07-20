from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from intent import predict_intent
from retrieval import search
from generation import generate_response
from slot_filling import extract_entities, check_missing
from memory import get_state, set_state, clear_state, log_message
from order_lookup import get_order

# ======================================================
# Load Environment Variables
# ======================================================

load_dotenv()

# ======================================================
# FastAPI
# ======================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    user_id: str
    query: str


# ======================================================
# Config
# ======================================================

UNKNOWN_INTENT_THRESHOLD = 0.25

# --------------------------------------------------------
# Topic-switch logic (UPDATED)
# --------------------------------------------------------
# The classifier now returns genuine class probabilities
# (predict_proba) instead of normalized vote-sums, and with
# several intent classes those probabilities often sit well
# below a fixed 0.35 bar even when the classifier is clearly
# right. That was causing legitimate topic switches (e.g.
# "track_order" -> "recover_password") to be silently
# rejected, leaving the user stuck re-answering the old
# flow's missing slot forever.
#
# Instead of one fixed threshold, we now compare the new
# intent's confidence to how confident the classifier is in
# the CURRENT (old, in-progress) intent for this same query.
# If the new intent clearly beats the old one by a margin,
# we switch. MIN_SWITCH_CONFIDENCE is kept as a floor so a
# low-signal/garbage reply can't trigger a switch just
# because it barely edges out an even-lower old-intent score.
SWITCH_MARGIN = 0.05
MIN_SWITCH_CONFIDENCE = 0.15

CANCEL_PHRASES = [
    "nevermind", "never mind", "forget it", "cancel that",
    "stop", "cancel it", "actually never mind"
]


def _is_cancel_request(query):
    lowered = query.lower().strip()
    return any(phrase in lowered for phrase in CANCEL_PHRASES)


# ======================================================
# Logging helper — records both sides of a turn to Mongo and
# returns the response unchanged, so every return statement can
# just be wrapped with this instead of repeating logging logic.
# ======================================================

def _log_turn(user_id, query, result):
    log_message(user_id, "user", query)
    log_message(
        user_id,
        "assistant",
        result.get("response"),
        intent=result.get("intent"),
        confidence=result.get("confidence"),
        sources=result.get("sources")
    )
    return result


# ======================================================
# Shared handler: given a resolved intent, run slot-filling,
# then retrieval + generation if nothing is missing.
# ======================================================

def _handle_intent(user_id, query, intent, confidence, predictions):

    entities = extract_entities(query)
    missing = check_missing(intent, entities)

    if missing:
        set_state(
            user_id,
            {
                "intent": intent,
                "missing": missing,
                "entities": entities,
                "original_query": query
            }
        )
        return _log_turn(user_id, query, {
            "intent": intent,
            "confidence": confidence,
            "response":
                f"To assist you with {intent.replace('_', ' ')}, "
                f"I need the following information: {', '.join(missing)}.",
            "sources": [],
            "predictions": predictions
        })

    docs = search(query, intent)

    order = get_order(entities["order_id"]) if "order_id" in entities else None

    if len(docs) == 0:
        return _log_turn(user_id, query, {
            "intent": intent,
            "confidence": confidence,
            "response": "I couldn't find any relevant information.",
            "sources": [],
            "predictions": predictions
        })

    answer = generate_response(query, docs, entities=entities, order=order)

    return _log_turn(user_id, query, {
        "intent": intent,
        "confidence": confidence,
        "response": answer,
        "sources": docs,
        "predictions": predictions
    })


# ======================================================
# Chat Endpoint
# ======================================================

@app.post("/chat")
def chat(req: QueryRequest):

    user_id = req.user_id
    query = req.query.strip()

    # ==================================================
    # Continue Existing Conversation
    # ==================================================

    state = get_state(user_id)

    if state:

        # Explicit escape hatch — let the user bail out of a
        # stuck slot-filling flow instead of being stuck forever.
        if _is_cancel_request(query):
            clear_state(user_id)
            return _log_turn(user_id, query, {
                "intent": "cancelled",
                "response": "No problem — let me know if there's anything else I can help with.",
                "sources": []
            })

        intent = state["intent"]
        original_query = state["original_query"]

        new_entities = extract_entities(query)

        # Only entities that actually address what THIS intent is
        # still missing count as "a slot reply." Extracting some
        # unrelated entity (e.g. an order_id while we're waiting on
        # an email for recover_password) doesn't make progress on
        # this flow, and previously caused the topic-switch check
        # below to be skipped entirely just because *something* was
        # extracted — even though it was irrelevant.
        missing_fields = state.get("missing", [])
        relevant_new_entities = {
            k: v for k, v in new_entities.items() if k in missing_fields
        }

        # If this message didn't supply anything relevant toward the
        # slots we're waiting on, it might not be a slot reply at
        # all — it could be an unrelated question. Check whether
        # it confidently matches a *different* intent before we
        # keep pestering the user for the old one's missing field.
        if not relevant_new_entities:
            switch_intent, switch_confidence, switch_predictions = predict_intent(query)

            # Confidence the classifier assigns to the CURRENT
            # (in-progress) intent for this same query — our
            # baseline to beat before we abandon that flow.
            current_intent_score = next(
                (p["score"] for p in switch_predictions if p["intent"] == intent),
                0.0
            )

            print(
                f"[switch-check] query={query!r} current_intent={intent} "
                f"current_score={current_intent_score:.4f} "
                f"switch_intent={switch_intent} "
                f"switch_confidence={switch_confidence:.4f}"
            )

            if (
                switch_intent != intent
                and switch_confidence >= MIN_SWITCH_CONFIDENCE
                and switch_confidence > current_intent_score + SWITCH_MARGIN
            ):
                clear_state(user_id)
                return _handle_intent(
                    user_id, query, switch_intent, switch_confidence, switch_predictions
                )

        entities = {**state.get("entities", {}), **new_entities}
        missing = check_missing(intent, entities)

        if missing:
            set_state(
                user_id,
                {
                    "intent": intent,
                    "missing": missing,
                    "entities": entities,
                    "original_query": original_query
                }
            )
            return _log_turn(user_id, query, {
                "intent": intent,
                "response": f"Please provide your {missing[0]}.",
                "sources": []
            })

        clear_state(user_id)

        docs = search(original_query, intent)

        order = get_order(entities["order_id"]) if "order_id" in entities else None

        if len(docs) == 0:
            return _log_turn(user_id, query, {
                "intent": intent,
                "response": "I couldn't find any relevant information.",
                "sources": []
            })

        answer = generate_response(original_query, docs, entities=entities, order=order)

        return _log_turn(user_id, query, {
            "intent": intent,
            "response": answer,
            "sources": docs
        })

    # ==================================================
    # Predict Intent (fresh query)
    # ==================================================

    intent, confidence, predictions = predict_intent(query)

    print("\n==============================")
    print("Intent Prediction")
    print("==============================")
    print(f"Query      : {query}")
    print(f"Intent     : {intent}")
    print(f"Confidence : {confidence:.3f}")

    print("\nTop Intent Votes")

    for p in predictions[:5]:
        print(f"{p['intent']:30s} {p['score']:.4f}")

    print("==============================\n")

    if confidence < UNKNOWN_INTENT_THRESHOLD:
        return _log_turn(user_id, query, {
            "intent": "unknown",
            "confidence": confidence,
            "response": "I'm not sure I understood your request. Could you rephrase it?",
            "sources": [],
            "predictions": predictions
        })

    return _handle_intent(user_id, query, intent, confidence, predictions)