"""
Run your FastAPI server first (uvicorn main:app --reload), then run this
script against it. Each test targets one of the fixes we made.

    python test_fixes.py

To specifically verify that conversation state survives a server
restart (the actual point of moving from an in-memory dict to
MongoDB), run the persistence test in two halves around a restart:

    python test_fixes.py --persistence pre
    (now stop and restart uvicorn)
    python test_fixes.py --persistence post
"""

import argparse
import requests
import uuid

BASE_URL = "http://127.0.0.1:8000/chat"

# Unique suffix per run so leftover conversation state from a
# previous run can't bleed into this run's results for the main
# test suite below.
RUN_ID = uuid.uuid4().hex[:8]

# Fixed (not randomized) — the persistence test needs the SAME
# user_id across two separate script invocations, one before and
# one after a server restart, so Mongo has to be the thing carrying
# the state across, not this script.
PERSISTENCE_USER_ID = "restart_persistence_test"


def chat(user_id, query):
    resp = requests.post(BASE_URL, json={"user_id": user_id, "query": query})
    resp.raise_for_status()
    return resp.json()


def show(label, result):
    print(f"\n--- {label} ---")
    print(f"intent  : {result.get('intent')}")
    print(f"response: {result.get('response')}")


def run_persistence_test(stage):
    print("=" * 60)
    print("PERSISTENCE TEST: state must survive a server restart")
    print("=" * 60)

    if stage == "pre":
        r = chat(PERSISTENCE_USER_ID, "I want to cancel my order")
        show("Pre-restart (should ask for order_id)", r)
        print("\nNow stop and restart uvicorn, then run:")
        print("  python test_fixes.py --persistence post")

    elif stage == "post":
        r = chat(PERSISTENCE_USER_ID, "54321")
        show(
            "Post-restart (should complete the cancel_order flow using "
            "state remembered from before the restart, NOT treat "
            "'54321' as an unrelated fresh query)",
            r
        )
        if r.get("intent") == "cancel_order" and r.get("sources"):
            print("\nPASS — state survived the restart.")
        else:
            print("\nFAIL — state did not survive the restart as expected. Check the response above.")


def run_full_suite():
    print("=" * 60)
    print("TEST 1: Multi-turn slot accumulation")
    print("(previously: second slot would wipe out the first)")
    print("=" * 60)

    # Use an intent you know requires order_id. Adjust the query below
    # to something your classifier reliably routes to e.g. track_order.
    r = chat(f"test_user_1_{RUN_ID}", "Where is my order?")
    show("Turn 1 (should ask for order_id)", r)

    r = chat(f"test_user_1_{RUN_ID}", "12345")
    show("Turn 2 (provide order_id, should now retrieve+generate)", r)


    print("\n" + "=" * 60)
    print("TEST 2: order_id false-positive guard")
    print("(previously: '5' from '5 days' would be captured as order_id)")
    print("=" * 60)

    r = chat(f"test_user_2_{RUN_ID}", "Where is my order? It has been 5 days")
    show("Should still ask for order_id, NOT treat 5 as the ID", r)


    print("\n" + "=" * 60)
    print("TEST 3: Escape hatch mid slot-filling")
    print("=" * 60)

    r = chat(f"test_user_3_{RUN_ID}", "I want to cancel my order")
    show("Turn 1 (should ask for order_id)", r)

    r = chat(f"test_user_3_{RUN_ID}", "actually never mind")
    show("Turn 2 (should acknowledge cancellation, clear state)", r)

    r = chat(f"test_user_3_{RUN_ID}", "999")
    show("Turn 3 (state should be gone — this should be treated as a fresh, low-signal query, not a leftover order_id)", r)


    print("\n" + "=" * 60)
    print("TEST 4: Topic switch mid slot-filling")
    print("(previously: user would be stuck being asked for order_id forever)")
    print("=" * 60)

    r = chat(f"test_user_4_{RUN_ID}", "I want to track my order")
    show("Turn 1 (should ask for order_id)", r)

    r = chat(f"test_user_4_{RUN_ID}", "how do I reset my password")
    show("Turn 2 (should detect this is a different intent and switch, not demand order_id)", r)


    print("\n" + "=" * 60)
    print("TEST 5: Original query used for retrieval, not the slot value")
    print("(previously: retrieval used '12345' as the search query, not the real question)")
    print("=" * 60)

    r = chat(f"test_user_5_{RUN_ID}", "Can you tell me the status of my delivery?")
    show("Turn 1 (should ask for order_id)", r)

    r = chat(f"test_user_5_{RUN_ID}", "67890")
    show("Turn 2 (final response should be about delivery status, not garbled by searching on '67890')", r)


    print("\n" + "=" * 60)
    print("TEST 6: Irrelevant entity shouldn't block a topic switch")
    print("(previously: mentioning an order number while stuck on")
    print("recover_password's missing 'email' silently blocked the")
    print("switch check, since ANY extracted entity skipped it —")
    print("even one that didn't address what was actually missing)")
    print("=" * 60)

    r = chat(f"test_user_6_{RUN_ID}", "I want to track my order")
    show("Turn 1 (should ask for order_id)", r)

    r = chat(f"test_user_6_{RUN_ID}", "how do I reset my password")
    show("Turn 2 (should switch to recover_password, ask for email)", r)

    r = chat(f"test_user_6_{RUN_ID}", "my order no is 1002")
    show(
        "Turn 3 (mentions an order_id, which is IRRELEVANT to "
        "recover_password's missing email — should switch back to "
        "track_order using order 1002, NOT re-ask for email)",
        r
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--persistence",
        choices=["pre", "post"],
        help="Run only the restart-persistence test, before or after restarting the server"
    )
    args = parser.parse_args()

    if args.persistence:
        run_persistence_test(args.persistence)
    else:
        run_full_suite()