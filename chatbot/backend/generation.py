from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def _format_order(order):
    lines = []
    for key, value in order.items():
        if value is None:
            continue
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


def generate_response(query, docs, entities=None, order=None):

    policy_context = "\n\n".join(
        doc["text"]
        for doc in docs
        if doc["source"] == "policy"
    )

    example_context = "\n\n".join(
        doc["text"]
        for doc in docs
        if doc["source"] == "bitext"
    )

    policy_section = policy_context if policy_context else "No relevant policy documents were found."
    example_section = example_context if example_context else "No example responses were found."

    if entities:
        known_info_lines = "\n".join(
            f"- {key}: {value}" for key, value in entities.items()
        )
        known_info_section = (
            f"The user has ALREADY provided the following information "
            f"during this conversation. Do not ask for it again:\n"
            f"{known_info_lines}"
        )
    else:
        known_info_section = "No additional information has been collected yet."

    # Real, order-specific facts (status, dates, tracking number,
    # whether it's still eligible for cancellation) looked up from the
    # mock orders store. This is what makes answers concrete rather
    # than generic policy text — e.g. "your order shipped on July 15
    # and is no longer cancellable" instead of "orders can be
    # cancelled before shipment."
    if "order_id" in (entities or {}):
        if order:
            order_section = (
                "The following are the REAL, CURRENT details for this "
                "specific order. Use these facts directly when answering "
                "— they are authoritative for anything specific to this "
                "order (status, dates, tracking, cancellation "
                "eligibility). The POLICIES section explains the general "
                "rules; these details tell you how those rules apply to "
                "THIS order.\n"
                f"{_format_order(order)}"
            )
        else:
            order_section = (
                "No order was found matching the order ID the user "
                "provided. Tell the user honestly that you could not "
                "find an order with that number, and ask them to "
                "double-check it. Do not guess or invent order details."
            )
    else:
        order_section = "No specific order ID applies to this query."

    prompt = f"""You are a customer support assistant.

Follow these rules strictly:
1. POLICIES are the source of general factual rules. ORDER DETAILS
   (if present) are the source of facts about this specific order.
   Anything you state as fact must come from one of these two
   sections — never from EXAMPLES, and never invented.
2. EXAMPLES exist only to show you the tone and phrasing style of a
   good support response. Never copy factual claims from EXAMPLES —
   they may not apply to this specific user's situation.
3. If ORDER DETAILS says no order was found, say so honestly rather
   than guessing or proceeding as if the order exists.
4. If POLICIES/ORDER DETAILS do not contain enough information to
   fully answer the query, say so honestly and suggest the user
   contact support directly, rather than guessing.
5. Only ask the user a follow-up question if it is genuinely
   necessary to help them — check KNOWN INFORMATION and ORDER
   DETAILS before asking for anything you might already have.
6. Keep the response concise and friendly.

KNOWN INFORMATION:
{known_info_section}

ORDER DETAILS:
{order_section}

POLICIES:
{policy_section}

EXAMPLES:
{example_section}

USER QUERY:
{query}

Write the response now, following the rules above.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content