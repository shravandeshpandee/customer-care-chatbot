import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "chatbot_db")

client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
db = client[DB_NAME]
orders = db["orders"]

orders.create_index("order_id", unique=True)

# A spread of statuses so the same intent (e.g. track_order) produces
# genuinely different, order-specific answers depending on which ID
# is given — this is what actually demonstrates real RAG-over-data
# rather than always returning the same generic policy text.

MOCK_ORDERS = [
    {
        "order_id": "1001",
        "status": "delivered",
        "items": ["Wireless Mouse"],
        "order_date": "2026-07-01",
        "shipped_date": "2026-07-02",
        "delivered_date": "2026-07-05",
        "tracking_number": "TRK-55210",
        "cancellable": False
    },
    {
        "order_id": "1002",
        "status": "shipped",
        "items": ["Mechanical Keyboard", "USB-C Hub"],
        "order_date": "2026-07-12",
        "shipped_date": "2026-07-14",
        "estimated_delivery": "2026-07-21",
        "tracking_number": "TRK-88213",
        "cancellable": False
    },
    {
        "order_id": "1003",
        "status": "processing",
        "items": ["Noise Cancelling Headphones"],
        "order_date": "2026-07-18",
        "estimated_delivery": "2026-07-25",
        "tracking_number": None,
        "cancellable": True
    },
    {
        "order_id": "1004",
        "status": "cancelled",
        "items": ["Desk Lamp"],
        "order_date": "2026-07-10",
        "cancelled_date": "2026-07-11",
        "tracking_number": None,
        "cancellable": False
    },
    {
        "order_id": "1234",
        "status": "shipped",
        "items": ["Bluetooth Speaker"],
        "order_date": "2026-07-13",
        "shipped_date": "2026-07-15",
        "estimated_delivery": "2026-07-22",
        "tracking_number": "TRK-90911",
        "cancellable": False
    },
]

for order in MOCK_ORDERS:
    orders.update_one(
        {"order_id": order["order_id"]},
        {"$set": order},
        upsert=True
    )

print(f"Seeded {len(MOCK_ORDERS)} mock orders into '{DB_NAME}.orders'.")
print("Order IDs you can test with:", ", ".join(o["order_id"] for o in MOCK_ORDERS))