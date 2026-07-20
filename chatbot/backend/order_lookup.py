import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "chatbot_db")

client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
db = client[DB_NAME]
orders = db["orders"]


def get_order(order_id):
    """
    Looks up a mock order by ID. Returns the order document (with
    Mongo's internal _id excluded) if found, or None if no order
    matches. order_id is matched as a plain string, since that's how
    slot_filling.extract_entities captures it.
    """
    return orders.find_one({"order_id": str(order_id)}, {"_id": 0})