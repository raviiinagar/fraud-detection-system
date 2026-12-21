"""
Kafka Transaction Producer
Simulates a real-time stream of financial transactions
Usage: python kafka/producer.py
"""

import json
import os
import time
import random
import uuid
import logging
from datetime import datetime
from kafka import KafkaProducer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

KAFKA_TOPIC = "transactions"
KAFKA_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092").split(",")

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
TX_TYPE_WEIGHTS = [0.35, 0.25, 0.20, 0.15, 0.05]


def generate_transaction(inject_fraud: bool = False) -> dict:
    """Generate a realistic synthetic transaction."""
    tx_type = random.choices(TRANSACTION_TYPES, weights=TX_TYPE_WEIGHTS)[0]
    amount = abs(random.lognormvariate(7, 2))
    old_bal_orig = abs(random.lognormvariate(8, 2))
    old_bal_dest = abs(random.lognormvariate(7, 2))

    if inject_fraud and tx_type in ("TRANSFER", "CASH_OUT"):
        # Fraud pattern: drain account + hide destination
        new_bal_orig = 0.0
        new_bal_dest = 0.0
        amount = old_bal_orig * random.uniform(0.9, 1.0)
    else:
        new_bal_orig = max(0, old_bal_orig - amount)
        new_bal_dest = old_bal_dest + amount

    return {
        "transaction_id": str(uuid.uuid4()),
        "transaction_type": tx_type,
        "amount": round(amount, 2),
        "old_balance_orig": round(old_bal_orig, 2),
        "new_balance_orig": round(new_bal_orig, 2),
        "old_balance_dest": round(old_bal_dest, 2),
        "new_balance_dest": round(new_bal_dest, 2),
        "customer_id": f"CUST_{random.randint(1000, 9999)}",
        "merchant_id": f"MERCH_{random.randint(100, 999)}",
        "timestamp": datetime.utcnow().isoformat(),
        "injected_fraud": inject_fraud
    }


def main():
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        acks="all",
        retries=3
    )
    logger.info(f"✅ Kafka producer started. Streaming to topic: {KAFKA_TOPIC}")

    count = 0
    fraud_injected = 0

    while True:
        # Inject fraud ~2% of the time
        inject_fraud = random.random() < 0.02

        transaction = generate_transaction(inject_fraud=inject_fraud)

        producer.send(KAFKA_TOPIC, value=transaction)
        count += 1

        if inject_fraud:
            fraud_injected += 1
            logger.warning(
                f"🚨 INJECTED FRAUD txn #{count} | id={transaction['transaction_id']} | "
                f"amount={transaction['amount']:,.2f}"
            )
        else:
            logger.info(
                f"📤 txn #{count} | type={transaction['transaction_type']} | "
                f"amount={transaction['amount']:,.2f}"
            )

        # Variable rate: 1-3 transactions per second
        time.sleep(random.uniform(0.3, 1.0))


if __name__ == "__main__":
    main()
