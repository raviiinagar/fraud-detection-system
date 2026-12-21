"""
Kafka Transaction Consumer
Reads from the transactions topic, calls fraud detection API,
and publishes alerts to the fraud-alerts topic.

Usage: python kafka/consumer.py
"""

import json
import logging
import os
import httpx
from kafka import KafkaConsumer, KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

KAFKA_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092").split(",")
INPUT_TOPIC = "transactions"
ALERT_TOPIC = "fraud-alerts"
FRAUD_API_URL = os.getenv("FRAUD_API_URL", "http://localhost:8000/api/v1/predict")
CONSUMER_GROUP = "fraud-detection-service"


def ensure_topics():
    """Create both topics up front, so listeners do not miss the first alerts."""
    admin = KafkaAdminClient(bootstrap_servers=KAFKA_SERVERS)
    try:
        for topic in (INPUT_TOPIC, ALERT_TOPIC):
            try:
                admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
                logger.info(f"Created topic: {topic}")
            except TopicAlreadyExistsError:
                pass
    finally:
        admin.close()


class FraudConsumer:
    def __init__(self):
        ensure_topics()
        self.consumer = KafkaConsumer(
            INPUT_TOPIC,
            bootstrap_servers=KAFKA_SERVERS,
            group_id=CONSUMER_GROUP,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            auto_offset_reset="latest",
            enable_auto_commit=True,
        )
        self.producer = KafkaProducer(
            bootstrap_servers=KAFKA_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        self.http_client = httpx.Client(timeout=5.0)
        self.stats = {"processed": 0, "fraud": 0, "errors": 0}

    def analyze_transaction(self, transaction: dict) -> dict:
        """Send transaction to fraud detection API."""
        payload = {
            "transaction_type": transaction["transaction_type"],
            "amount": transaction["amount"],
            "old_balance_orig": transaction["old_balance_orig"],
            "new_balance_orig": transaction["new_balance_orig"],
            "old_balance_dest": transaction["old_balance_dest"],
            "new_balance_dest": transaction["new_balance_dest"],
        }
        response = self.http_client.post(FRAUD_API_URL, json=payload)
        response.raise_for_status()
        return response.json()

    def publish_alert(self, transaction: dict, analysis: dict):
        """Publish fraud alert to Kafka alerts topic."""
        alert = {
            "alert_type": "FRAUD_DETECTED",
            "transaction_id": transaction.get("transaction_id"),
            "timestamp": datetime.utcnow().isoformat(),
            "customer_id": transaction.get("customer_id"),
            "amount": transaction.get("amount"),
            "risk_level": analysis.get("risk_level"),
            "fraud_score": analysis.get("ensemble_fraud_score"),
            "recommendation": analysis.get("recommendation"),
            "model_scores": analysis.get("model_scores"),
        }
        self.producer.send(ALERT_TOPIC, value=alert)
        logger.warning(
            f"🚨 FRAUD ALERT published | "
            f"txn={alert['transaction_id']} | "
            f"score={alert['fraud_score']} | "
            f"level={alert['risk_level']}"
        )

    def run(self):
        """Main consumption loop."""
        logger.info(f"✅ Kafka consumer started. Listening to: {INPUT_TOPIC}")
        logger.info(f"   Fraud alerts → {ALERT_TOPIC}")

        try:
            for message in self.consumer:
                transaction = message.value
                self.stats["processed"] += 1

                try:
                    analysis = self.analyze_transaction(transaction)

                    if analysis.get("is_fraud"):
                        self.stats["fraud"] += 1
                        self.publish_alert(transaction, analysis)
                    else:
                        logger.info(
                            f"✅ LEGIT | txn={transaction.get('transaction_id')} | "
                            f"score={analysis.get('ensemble_fraud_score'):.3f}"
                        )

                    # Log stats every 100 messages
                    if self.stats["processed"] % 100 == 0:
                        fraud_rate = self.stats["fraud"] / self.stats["processed"] * 100
                        logger.info(
                            f"📊 Stats: {self.stats['processed']} processed | "
                            f"{self.stats['fraud']} fraud ({fraud_rate:.1f}%) | "
                            f"{self.stats['errors']} errors"
                        )

                except httpx.RequestError as e:
                    self.stats["errors"] += 1
                    logger.error(f"API error for txn {transaction.get('transaction_id')}: {e}")

                except Exception as e:
                    self.stats["errors"] += 1
                    logger.error(f"Processing error: {e}")

        except KeyboardInterrupt:
            logger.info("Consumer stopped by user")
        finally:
            self.consumer.close()
            self.producer.flush()
            self.http_client.close()
            logger.info(f"Final stats: {self.stats}")


if __name__ == "__main__":
    consumer = FraudConsumer()
    consumer.run()
