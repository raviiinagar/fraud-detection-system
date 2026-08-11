"""
Background KafkaConsumer that pushes decoded messages into a thread-safe queue
for the Live Kafka Feed page. Started lazily and cached per Streamlit session
via st.session_state so only one consumer thread runs per browser session.
"""
import json
import logging
import queue
import threading
from typing import Optional

from kafka import KafkaConsumer
from kafka.errors import KafkaError

from config import settings

logger = logging.getLogger(__name__)

MAX_QUEUE_SIZE = 500


class KafkaReader:
    """Runs a KafkaConsumer on a background thread, feeding a bounded queue."""

    def __init__(self, topics: list[str]):
        self.topics = topics
        self.queue: "queue.Queue[dict]" = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None
        self.connected = False

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _run(self) -> None:
        try:
            consumer = KafkaConsumer(
                *self.topics,
                bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
                value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                auto_offset_reset="latest",
                enable_auto_commit=True,
                consumer_timeout_ms=1000,
            )
        except KafkaError as e:
            self.error = f"Could not connect to Kafka at {settings.KAFKA_BOOTSTRAP_SERVERS}: {e}"
            return

        self.connected = True
        try:
            while not self._stop_event.is_set():
                for message in consumer:
                    if self._stop_event.is_set():
                        break
                    item = {"topic": message.topic, "value": message.value}
                    try:
                        self.queue.put_nowait(item)
                    except queue.Full:
                        try:
                            self.queue.get_nowait()
                        except queue.Empty:
                            pass
                        self.queue.put_nowait(item)
        except KafkaError as e:
            self.error = f"Kafka consumer error: {e}"
        finally:
            consumer.close()

    def drain(self, max_items: int = 100) -> list[dict]:
        """Pull up to max_items currently queued messages without blocking."""
        items = []
        for _ in range(max_items):
            try:
                items.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return items
