"""Locust load test: engineers asking random test-split questions via POST /api/ask."""

from __future__ import annotations

import json
import random
from pathlib import Path

from locust import HttpUser, between, task

_Q = Path(__file__).resolve().parents[1] / "data" / "questions.jsonl"
QUESTIONS = [
    json.loads(x)["question"]
    for x in _Q.read_text("utf-8").splitlines()
    if x.strip() and json.loads(x)["split"] == "test"
]


class Engineer(HttpUser):
    wait_time = between(1, 3)  # think time between questions

    @task
    def ask(self) -> None:
        q = random.choice(QUESTIONS)
        # a request still queued after 180 s counts as failed, not as a slow success
        self.client.post("/api/ask", json={"question": q}, name="/api/ask", timeout=180)
