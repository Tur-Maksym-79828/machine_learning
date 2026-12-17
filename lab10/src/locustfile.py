"""Locust user: posts one fixed test image per request, records every response time.

Run through loadtest.py. Locust rounds response times to whole milliseconds in its
own statistics, which is too coarse for requests of a few milliseconds, so every
sample is stored here and written to the file named by LOCUST_OUT when the test stops.
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, events, task

LAB = Path(__file__).resolve().parents[1]
INFO = json.loads((LAB / "model" / "model_info.json").read_text())
MEAN, STD = INFO["normalization"]["mean"], INFO["normalization"]["std"]

_images = np.load(LAB / "tests" / "fixtures" / "test_1000.npz")["images"][:200]
PAYLOADS = [json.dumps({"image": ((img / 255 - MEAN) / STD).astype(np.float32).tolist()})
            for img in _images]

samples = []        # (time of the request, response time in ms, success)


@events.request.add_listener
def record(response_time, response, exception, **kwargs):
    ok = exception is None and response is not None and response.status_code == 200
    samples.append((time.time(), response_time, ok))


@events.test_stop.add_listener
def dump(environment, **kwargs):
    Path(os.environ["LOCUST_OUT"]).write_text(json.dumps(samples))


class Predictor(HttpUser):
    wait_time = constant(0)            # a closed loop: next request right after the reply

    @task
    def predict(self):
        self.client.post("/predict", data=random.choice(PAYLOADS),
                         headers={"content-type": "application/json"},
                         name="/predict")
