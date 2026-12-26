import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from features import FEATURES, NUMERIC, augment
from monitoring import Monitor, reference

tmp = tempfile.TemporaryDirectory()
os.environ["LOG_DB"] = str(Path(tmp.name)/"test.db")
from api import app, bundle  # noqa: E402


async def request(path, data=None):
    """Call the ASGI application in process, including middleware and validation."""
    payload = json.dumps(data).encode()
    messages = []
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type":"http.request", "body":payload, "more_body":False}
        await asyncio.Event().wait()

    async def send(message):
        messages.append(message)

    await app({"type":"http", "asgi":{"version":"3.0","spec_version":"2.4"},
               "http_version":"1.1", "method":"GET" if data is None else "POST",
               "path":path, "query_string":b"", "headers":[(b"content-type",b"application/json")],
               "scheme":"http", "server":("test",80), "client":("test",123)}, receive, send)
    raw = b"".join(m.get("body", b"") for m in messages)
    return messages[0]["status"], json.loads(raw) if path != "/" else raw


class PipelineTest(unittest.TestCase):
    def test_api(self):
        def call(*args):
            return asyncio.run(request(*args))
        self.assertIn(b"monitor", call("/")[1])
        self.assertEqual(call("/health")[0], 200)
        x = json.loads(Path("example.json").read_text())
        status, result = call("/predict", x)
        self.assertEqual(status, 200)
        self.assertEqual(result["purchase"], result["score"] >= result["threshold"])
        for bad in [{}, dict(x, PageValues=23), dict(x, BounceRates=-1), dict(x, Revenue=True)]:
            self.assertEqual(call("/predict", bad)[0], 422)
        self.assertEqual(call("/monitor")[1]["errors"], 4)
        label = dict(request_id=result["request_id"], purchased=True)
        self.assertEqual(call("/feedback", label)[0], 200)
        self.assertEqual(call("/feedback", label)[0], 409)
        self.assertEqual(call("/quality")[1]["labeled"], 1)

    def test_drift(self):
        x = np.random.default_rng(42).normal(size=(500, len(NUMERIC)))
        m = Monitor(NUMERIC, reference(x))
        for sample, alarm in [(x,False), (x+5,False), (x+5,True), (x,False)]:
            for row in sample:
                m.record(200, 1, row)
            self.assertEqual(m.snapshot()["investigate"], alarm)

    def test_split(self):
        a,b = [pd.read_csv("split/"+s+".csv") for s in ("train","test")]
        self.assertEqual((len(a),len(b)), (9764,2441))
        self.assertFalse(pd.concat([a,b]).duplicated(FEATURES).any())
        self.assertEqual(list(bundle["model"].feature_names_in_), FEATURES)
        self.assertNotIn("PageValues", FEATURES)
        self.assertNotIn("Revenue", FEATURES)
        sampled = augment(a,.4,.02,42)
        self.assertEqual(len(sampled), 11533)
        self.assertEqual(len(a),9764)
