"""One FastAPI worker, local SQLite event log, and a live dashboard."""
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from features import FEATURES, NUMERIC
from monitoring import Monitor

app = FastAPI(title="Shopper Intent", version="1.0")
bundle = joblib.load(os.getenv("MODEL_PATH", "model.joblib"))
version = bundle["version"]
monitor = Monitor(NUMERIC, bundle["reference"])
database = Path(os.getenv("LOG_DB", "logs/events.db"))
database.parent.mkdir(exist_ok=True, parents=True)


@contextmanager
def connection():
    db = sqlite3.connect(database, timeout=10)
    try:
        with db:
            yield db
    finally:
        db.close()


with connection() as db:
    db.execute("""CREATE TABLE IF NOT EXISTS events (
        id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
        version TEXT, features TEXT, score REAL, prediction INTEGER,
        status INTEGER, latency REAL, actual INTEGER, labeled TEXT)""")


class Session(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              json_schema_extra={"example": json.loads(Path("example.json").read_text())})
    Administrative: int = Field(ge=0, le=1000000)
    Informational: int = Field(ge=0, le=1000000)
    ProductRelated: int = Field(ge=0, le=1000000)
    Administrative_Duration: float = Field(ge=0)
    Informational_Duration: float = Field(ge=0)
    ProductRelated_Duration: float = Field(ge=0)
    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    SpecialDay: float = Field(ge=0, le=1)
    OperatingSystems: int = Field(ge=1, le=1000000)
    Browser: int = Field(ge=1, le=1000000)
    Region: int = Field(ge=1, le=1000000)
    TrafficType: int = Field(ge=1, le=1000000)
    Month: Literal["Jan","Feb","Mar","Apr","May","June","Jul","Aug","Sep","Oct","Nov","Dec"]
    VisitorType: Literal["New_Visitor","Returning_Visitor","Other"]
    Weekend: bool


class Outcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    purchased: bool = Field(strict=True)


@app.middleware("http")
async def observe(request: Request, call_next):
    if (request.method, request.url.path) != ("POST", "/predict"):
        return await call_next(request)
    start, status = perf_counter(), 500
    request.state.key = str(uuid4())
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        ms = (perf_counter()-start)*1000
        data, score, label = getattr(request.state, "result", (None, None, None))
        monitor.record(status, ms, [data[c] for c in NUMERIC] if data else None)
        with connection() as db:
            db.execute("""INSERT INTO events
              (id, version, features, score, prediction, status, latency)
              VALUES (?,?,?,?,?,?,?)""",
              (request.state.key, version, json.dumps(data), score, label, status, ms))


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse("dashboard.html")


@app.get("/health")
def health():
    return {"status":"ok", "version":version}


@app.get("/monitor")
def metrics():
    return dict(version=version, **monitor.snapshot())


@app.post("/predict")
def predict(item: Session, request: Request):
    data = item.model_dump()
    data["Weekend"] = int(data["Weekend"])
    x = pd.DataFrame([data], columns=FEATURES)
    score = float(bundle["model"].predict_proba(x)[0, 1])
    threshold = bundle["best"]["threshold"]
    label = score >= threshold
    request.state.result = data, score, label
    return dict(request_id=request.state.key, version=version, score=score,
                threshold=threshold, purchase=label)


@app.post("/feedback")
def feedback(item: Outcome):
    with connection() as db:
        cursor = db.execute("""UPDATE events SET actual=?, labeled=CURRENT_TIMESTAMP
            WHERE id=? AND actual IS NULL AND status=200""",
            (item.purchased, str(item.request_id)))
        if not cursor.rowcount:
            raise HTTPException(409, "Unknown, failed or already labeled prediction")
    return {"saved":True}


@app.get("/quality")
def quality():
    with connection() as db:
        rows = db.execute("""SELECT prediction,actual FROM events
            WHERE version=? AND actual IS NOT NULL ORDER BY rowid DESC LIMIT 1000""",
            (version,)).fetchall()
    tp = sum(p and a for p,a in rows)
    denominator = sum(p+a for p,a in rows)
    f1 = 2*tp/denominator if denominator else None
    enough = len(rows) == 1000 and sum(a for _,a in rows) >= 100
    return dict(labeled=len(rows), f1=f1, ready=enough,
                retrain=bool(enough and f1 is not None and f1 < .394))
