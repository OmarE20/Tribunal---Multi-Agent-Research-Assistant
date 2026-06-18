"""Tribunal HTTP API.

Endpoints (all JSON):
  GET  /api/health              -> active provider config
  POST /api/research            -> run a question end to end; returns {run_id, report}
  GET  /api/runs                -> list previous runs
  GET  /api/runs/{run_id}       -> the full report (claims + sources + sections + trace)
  GET  /api/runs/{run_id}/trace -> just the inspectable state-machine trace
  GET  /api/sample              -> a cached offline demo run (so the UI works keyless)

The report payload is exactly what the frontend needs to make every sentence clickable:
`sections[].sentences[]` carry `claim_id` + `status`; `claims{}` and `sources{}` are
id-keyed registries the UI resolves clicks against.

Research runs synchronously inside a threadpool (handlers are plain `def`), which is fine
for v1's single-hop scope; promote to a job queue if runs get long (see README punch list).
"""

from __future__ import annotations

import json
import os
import sys

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.run_store import RunStore  # noqa: E402
from tribunal.config import get_settings  # noqa: E402
from tribunal.orchestration.graph import ResearchGraph  # noqa: E402

app = FastAPI(title="Tribunal API", version="0.1.0")
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = RunStore()
_sample_cache: dict[str, str] = {}


class ResearchRequest(BaseModel):
    question: str
    critic_enabled: bool = True
    max_subquestions: int = 4


def _run(question: str, critic_enabled: bool, max_subquestions: int = 4):
    graph = ResearchGraph(get_settings(), max_subquestions=max_subquestions)
    report = graph.run(question, critic_enabled=critic_enabled)
    run_id = store.add(report)
    return run_id, report


def _report_json(report) -> dict:
    return report.model_dump(mode="json")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "config": get_settings().describe()}


@app.post("/api/research")
def research(req: ResearchRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    run_id, report = _run(req.question, req.critic_enabled, req.max_subquestions)
    return {"run_id": run_id, "report": _report_json(report)}


@app.get("/api/runs")
def list_runs() -> dict:
    return {"runs": store.list()}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    report = store.get(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="run not found")
    return {"run_id": run_id, "report": _report_json(report)}


@app.get("/api/runs/{run_id}/trace")
def get_trace(run_id: str) -> dict:
    report = store.get(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="run not found")
    return {"run_id": run_id, "trace": [e.model_dump(mode="json") for e in report.trace]}


_SAMPLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_report.json")


@app.get("/api/sample")
def sample() -> dict:
    """A demo report so the UI renders without keys.

    Prefers the pre-generated `sample_report.json` (real critic output over the labeled
    set, including contradicted claims — see eval/make_sample_report.py). Falls back to a
    live offline research run if that file is absent.
    """
    if os.path.exists(_SAMPLE_FILE):
        with open(_SAMPLE_FILE, "r", encoding="utf-8") as f:
            return {"run_id": "sample", "report": json.load(f)}
    q = "Does intermittent fasting improve metabolic health?"
    if "run_id" not in _sample_cache:
        run_id, _ = _run(q, critic_enabled=True)
        _sample_cache["run_id"] = run_id
    rid = _sample_cache["run_id"]
    return {"run_id": rid, "report": _report_json(store.get(rid))}
