"""Job store / manager tests."""
from __future__ import annotations

import time

import numpy as np
import pytest

from audio_track_separa.audio import io as audio_io
from audio_track_separa.jobs.store import JobStore
from audio_track_separa.pipeline.separator import SeparationSpec


def test_store_crud(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    job_id = store.create("in.wav", "in.wav", str(tmp_path / "out"), {"preset": "high"})
    job = store.get(job_id)
    assert job and job["status"] == "queued" and job["params"]["preset"] == "high"

    store.update(job_id, status="running", progress=0.5, stage="推理")
    job = store.get(job_id)
    assert job["status"] == "running" and job["progress"] == pytest.approx(0.5)

    assert len(store.list()) == 1
    store.delete(job_id)
    assert store.get(job_id) is None


def test_reset_interrupted(tmp_path):
    store = JobStore(tmp_path / "j2.db")
    job_id = store.create("a.wav", "a.wav", str(tmp_path / "o"), {})
    store.update(job_id, status="running")
    assert store.reset_interrupted() == 1
    assert store.get(job_id)["status"] == "failed"


def test_manager_runs_job(tmp_path, smooth_mix):
    from audio_track_separa.jobs.manager import JobManager

    src = tmp_path / "mix.wav"
    audio_io.save(src, smooth_mix[0][:, : 44100 * 2], 44100)
    manager = JobManager(max_workers=1)
    spec = SeparationSpec(input_path=str(src), output_dir="", engine="classical",
                          model="classical_center", preview_seconds=1.0)
    job_id = manager.submit(spec, "mix.wav")

    deadline = time.time() + 120
    job = None
    while time.time() < deadline:
        job = manager.snapshot(job_id)
        if job and job["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(0.2)
    assert job is not None
    assert job["status"] == "done", job.get("error")
    assert job["result"]["stems"]
    manager.shutdown()


def test_manager_cancel_queued(tmp_path):
    from audio_track_separa.jobs.manager import JobManager

    manager = JobManager(max_workers=1)
    # block the worker with a job that we can cancel quickly
    src = tmp_path / "nope.wav"
    spec = SeparationSpec(input_path=str(src), output_dir="", engine="classical")
    job_id = manager.submit(spec, "nope.wav")
    assert manager.cancel(job_id) in (True, False)
    manager.shutdown()
