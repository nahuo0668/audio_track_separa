"""Background job manager: queue, worker threads, progress and cancellation."""
from __future__ import annotations

import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from ..config import get_settings
from ..pipeline.separator import SeparationRunner, SeparationSpec
from .store import JobStore, get_store, new_job_id

__all__ = ["JobManager", "get_job_manager"]

PROGRESS_WRITE_INTERVAL = 0.15  # seconds between SQLite progress flushes


class JobManager:
    def __init__(self, max_workers: Optional[int] = None) -> None:
        settings = get_settings()
        self.store: JobStore = get_store()
        self.store.reset_interrupted()
        workers = max_workers or max(1, int(settings.max_workers))
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ats-job")
        self._cancel: Dict[str, threading.Event] = {}
        self._live: Dict[str, Dict] = {}
        self._lock = threading.RLock()
        self._workers = workers

    # ------------------------------------------------------------------ #
    @property
    def workers(self) -> int:
        return self._workers

    def submit(self, spec: SeparationSpec, input_name: str, output_dir: Optional[str] = None) -> str:
        job_id = new_job_id()
        if not output_dir:
            output_dir = str(get_settings().outputs_dir / job_id)
        spec.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.store.create(
            input_path=spec.input_path,
            input_name=input_name,
            output_dir=output_dir,
            params=_spec_to_dict(spec),
            job_id=job_id,
        )
        event = threading.Event()
        with self._lock:
            self._cancel[job_id] = event
            self._live[job_id] = {"status": "queued", "progress": 0.0, "stage": "排队中",
                                  "engine": "", "model": ""}
        self._pool.submit(self._run, job_id, spec, event)
        return job_id

    def _run(self, job_id: str, spec: SeparationSpec, event: threading.Event) -> None:
        last_write = 0.0
        self.store.update(job_id, status="running", stage="开始", progress=0.01)
        with self._lock:
            self._live.setdefault(job_id, {}).update(status="running", stage="开始", progress=0.01)

        def progress(frac: float, stage: str = "") -> None:
            nonlocal last_write
            now = time.time()
            with self._lock:
                live = self._live.setdefault(job_id, {})
                live["progress"] = float(frac)
                if stage:
                    live["stage"] = stage
            if stage or now - last_write >= PROGRESS_WRITE_INTERVAL:
                last_write = now
                try:
                    self.store.update(job_id, progress=float(frac), stage=stage or "处理中")
                except Exception:
                    pass

        def should_cancel() -> bool:
            return event.is_set()

        try:
            runner = SeparationRunner(progress=progress, should_cancel=should_cancel)
            out = runner.run(spec)
            self.store.update(
                job_id,
                status="done",
                stage="完成",
                progress=1.0,
                engine=out.engine,
                model=out.model,
                duration=out.duration,
                result=out.as_dict(),
            )
            with self._lock:
                self._live.setdefault(job_id, {}).update(
                    status="done", stage="完成", progress=1.0,
                    engine=out.engine, model=out.model,
                )
        except RuntimeError as exc:
            cancelled = event.is_set() or "cancel" in str(exc).lower() or "取消" in str(exc)
            self.store.update(
                job_id,
                status="cancelled" if cancelled else "failed",
                stage="已取消" if cancelled else "失败",
                error="" if cancelled else str(exc),
            )
            with self._lock:
                self._live.setdefault(job_id, {}).update(
                    status="cancelled" if cancelled else "failed",
                    stage="已取消" if cancelled else "失败",
                    error=str(exc),
                )
        except Exception as exc:  # pragma: no cover - defensive
            self.store.update(
                job_id,
                status="failed",
                stage="失败",
                error=f"{exc.__class__.__name__}: {exc}",
                result={"traceback": traceback.format_exc(limit=8)},
            )
            with self._lock:
                self._live.setdefault(job_id, {}).update(
                    status="failed", stage="失败", error=str(exc)
                )
        finally:
            with self._lock:
                self._cancel.pop(job_id, None)

    # ------------------------------------------------------------------ #
    def cancel(self, job_id: str) -> bool:
        with self._lock:
            event = self._cancel.get(job_id)
        job = self.store.get(job_id)
        if job is None:
            return False
        if job["status"] in ("done", "failed", "cancelled"):
            return False
        if event is not None:
            event.set()
            self.store.update(job_id, stage="正在取消", status="running")
            return True
        # queued but not started yet
        self.store.update(job_id, status="cancelled", stage="已取消")
        return True

    def delete(self, job_id: str) -> bool:
        self.cancel(job_id)
        job = self.store.get(job_id)
        if job is None:
            return False
        self.store.delete(job_id)
        with self._lock:
            self._live.pop(job_id, None)
            self._cancel.pop(job_id, None)
        return True

    def snapshot(self, job_id: str) -> Optional[Dict]:
        job = self.store.get(job_id)
        if job is None:
            return None
        with self._lock:
            live = dict(self._live.get(job_id, {}))
        for key in ("status", "stage", "progress"):
            if key in live and live[key] is not None:
                # only trust live values while running
                if job["status"] in ("running", "queued"):
                    job[key] = live[key]
        return job

    def list(self, limit: int = 50) -> List[Dict]:
        jobs = self.store.list(limit)
        with self._lock:
            for job in jobs:
                live = self._live.get(job["id"])
                if live and job["status"] in ("running", "queued"):
                    job.update({k: v for k, v in live.items() if v is not None})
        return jobs

    def shutdown(self) -> None:
        with self._lock:
            for event in self._cancel.values():
                event.set()
        self._pool.shutdown(wait=False, cancel_futures=True)


def _spec_to_dict(spec: SeparationSpec) -> Dict:
    from dataclasses import asdict

    data = asdict(spec)
    data.pop("input_path", None)
    data.pop("output_dir", None)
    return data


_MANAGER: Optional[JobManager] = None
_MANAGER_LOCK = threading.Lock()


def get_job_manager() -> JobManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = JobManager()
        return _MANAGER
