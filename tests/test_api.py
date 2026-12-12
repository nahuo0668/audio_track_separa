"""HTTP API integration tests against the real stdlib server."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from audio_track_separa.audio import io as audio_io
from audio_track_separa.server.api import create_server


@pytest.fixture(scope="module")
def server_url():
    httpd, url = create_server("127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
    yield url
    httpd.shutdown()


def _get(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.status, r.read()


def _post(url: str, payload: dict):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode() or "{}")


def test_static(server_url):
    status, body = _get(server_url + "/")
    assert status == 200 and b"audio_track_separa" in body
    assert _get(server_url + "/static/app.js")[0] == 200
    assert _get(server_url + "/static/styles.css")[0] == 200


def test_system(server_url):
    status, body = _get(server_url + "/api/system")
    data = json.loads(body)
    assert status == 200 and data["ok"]
    assert data["engines"][0]["name"] == "classical"
    assert data["models"] and data["presets"]


def test_upload_job_stream_delete(server_url, tmp_path, smooth_mix):
    src = tmp_path / "song.wav"
    audio_io.save(src, smooth_mix[0][:, : 44100 * 2], 44100)

    req = urllib.request.Request(server_url + "/api/upload?name=song.wav",
                                 data=src.read_bytes(), method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        up = json.loads(r.read().decode())
    assert up["ok"] and Path(up["path"]).exists()
    assert up["info"]["duration"] > 1.5

    status, job = _post(server_url + "/api/jobs", {
        "input_path": up["path"], "stems": ["vocals", "instrumental"],
        "engine": "classical", "model": "classical_center", "preset": "fast",
        "postprocess": {"normalise": "none"},
    })
    assert status == 200 and job["ok"], job
    job_id = job["job_id"]

    final = {}
    deadline = time.time() + 180
    while time.time() < deadline:
        final = json.loads(_get(f"{server_url}/api/jobs/{job_id}")[1])["job"]
        if final["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(0.3)
    assert final["status"] == "done", final
    assert set(final["result"]["stems"]) == {"vocals", "instrumental"}

    status, data = _get(f"{server_url}/api/jobs/{job_id}/audio/vocals")
    assert status == 200 and len(data) > 1000

    req = urllib.request.Request(f"{server_url}/api/jobs/{job_id}/audio/vocals",
                                 headers={"Range": "bytes=0-1023"})
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.status == 206 and len(r.read()) == 1024

    req = urllib.request.Request(f"{server_url}/api/jobs/{job_id}", method="DELETE")
    with urllib.request.urlopen(req, timeout=30) as r:
        assert json.loads(r.read().decode())["ok"]


def test_bad_requests(server_url, tmp_path, smooth_mix):
    status, data = _post(server_url + "/api/jobs", {"input_path": "Z:/missing.wav"})
    assert status == 400 and "error" in data

    src = tmp_path / "x.wav"
    audio_io.save(src, smooth_mix[0][:, :4410], 44100)
    status, _ = _post(server_url + "/api/jobs", {"input_path": str(src), "engine": "nope"})
    assert status == 400


def test_path_traversal_blocked(server_url):
    try:
        status, _ = _get(server_url + "/static/..%2F..%2Fpyproject.toml")
    except urllib.error.HTTPError as exc:
        status = exc.code
    assert status in (403, 404)
