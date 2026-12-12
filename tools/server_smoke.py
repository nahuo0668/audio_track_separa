"""HTTP smoke test without pytest: endpoints, upload, job, streaming."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_track_separa.server.api import create_server  # noqa: E402


def get(url: str):
    with urllib.request.urlopen(url, timeout=180) as r:
        return r.status, r.read()


def post(url: str, payload: dict):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, json.loads(r.read().decode())


def main() -> int:
    httpd, url = create_server("127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
    print("server:", url)

    for path in ("/", "/static/styles.css", "/static/app.js", "/api/ping", "/api/system", "/api/engines"):
        status, body = get(url + path)
        print(f"  GET {path:22s} -> {status} ({len(body)} bytes)")
        if status != 200:
            httpd.shutdown()
            return 1

    data = json.loads(get(url + "/api/system")[1])
    print("  engines:", [e["name"] for e in data["engines"]])
    print("  models :", len(data["models"]), "| presets:", data["presets"])

    mix = ROOT / "data" / "demo" / "mix.wav"
    if mix.exists():
        req = urllib.request.Request(url + "/api/upload?name=mix.wav",
                                     data=mix.read_bytes(), method="POST")
        with urllib.request.urlopen(req, timeout=180) as r:
            up = json.loads(r.read().decode())
        print("  upload ->", up["info"])

        status, job = post(url + "/api/jobs", {
            "input_path": up["path"], "stems": ["vocals", "instrumental"],
            "engine": "auto", "preset": "fast", "preview_seconds": 6,
        })
        print("  job ->", status, job)
        job_id = job["job_id"]
        j = {}
        for _ in range(400):
            j = json.loads(get(f"{url}/api/jobs/{job_id}")[1])["job"]
            if j["status"] in ("done", "failed", "cancelled"):
                break
            time.sleep(0.25)
        print("  final:", j.get("status"), j.get("stage"), "progress", j.get("progress"))
        if j.get("status") != "done":
            print("    error:", j.get("error"))
            httpd.shutdown()
            return 1
        for name in j["result"]["stems"]:
            st, blob = get(f"{url}/api/jobs/{job_id}/audio/{name}")
            print(f"    {name:12s} HTTP {st} {len(blob):>8d} bytes")
        print("    peaks len:", len(j["result"]["peaks"]["vocals"]))

    httpd.shutdown()
    print("SERVER OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
