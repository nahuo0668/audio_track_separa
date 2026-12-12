"""Local HTTP server (standard library only).

Why a hand written ``http.server`` handler instead of FastAPI?

* the application must run on a bare ``numpy`` install - no extra wheels,
* the surface is tiny (a dozen endpoints), and
* it keeps the "one command -> works" promise for a desktop tool.

A FastAPI/uvicorn variant can be added later without touching the frontend
because the JSON contract below is framework agnostic.
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import socket
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .. import __version__
from ..config import AUDIO_EXTENSIONS, debug_info, get_settings
from ..engines.registry import QUALITY_PRESETS, get_registry, list_engines
from ..jobs.manager import get_job_manager
from ..pipeline.separator import SeparationSpec
from ..pipeline.ensemble import ALGORITHMS as ENSEMBLE_ALGORITHMS

__all__ = ["create_server", "serve"]

STATIC_DIR = Path(__file__).resolve().parent / "static"
JOB_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")
MAX_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB

_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".wav": "audio/wav",
    ".wave": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
}


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")


def _safe_filename(name: str) -> str:
    name = os.path.basename(name or "audio")
    name = re.sub(r"[^\w\-.()\u4e00-\u9fa5 ]+", "_", name).strip() or "audio"
    return name[:180]


class ApiHandler(BaseHTTPRequestHandler):
    server_version = f"audio_track_separa/{__version__}"
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------------ #
    # Plumbing
    # ------------------------------------------------------------------ #
    def log_message(self, fmt: str, *args) -> None:  # quieter logs
        if os.environ.get("ATS_HTTP_DEBUG"):
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8",
              extra: Optional[Dict[str, str]] = None, head_only: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if not head_only:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(status, _json_bytes(payload))

    def _error(self, status: int, message: str) -> None:
        self._json({"ok": False, "error": message}, status)

    def _read_json(self) -> Dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    # ------------------------------------------------------------------ #
    # Routing
    # ------------------------------------------------------------------ #
    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                return self._serve_static("index.html")
            if path.startswith("/static/"):
                return self._serve_static(path[len("/static/"):])
            if path == "/api/ping":
                return self._json({"ok": True, "version": __version__})
            if path == "/api/system":
                return self._system_info()
            if path == "/api/engines":
                return self._json({"ok": True, "engines": list_engines()})
            if path == "/api/jobs":
                limit = int((query.get("limit") or ["40"])[0])
                return self._json({"ok": True, "jobs": get_job_manager().list(limit)})
            m = re.match(r"^/api/jobs/([0-9a-f]+)$", path)
            if m:
                job = get_job_manager().snapshot(m.group(1))
                if job is None:
                    return self._error(404, "任务不存在")
                return self._json({"ok": True, "job": job})
            m = re.match(r"^/api/jobs/([0-9a-f]+)/audio/([\w.-]+)$", path)
            if m:
                return self._serve_job_audio(m.group(1), m.group(2), download=bool(query.get("download")))
            return self._error(404, "未知接口")
        except Exception as exc:  # pragma: no cover - defensive
            return self._error(500, f"{exc.__class__.__name__}: {exc}")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/api/upload":
                return self._handle_upload(query)
            if path == "/api/jobs":
                return self._handle_create_job()
            m = re.match(r"^/api/jobs/([0-9a-f]+)/cancel$", path)
            if m:
                ok = get_job_manager().cancel(m.group(1))
                return self._json({"ok": ok})
            return self._error(404, "未知接口")
        except Exception as exc:  # pragma: no cover - defensive
            return self._error(500, f"{exc.__class__.__name__}: {exc}")

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        m = re.match(r"^/api/jobs/([0-9a-f]+)$", urllib.parse.unquote(parsed.path))
        if not m:
            return self._error(404, "未知接口")
        try:
            job = get_job_manager().store.get(m.group(1))
            if job:
                shutil.rmtree(job.get("output_dir") or "", ignore_errors=True)
            ok = get_job_manager().delete(m.group(1))
            return self._json({"ok": ok})
        except Exception as exc:
            return self._error(500, str(exc))

    # ------------------------------------------------------------------ #
    # Static files
    # ------------------------------------------------------------------ #
    def _serve_static(self, rel: str) -> None:
        rel = rel.split("?")[0].lstrip("/")
        candidate = (STATIC_DIR / rel).resolve()
        if STATIC_DIR.resolve() not in candidate.parents and candidate != STATIC_DIR.resolve():
            return self._error(403, "非法路径")
        if not candidate.is_file():
            return self._error(404, f"未找到 {rel}")
        ctype = _MIME.get(candidate.suffix.lower()) or mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
        body = candidate.read_bytes()
        self._send(200, body, ctype, extra={"Cache-Control": "public, max-age=60"})

    # ------------------------------------------------------------------ #
    # API handlers
    # ------------------------------------------------------------------ #
    def _system_info(self) -> None:
        reg = get_registry()
        engines = list_engines()
        models = []
        for spec, ok, reason in reg.all_models():
            models.append({
                "id": spec.id, "engine": spec.engine, "arch": spec.arch,
                "friendly_name": spec.friendly_name, "stems": list(spec.stems),
                "sdr": spec.sdr, "size_mb": spec.size_mb, "license": spec.license,
                "source": spec.source, "notes": spec.notes,
                "available": ok, "reason": reason,
            })
        self._json({
            "ok": True,
            "version": __version__,
            "system": debug_info(),
            "engines": engines,
            "models": models,
            "presets": list(QUALITY_PRESETS.keys()),
            "ensemble_algorithms": list(ENSEMBLE_ALGORITHMS),
            "workers": get_job_manager().workers,
        })

    def _handle_upload(self, query: Dict[str, list]) -> None:
        settings = get_settings()
        name = _safe_filename((query.get("name") or ["audio"])[0])
        if Path(name).suffix.lower() not in AUDIO_EXTENSIONS:
            return self._error(400, f"不支持的文件类型: {Path(name).suffix}")
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._error(400, "空文件")
        if length > MAX_UPLOAD_BYTES:
            return self._error(413, "文件过大")

        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = settings.uploads_dir / f"{stamp}_{name}"
        remaining = length
        with open(target, "wb") as fh:
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                fh.write(chunk)
                remaining -= len(chunk)
        if remaining > 0:
            target.unlink(missing_ok=True)
            return self._error(400, "上传中断")

        info = {}
        try:
            from ..audio import io as audio_io

            probed = audio_io.probe(target)
            info = {"duration": probed.duration, "sample_rate": probed.sample_rate,
                    "channels": probed.channels, "codec": probed.codec}
        except Exception as exc:
            info = {"error": str(exc)}

        self._json({"ok": True, "path": str(target), "name": name, "size": length, "info": info})

    def _handle_create_job(self) -> None:
        data = self._read_json()
        input_path = data.get("input_path")
        if not input_path or not Path(input_path).is_file():
            return self._error(400, "输入文件不存在，请先上传")

        stems = tuple(data.get("stems") or ("vocals", "instrumental"))
        try:
            spec = SeparationSpec(
                input_path=str(input_path),
                output_dir="",  # assigned by the manager
                stems=stems,
                engine=str(data.get("engine") or "auto"),
                model=data.get("model") or None,
                preset=str(data.get("preset") or "high"),
                overrides=dict(data.get("overrides") or {}),
                ensemble_models=[tuple(x) for x in (data.get("ensemble_models") or [])] or None,
                ensemble_algorithm=str(data.get("ensemble_algorithm") or "avg_wave"),
                ensemble_weights=data.get("ensemble_weights") or None,
                postprocess=dict(data.get("postprocess") or {}),
                output_format=str(data.get("output_format") or "wav"),
                sample_rate=int(data.get("sample_rate") or 44100),
                preview_seconds=(float(data["preview_seconds"]) if data.get("preview_seconds") else None),
                file_prefix="",
            )
        except Exception as exc:
            return self._error(400, f"参数错误: {exc}")

        # fail fast on a request that can never work (bad engine/params), but an
        # installed-yet-unusable AI runtime is recoverable: the pipeline falls
        # back to the built-in engine and reports it in the result.
        try:
            from ..engines.registry import EngineUnavailable, resolve_target

            resolve_target(engine=spec.engine, model=spec.model, preset=spec.preset, stems=stems)
        except EngineUnavailable:
            pass
        except Exception as exc:
            return self._error(400, str(exc))

        job_id = get_job_manager().submit(spec, Path(input_path).name)
        self._json({"ok": True, "job_id": job_id, "output_dir": spec.output_dir})

    def _serve_job_audio(self, job_id: str, stem: str, download: bool = False) -> None:
        manager = get_job_manager()
        job = manager.snapshot(job_id)
        if job is None:
            return self._error(404, "任务不存在")

        if stem == "mix":
            path = Path(job.get("input_path") or "")
        else:
            result = job.get("result") or {}
            stems = result.get("stems") or {}
            candidate = stems.get(stem)
            if not candidate:
                # fall back to a file in the output dir (e.g. deleted from db)
                out_dir = Path(job.get("output_dir") or "")
                matches = [p for p in out_dir.glob(f"{stem}.*") if p.suffix.lower() in AUDIO_EXTENSIONS]
                path = matches[0] if matches else None
            else:
                path = Path(candidate)

        if not path or not Path(path).is_file():
            return self._error(404, "音频不存在")

        ctype = _MIME.get(Path(path).suffix.lower(), "application/octet-stream")
        self._send_file(Path(path), ctype, download_name=Path(path).name if download else None)

    def _send_file(self, path: Path, content_type: str, download_name: Optional[str] = None) -> None:
        size = path.stat().st_size
        range_header = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        if range_header:
            m = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = int(m.group(2))
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            quoted = urllib.parse.quote(download_name)
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quoted}")
        self.end_headers()

        try:
            with open(path, "rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _free_port(host: str, port: int) -> int:
    if port != 0:
        return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def _port_in_use(host: str, port: int, timeout: float = 0.4) -> bool:
    """Detect an existing listener before binding.

    ``socketserver`` sets ``allow_reuse_address`` which, on Windows, lets a
    second process bind the same port silently.  Both listeners then exist but
    only one receives the SYN, so the browser hangs on
    ``ERR_CONNECTION_TIMED_OUT`` instead of showing a clear "already running"
    error.  A short connect probe turns that into an actionable message.
    """
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            return s.connect_ex((probe_host, port)) == 0
    except (socket.timeout, OSError):
        # bound but not answering still means somebody owns the port
        return True


def create_server(host: str = "127.0.0.1", port: int = 8765) -> Tuple[ThreadingHTTPServer, str]:
    requested = port
    port = _free_port(host, port)
    if requested and _port_in_use(host, port):
        raise RuntimeError(
            f"端口 {port} 已被占用，可能已有一个 audio_track_separa 实例在运行。"
            "请先关闭那个窗口（或在任务管理器里结束残留的 python 进程）后再启动。"
        )
    httpd = ThreadingHTTPServer((host, port), ApiHandler)
    httpd.daemon_threads = True
    url = f"http://{host if host != '0.0.0.0' else '127.0.0.1'}:{port}"
    return httpd, url


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    get_job_manager()  # warm up the queue + model registry
    try:
        httpd, url = create_server(host, port)
    except RuntimeError as exc:
        print(f"\n  启动失败: {exc}")
        print(f"  直接用浏览器打开已有实例: http://{host}:{port}\n")
        if open_browser:
            threading.Timer(0.6, lambda: webbrowser.open(f"http://{host}:{port}")).start()
        return
    print(f"\n  audio_track_separa v{__version__}")
    print(f"  本地服务已启动: {url}")
    print(f"  数据目录: {get_settings().data_dir}")
    print("  Ctrl+C 停止\n")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n正在关闭...")
    finally:
        httpd.shutdown()
        get_job_manager().shutdown()
