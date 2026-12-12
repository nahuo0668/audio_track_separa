"""Static frontend sanity checks (no browser needed)."""
from __future__ import annotations

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "audio_track_separa" / "server" / "static"


def _read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def test_index_ids_unique():
    html = _read("index.html")
    ids = re.findall(r'id="([^"]+)"', html)
    assert ids, "no element ids found"
    assert len(ids) == len(set(ids)), "duplicate ids in index.html"


def test_every_dom_id_used_by_js_exists():
    html = _read("index.html")
    js = _read("app.js")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    used = set(re.findall(r'\$\("([^"]+)"\)', js))
    missing = used - html_ids
    assert not missing, f"app.js references missing ids: {sorted(missing)}"


def test_assets_referenced():
    html = _read("index.html")
    assert "/static/styles.css" in html and "/static/app.js" in html


def test_css_defines_key_classes():
    css = _read("styles.css")
    for cls in (".card", ".btn.primary", ".stem", ".dropzone", ".seg-btn", ".ring"):
        assert cls in css, cls


def test_js_has_no_debugger_statement():
    assert "debugger" not in _read("app.js")


def test_api_endpoints_used_by_frontend_exist():
    js = _read("app.js")
    api = (STATIC.parent / "api.py").read_text(encoding="utf-8")
    for endpoint in ("/api/system", "/api/upload", "/api/jobs"):
        assert endpoint in js
    assert '"/api/system"' in api or "'/api/system'" in api
