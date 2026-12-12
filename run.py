"""One-click launcher for Windows / macOS / Linux (double click me)."""
from __future__ import annotations

import os
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> int:
    try:
        from audio_track_separa import __version__
        from audio_track_separa.server.api import create_server
        from audio_track_separa.jobs.manager import get_job_manager
        from audio_track_separa.config import get_settings
    except Exception as exc:  # pragma: no cover
        print("启动失败:", exc)
        print("请确认已安装 Python 3.10+ 以及 numpy:  pip install numpy")
        input("按回车键退出...")
        return 1

    get_job_manager()  # warm up
    try:
        httpd, url = create_server("127.0.0.1", 8765)
    except RuntimeError as exc:
        print(exc)
        webbrowser.open("http://127.0.0.1:8765")
        input("按回车键退出...")
        return 1
    settings = get_settings()
    from audio_track_separa.config import detect_device
    from audio_track_separa.engines.registry import get_registry

    dev = detect_device()
    reg = get_registry()
    ai = [name for name in ("demucs", "audio-separator") if reg.status(name)[0]]
    print(f"audio_track_separa v{__version__}")
    print(f"服务地址: {url}")
    print(f"数据目录: {settings.data_dir}")
    print(f"推理设备: {dev.get('device')}" + (f" ({dev.get('cuda_name')})" if dev.get("cuda_name") else ""))
    print(f"AI 引擎: {', '.join(ai) if ai else '未安装（当前使用内置经典 DSP 引擎）'}")
    print(f"Python: {sys.executable}")
    print("关闭此窗口即可停止服务。")
    webbrowser.open(url)
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        get_job_manager().shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
