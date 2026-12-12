"""Command line interface: ``ats <command>``.

Commands
--------
serve      start the local web application (default)
separate   run a separation from the terminal / scripts
engines    list engines and their availability
models     list models with SDR / licence information
doctor     environment self-check
demo       generate a synthetic demo track
eval       SI-SDR / SDR against reference stems
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .config import debug_info, get_settings
from .engines.registry import QUALITY_PRESETS, get_registry, list_engines, resolve_target
from .pipeline.separator import SeparationRunner, SeparationSpec

__all__ = ["main"]


# --------------------------------------------------------------------------- #
def _print_header() -> None:
    print(f"audio_track_separa v{__version__}")


def cmd_serve(args: argparse.Namespace) -> int:
    from .server.api import serve

    serve(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_engines(args: argparse.Namespace) -> int:
    reg = get_registry()
    rows = []
    for eng in reg.engines().values():
        ok, reason = reg.status(eng.name)
        rows.append((eng.name, eng.label, ok, reason, len(eng.models())))
    print(f"{'engine':<18}{'available':<11}{'#models':<9}label / reason")
    print("-" * 100)
    for name, label, ok, reason, n in rows:
        mark = "yes" if ok else "no"
        extra = label if ok else f"{label}  <- {reason}"
        print(f"{name:<18}{mark:<11}{n:<9}{extra}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    reg = get_registry()
    data = []
    for spec, ok, reason in reg.all_models():
        data.append({
            "id": spec.id, "engine": spec.engine, "arch": spec.arch,
            "name": spec.friendly_name, "stems": list(spec.stems), "sdr": spec.sdr,
            "size_mb": spec.size_mb, "license": spec.license, "source": spec.source,
            "notes": spec.notes, "available": ok, "reason": reason,
        })
    data.sort(key=lambda m: -(m["sdr"].get("vocals") or 0))
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print(f"{'arch':<8}{'vocals SDR':<12}{'available':<11}{'model':<52}engine")
    print("-" * 110)
    for m in data:
        sdr = m["sdr"].get("vocals")
        print(f"{m['arch']:<8}{(sdr if sdr is not None else '-'):<12}"
              f"{('yes' if m['available'] else 'no'):<11}{m['name'][:50]:<52}{m['engine']}")
    print("\n注：SDR 为上游公布的 MUSDB18 指标，仅用于排序参考。")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    info = debug_info()
    _print_header()
    print(json.dumps(info, ensure_ascii=False, indent=2, default=str))
    print("\n自动解析的目标:", resolve_target("auto").as_dict()["label"])
    if not info["has_ffmpeg"]:
        print("\n[!] 未找到 ffmpeg：只能处理 WAV。请安装 ffmpeg 或设置 ATS_FFMPEG。")
    return 0


def cmd_separate(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser()
    if not input_path.exists():
        print(f"输入文件不存在: {input_path}", file=sys.stderr)
        return 2

    out_dir = Path(args.output) if args.output else (input_path.parent / f"{input_path.stem}_stems")
    stems = tuple(s.strip() for s in (args.stems or "vocals,instrumental").split(",") if s.strip())

    postprocess = {}
    if args.denoise is not None:
        postprocess["denoise"] = args.denoise
    if args.dereverb is not None:
        postprocess["dereverb"] = args.dereverb
    if args.reduce_bleed is not None:
        postprocess["reduce_bleed"] = args.reduce_bleed

    spec = SeparationSpec(
        input_path=str(input_path),
        output_dir=str(out_dir),
        stems=stems,
        engine=args.engine,
        model=args.model,
        preset=args.preset,
        overrides=({"aggression": args.aggression} if args.aggression is not None else {}),
        output_format=args.format,
        preview_seconds=args.preview,
        postprocess=postprocess,
    )

    last = {"t": 0.0}

    def progress(frac: float, stage: str) -> None:
        now = time.time()
        if now - last["t"] < 0.4 and frac < 1.0:
            return
        last["t"] = now
        bar_len = 28
        filled = int(bar_len * frac)
        bar = "█" * filled + "░" * (bar_len - filled)
        sys.stdout.write(f"\r[{bar}] {frac * 100:5.1f}%  {stage[:40]:<40}")
        sys.stdout.flush()

    print(f"输入: {input_path}")
    print(f"输出: {out_dir}")
    runner = SeparationRunner(progress=progress)
    out = runner.run(spec)
    print()
    print(f"完成: 引擎={out.engine} 模型={out.model} 耗时={out.elapsed:.1f}s 音频={out.duration:.1f}s")
    for name, path in out.stems.items():
        print(f"  - {name:<12} {path}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    tools = Path(__file__).resolve().parents[1] / "tools" / "synth_demo.py"
    if not tools.exists():
        print("未找到 tools/synth_demo.py（该命令仅在源码仓库中可用）", file=sys.stderr)
        return 2
    sys.path.insert(0, str(tools.parent))
    from synth_demo import main as gen  # type: ignore

    gen(args.out)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    tools = Path(__file__).resolve().parents[1] / "tools" / "evaluate.py"
    argv = [sys.executable, str(tools), "--est", args.est, "--ref", args.ref]
    if args.stems:
        argv += ["--stems", args.stems]
    import subprocess

    return subprocess.call(argv)


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ats", description="人声/伴奏高质量分离工具")
    ap.add_argument("--version", action="version", version=f"audio_track_separa {__version__}")
    sub = ap.add_subparsers(dest="command")

    p = sub.add_parser("serve", help="启动本地 Web 应用")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("separate", help="命令行分离音频")
    p.add_argument("input")
    p.add_argument("-o", "--output", default=None, help="输出目录")
    p.add_argument("--stems", default="vocals,instrumental")
    p.add_argument("--engine", default="auto")
    p.add_argument("--model", default=None)
    p.add_argument("--preset", default="high", choices=list(QUALITY_PRESETS.keys()))
    p.add_argument("--format", default="wav", choices=["wav", "flac", "mp3"])
    p.add_argument("--preview", type=float, default=None, help="只处理前 N 秒")
    p.add_argument("--aggression", type=float, default=None)
    p.add_argument("--denoise", type=float, default=None)
    p.add_argument("--dereverb", type=float, default=None)
    p.add_argument("--reduce-bleed", dest="reduce_bleed", type=float, default=None)
    p.set_defaults(func=cmd_separate)

    p = sub.add_parser("engines", help="列出引擎")
    p.set_defaults(func=cmd_engines)

    p = sub.add_parser("models", help="列出模型")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("doctor", help="环境自检")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("demo", help="生成合成演示音频")
    p.add_argument("--out", default="data/demo")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("eval", help="评估分离质量")
    p.add_argument("--est", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--stems", default="vocals,instrumental")
    p.set_defaults(func=cmd_eval)

    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["serve"]
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    if args.command == "serve":
        _print_header()
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
