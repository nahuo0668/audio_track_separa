# tools/

Development helpers. None of these are required at runtime.

| script | purpose |
|---|---|
| `synth_demo.py` | generate a synthetic stereo "song" (mix + reference stems) for tests and demos |
| `evaluate.py` | SDR / SI-SDR of separated stems against reference stems |
| `benchmark.py` | run engines × quality presets on a labelled folder and print a comparison table |
| `server_smoke.py` | start the HTTP server, upload, separate, stream and delete a job (no pytest) |
| `cli_smoke.py` | exercise every CLI command |
| `run_checks.py` | run pytest + both smoke tests in one go |
| `serve.py` | launcher for the local web UI |

Typical session:

```bash
python tools/synth_demo.py data/demo
python tools/benchmark.py data/demo --presets fast,balanced,high
python tools/run_checks.py
```
