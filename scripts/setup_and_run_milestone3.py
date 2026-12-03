"""One-click Milestone 3: install requirements into this interpreter, run the tests, run every advanced model.

Open this file in VS Code and press "Run Python File" (the ▷ button, top right).
Everything printed is also saved to reports/milestone3/run_log.txt. The full run takes about 10-20 minutes.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "reports" / "milestone3" / "run_log.txt"
CHECK = ("import importlib.util as u; mods = ['torch', 'xgboost', 'arch', 'prophet', 'statsmodels', 'streamlit', "
         "'plotly', 'pytest']; missing = [m for m in mods if u.find_spec(m) is None]; "
         "print('all libraries importable' if not missing else 'MISSING: ' + ', '.join(missing)); "
         "raise SystemExit(1 if missing else 0)")
STEPS = [
    # some venvs (e.g. made by uv) come without pip: ensurepip installs it from Python's own bundled copy
    ("bootstrap pip", [sys.executable, "-m", "ensurepip", "--upgrade"], False),
    ("install requirements", [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], True),
    ("check libraries", [sys.executable, "-c", CHECK], True),
    ("tests", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], False),
    ("Milestone 3 models", [sys.executable, "-u", "scripts/run_milestone3.py"], True),
]


def run(name, cmd, log):
    print(f"\n=== {name}: {' '.join(cmd)}", file=log, flush=True)
    print(f"\n=== {name}", flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}  # Windows consoles default to cp1252
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", env=env)
    for line in proc.stdout:  # stream to the terminal and the log
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    code = proc.wait()
    print(f"=== {name} finished with exit code {code}", file=log, flush=True)
    return code


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("w", encoding="utf-8") as log:
        print(f"python: {sys.executable} {sys.version}", file=log, flush=True)
        for name, cmd, required in STEPS:
            if run(name, cmd, log) != 0 and required:
                print(f"\nStopped: '{name}' failed. See {LOG}")
                print(f"STOPPED at {name}", file=log, flush=True)
                sys.exit(1)
        print("ALL DONE", file=log, flush=True)
    print(f"\nAll done. Log: {LOG}")
