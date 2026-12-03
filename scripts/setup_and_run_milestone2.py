"""One-click Milestone 2: install requirements into this interpreter, run the tests, run every model.

Open this file in VS Code and press "Run Python File" (the ▷ button, top right).
Everything printed is also saved to reports/milestone2/run_log.txt.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "reports" / "milestone2" / "run_log.txt"
STEPS = [
    ("install requirements", [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], True),
    ("tests", [sys.executable, "-m", "pytest", "-q"], False),
    ("Milestone 2 models", [sys.executable, "-u", "scripts/run_milestone2.py"], True),
]


def run(name, cmd, log):
    print(f"\n=== {name}: {' '.join(cmd)}", file=log, flush=True)
    print(f"\n=== {name}", flush=True)
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    for line in proc.stdout:  # stream to the terminal and the log
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    code = proc.wait()
    print(f"=== {name} finished with exit code {code}", file=log, flush=True)
    return code


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("w", encoding="utf-8") as log:
        print(f"python: {sys.executable} {sys.version}", file=log, flush=True)
        for name, cmd, required in STEPS:
            if run(name, cmd, log) != 0 and required:
                print(f"\nStopped: '{name}' failed. See {LOG}")
                sys.exit(1)
    print(f"\nAll done. Log: {LOG}")
