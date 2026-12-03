"""One-click launcher: starts the Streamlit site and opens it in Chrome.

Run with VS Code's "Run Python File" button (uses the selected .venv interpreter).
Stop the site with Ctrl+C in the terminal or by closing the terminal.
"""
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

PORT = 8501
URL = f"http://localhost:{PORT}"
HERE = Path(__file__).resolve().parent

CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
]


def port_open() -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def open_in_chrome() -> None:
    chrome = next((p for p in CHROME_PATHS if Path(p).exists()), None)
    if chrome:
        subprocess.Popen([chrome, URL])
    else:
        print("Chrome not found, opening default browser instead.")
        webbrowser.open(URL)


def main() -> None:
    if port_open():  # site already running from an earlier launch
        print(f"Site already running at {URL}")
        open_in_chrome()
        return
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py",
         "--server.port", str(PORT), "--server.headless", "true"],
        cwd=HERE,
    )
    for _ in range(120):  # wait up to 60 s for the server
        if port_open():
            break
        if proc.poll() is not None:
            sys.exit(f"Streamlit exited with code {proc.returncode}; see the error above.")
        time.sleep(0.5)
    print(f"Site running at {URL}")
    open_in_chrome()
    proc.wait()


if __name__ == "__main__":
    main()
