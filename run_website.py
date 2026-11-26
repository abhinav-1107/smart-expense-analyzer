"""
Run the Smart Expense Analyzer website from VS Code.

Open this file in VS Code and press the Run button (the ▷ at the top right).
The website opens in your browser automatically (the address is printed below).
Press Ctrl + C in the terminal (or the bin icon) to stop it.
"""
import os
import socket
import subprocess
import sys
import threading
import webbrowser

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from the project folder

# Install the libraries the first time (skipped if already installed)
try:
    import streamlit, plotly, sklearn, pandas  # noqa: F401
except ImportError:
    print("Installing required libraries (first time only)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=False)

def free_port(start=8501, end=8520):
    """First port not already used (an older copy of the website may still be running)."""
    for p in range(start, end):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return str(p)
            except OSError:
                continue
    return str(start)


PORT = free_port()
print(f"Starting the website... it will open at http://localhost:{PORT}")
threading.Timer(6, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py",
                "--server.headless", "true", "--server.port", PORT])
