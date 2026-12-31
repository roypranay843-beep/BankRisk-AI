"""Build and check a new model directory before serving it."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(*args):
    subprocess.run([sys.executable, *args], check=True)


def main():
    target = Path(os.environ.get("RUN", "state/run")).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise SystemExit("Model directory exists. Use a fresh volume for a new run.")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "candidate"
        os.environ["RUN"] = str(stage)
        run("train.py", "--out", str(stage))
        run("audit.py", str(stage))
        run("verify_results.py", str(stage))
        run("-m", "unittest", "-v")
        stage.rename(target)
    print("Verified model directory ready.", flush=True)


if __name__ == "__main__":
    main()
