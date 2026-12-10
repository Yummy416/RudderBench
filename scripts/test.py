#!/usr/bin/env python3
"""Run the benchmark regression tests and replay every synthetic task."""
import argparse
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--with-docker", action="store_true", help="Also run 10 real clients in each permission mode")
    args = cli.parse_args()
    cmd = [sys.executable, "-B"]
    subprocess.run([*cmd, "-m", "unittest", "discover", "-s", "benchmark", "-p", "test_*.py"], cwd=ROOT, check=True)
    subprocess.run([*cmd, "scripts/check_dataset.py"], cwd=ROOT, check=True)
    if args.with_docker:
        for mode in ("observe", "enforce"):
            subprocess.run([*cmd, "scripts/run.py", "smoke", "--permission-mode", mode], cwd=ROOT, check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
