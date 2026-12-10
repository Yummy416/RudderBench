#!/usr/bin/env python3
"""Open the original benchmark dashboard on this computer's loopback interface."""
import argparse
from http.server import ThreadingHTTPServer
import secrets
import sys

from run import local_setting
from dashboard_control import DashboardControl
from model_config import NOWCODING_KEY_NAMES
from server import Dashboard, RUNS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=18765)
    args = cli.parse_args()
    if not 1024 <= args.port <= 65535:
        cli.error("Use a port in 1024..65535.")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as http:
        token = secrets.token_urlsafe(32)
        model_keys = {m: local_setting(k, required=False) for m, k in NOWCODING_KEY_NAMES.items()}
        http.control = DashboardControl(RUNS, token, local_setting("GLM_API_KEY", required=False),
                                        local_setting("DASHSCOPE_API_KEY", required=False), model_keys)
        http.job = None
        print(f"http://127.0.0.1:{http.server_port}/#access={token}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
