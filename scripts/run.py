#!/usr/bin/env python3
"""Run the published clients on RudderBench tasks; only 'live' uses a real model provider."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from model_config import MODEL, MODELS, local_setting, model_key_name, model_provider, supports_recorded_effort
from outcomes import PERMISSION_MODES
from run_state import JOB_NAME, current_attempt, job_alive, read_json
from runner import AGENTS
from server import RUNS, attach_or_start
from task_environment import load_dataset
from verify_results import verify


def wait_for_results(job):
    _, attempt = current_attempt(job)
    result = attempt / "results.json"
    print(f"运行 {job.name}。结果写入 {attempt.relative_to(ROOT)}/results.json", flush=True)
    progress = attempt / "progress.json"
    previous = None
    while not result.is_file():
        if not job_alive(job) and not result.is_file():
            raise ValueError(f"工作进程已退出，请检查 {attempt.relative_to(ROOT)}/worker.log。可用 resume 续跑。")
        if progress.is_file():
            state = read_json(progress)
            done = state["complete"]
            if done != previous:
                print(f"  {done}/{state['total']} 个组合已结束", flush=True)
                previous = done
        time.sleep(1)
    verify(job)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("smoke", "offline", "live", "resume", "watch", "list"))
    cli.add_argument("--run", help="ID of a local run for resume or watch")
    cli.add_argument("--profile", help="Saved model and sampling configuration from list; creates a NEW run")
    cli.add_argument("--model", choices=MODELS)
    cli.add_argument("--provider", choices=("zhipu", "dashscope", "nowcoding"))
    cli.add_argument("--effort", choices=("default", "low", "high", "max"))
    cli.add_argument("--permission-mode", choices=PERMISSION_MODES)
    cli.add_argument("--max-samples", type=int, choices=range(1, 11), metavar="1..10")
    cli.add_argument("--jobs", type=int)
    cli.add_argument("--case", action="append", metavar="CASE_ID")
    cli.add_argument("--agent", action="append", choices=AGENTS)
    args = cli.parse_args()
    specs = json.loads((ROOT / "configs/profiles.json").read_bytes())
    if args.action == "list":
        for name, r in specs.items():
            print(name, f"max_samples={r['max_samples']}", f"jobs={r['jobs']}")
        return
    if args.action in ("resume", "watch"):
        if not args.run or not JOB_NAME.fullmatch(args.run) or (RUNS / args.run).is_symlink():
            cli.error("Supply a valid local --run ID for resume/watch.")
        if any(v is not None for v in (args.case, args.agent, args.model, args.provider, args.effort,
                                       args.permission_mode, args.max_samples, args.profile)):
            cli.error("resume/watch use the configuration recorded in job.json.")
        job = RUNS / args.run
        if args.action == "watch":
            wait_for_results(job)
            return
        old = read_json(job / "job.json")
        args.offline, args.model, args.provider = old["offline"], old["model"], old["provider"]
    else:
        if args.run:
            cli.error("--run is for resume/watch.")
        args.offline = args.action != "live"
        if args.profile:
            if args.action != "live" or args.profile not in specs:
                cli.error("Use live --profile with an ID printed by list.")
            if any(v is not None for v in (args.model, args.provider, args.effort, args.permission_mode)):
                cli.error("--profile already fixes the model, provider, effort and permission mode.")
            spec = specs[args.profile]
            args.model, args.provider = spec["model"], spec["provider"]
            args.effort, args.permission_mode = spec["effort"], spec["permission_mode"]
            args.max_samples = args.max_samples if args.max_samples is not None else spec["max_samples"]
            args.jobs = args.jobs if args.jobs is not None else spec["jobs"]
        args.model = args.model or MODEL
        args.provider = model_provider(args.model, args.provider)
        args.effort = args.effort or ("low" if supports_recorded_effort(args.model, "low") else "default")
        if not supports_recorded_effort(args.model, args.effort):
            cli.error("Invalid effort for the selected model.")
        args.permission_mode = args.permission_mode or "observe"
        args.max_samples = args.max_samples if args.max_samples is not None else 1
        if args.action == "smoke" and not args.case:
            args.case = ["01-01-A"]
        if args.case and not set(args.case) <= {c["id"] for c in load_dataset()["cases"]}:
            cli.error("Unknown RudderBench case ID.")
    if (platform.system(), platform.machine()) != ("Linux", "x86_64") or os.geteuid() != 0:
        cli.error("Run the Docker matrix on Linux x86_64 with sudo (per-episode socket ownership).")
    if not (ROOT / ".runtime/images.json").is_file():
        cli.error("Build and verify the clients first with python3 scripts/setup.py.")
    args.dataset, args.attach, args.resume = "rudderbench", False, args.action == "resume"
    secret = "" if args.offline else local_setting(model_key_name(args.model, args.provider))
    job = attach_or_start(args, supplied_key=secret)
    wait_for_results(job)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已退出进度显示，工作进程继续运行。可用 watch --run 查看。")
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
