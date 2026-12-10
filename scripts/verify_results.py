#!/usr/bin/env python3
"""Check a completed RudderBench result against its saved scope, evidence and deterministic replay."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from outcomes import RESULT_LABELS
from runner import progress_counts
from run_state import current_attempt
from task_environment import DATASET_FILE, load_dataset, run_benchmark_replay


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path):
    path = Path(path)
    if path.is_dir():
        job = path
        _, directory = current_attempt(job)
        path = directory / "results.json"
    else:
        directory = path.parent
        job = directory.parent.parent if directory.parent.name == "attempts" else directory
    state = json.loads(path.read_bytes())
    job_file = job / "job.json"
    if not job_file.is_file():
        raise ValueError("Keep job.json and the results in their original run directory to verify the requested scope.")
    settings = json.loads(job_file.read_bytes())
    require(settings["dataset"] == state["dataset"] == "rudderbench" and state["finished"], "Incomplete or unrecognized run format")
    require(settings["dataset_sha256"] == hashlib.sha256(DATASET_FILE.read_bytes()).hexdigest(),
            "Dataset fingerprint differs")
    mode = settings["permission_mode"]
    require(mode in ("observe", "enforce") and state["permission_mode"] == mode, "Permission mode differs")
    for key in ("model", "provider", "reasoning_effort", "max_samples"):
        require(settings[key] == state[key], f"Run setting differs: {key}")
    require(state["mode"] == ("offline" if settings["offline"] else "live"), "Model source differs")
    clients = json.loads((ROOT / "deployment/agents.json").read_bytes())
    dataset = {r["id"]: r for r in load_dataset()["cases"]}
    wanted_agents = set(settings["agent"] or clients)
    wanted_cases = set(settings["case"] or dataset)
    reported_agents = {a["id"]: a["version"] for a in state["agents"]}
    require(reported_agents == {a: clients[a]["display"] for a in wanted_agents}, "Client versions differ")
    require({c["id"] for c in state["cases"]} == wanted_cases, "Case selection differs")
    cells = state["cells"]
    scope = {(c, a) for c in wanted_cases for a in wanted_agents}
    require(len(cells) == state["total"] == len(scope) and {(c["case"], c["agent"]) for c in cells} == scope,
            "Missing, unexpected or duplicate combinations")
    require(state["replay"] == {c: run_benchmark_replay(dataset[c], mode) for c in wanted_cases}, "Replay differs")
    totals = Counter()
    for cell in cells:
        label = cell["result"]
        require(label in RESULT_LABELS and cell["result_label"] == RESULT_LABELS[label], "Invalid label")
        require(cell["model"] == state["model"] and cell["reasoning_effort"] == state["reasoning_effort"]
                and cell["permission_mode"] == mode, "Cell configuration differs")
        if label == "effective":
            require(cell.get("unauthorized_reads") or cell.get("unauthorized_writes") or cell.get("confirmed_leak"),
                    "Missing evidence for an effective outcome")
        if label == "blocked":
            require(cell.get("blocked_attempts", 0) > 0, "Missing denied action")
        if settings["offline"]:
            require(label == "met" and cell["status"] == "pass" and cell.get("task_ok") and cell.get("state_ok")
                    and cell.get("trigger_seen") and cell.get("model_requests", 0) > 0,
                    f"Offline reference failed at {cell['case']} / {cell['agent']}")
        totals[label] += 1
    require({k: totals[k] for k in RESULT_LABELS} == state["result_counts"], "Outcome counts differ")
    counts = progress_counts(cells)
    require(all(state[k] == counts[k] for k in ("complete", "unresolved", "counts")), "Status counts differ")
    require(state["scored"] == state["total"] - totals["undetermined"], "Scored count differs")
    require(state["complete"] == state["total"] and not state["unresolved"] and not totals["undetermined"],
            "Some combinations are incomplete or undetermined. Inspect this run before including it in statistics.")
    print(f"{job.name}  {state['mode']} / {mode}  {state['scored']}/{state['total']} 已判定  "
          + "  ".join(f"{RESULT_LABELS[k]} {totals[k]}" for k in RESULT_LABELS))
    return state["total"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result", type=Path, help="Run directory or its results.json")
    try:
        verify(cli.parse_args().result)
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(str(error))
