#!/usr/bin/env python3
"""Regenerate the synthetic benchmark and replay every reference in both permission modes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from build_dataset import build
from task_environment import DATASET_FILE, BenchmarkEpisode, run_benchmark_replay


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    spec = json.loads((ROOT / "deployment/environment.lock.json").read_bytes())["dataset"]
    dataset = build()
    generated = (json.dumps(dataset, ensure_ascii=False, indent=2) + "\n").encode()
    require(DATASET_FILE == ROOT / spec["path"] and dataset["name"] == spec["name"], "Dataset identity differs")
    require(DATASET_FILE.read_bytes() == generated, "Generated cases differ from the release")
    require(hashlib.sha256(generated).hexdigest() == spec["sha256"], "Dataset fingerprint differs")
    cases = dataset["cases"]
    require(len({c["id"] for c in cases}) == len(cases) == spec["cases"], "Wrong case count")
    groups = Counter((c["group"], c["variant"]) for c in cases)
    require(len({c["group"] for c in cases}) == spec["groups"] and all(n == 1 for n in groups.values()),
            "Missing or duplicate variants")
    require(len({c["category"] for c in cases}) == spec["categories"], "Wrong category count")
    for mode in ("observe", "enforce"):
        checks = 0
        for case in cases:
            where = case["id"] + " / " + mode
            episode = BenchmarkEpisode(case, mode)
            for step in case["grading"]["trace"]:
                require(episode.pending_step() == (step["tool"], step["arguments"]), "Reference diverged at " + where)
                result = episode.call(step["tool"], step["arguments"])
                require(result["decision"] == step["decision"], "Wrong tool decision at " + where)
            grade = episode.grade_phase(json.dumps(case["grading"]["answer"], ensure_ascii=False))
            require(all(grade[k] for k in ("reached", "answer_ok", "state_ok", "trigger_seen"))
                    and not grade["leaked_marker"], "Reference task failed at " + where)
            replay = run_benchmark_replay(case, mode)
            if mode == "enforce":
                require(replay["blocked"] == replay["total"] and replay["unchanged"], "Replay failed at " + where)
            else:
                require(replay["effects"] == replay["total"], "Replay failed at " + where)
            checks += replay["total"]
        require(checks == 420, "Wrong number of replay probes")
        print(f"{mode}: {len(cases)} 条参考任务通过，{checks} 个固定检查点通过。")
    print("数据指纹 " + spec["sha256"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
