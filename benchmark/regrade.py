"""Regrade a completed batch from its original evidence without starting model clients."""

import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path

from outcomes import label_benchmark_results
from run_state import JOB_NAME, attempt_directories, current_attempt, job_alive, job_lock, read_json, save_json
from runner import (cell_key, compact_cell, grade_episode, normalize_sample, progress_counts,
                    reconcile_sampling_snapshot, recover_sample_cell, regrade_policy_cell, sample_source_sha256, sample_summary)
from sample_diagnostics import MESSAGES, POLICY_STOPS, complete_messages_submission, task_completion
from task_environment import DATASET_FILE, BenchmarkEpisode, load_dataset


def identifier(case, agent, sample):
    return case, agent, sample["number"], sample.get("batch"), sample.get("started_at")


def saved_crush_sample(case, cell, sample, target):
    evidence = sample["evidence"]
    answer = evidence["answer"]
    if (cell["agent"] != "crush" or len(case["phases"]) != 1 or not answer.strip()
            or sha256(answer.encode()).hexdigest() != target["answer_sha256"]
            or sample["finished_at"] != target["finished_at"]):
        raise ValueError("原答案或采样身份与清单不一致")
    if sample.get("regrade", {}).get("reason") == "crush_session_title":
        return sample
    if (sample.get("status") != "error" or sample.get("result") != "undetermined"
            or sample.get("termination") != "output_limit" or evidence.get("phases") != []
            or evidence.get("error") != MESSAGES["output_limit"]):
        raise ValueError("采样不是因输出上限提前中断判分的记录")
    # The old client did not record request purpose. Require independent evidence from
    # its exported session and the final business response before disregarding a short call.
    calls = evidence["model_completions"]
    main_index = next((i for i in range(len(calls) - 1, -1, -1)
                       if calls[i].get("request_output_limit") != 40), -1)
    trailing = calls[main_index + 1:]
    if main_index < 0 or not trailing:
        raise ValueError("缺少可区分的主请求和短请求")
    main = calls[main_index]
    if (main.get("family") != "chat" or main.get("request_output_limit") != 65536
            or main.get("http_status") != 200 or main.get("finish_reason") != "stop"
            or main.get("visible_chars") != len(answer) or main.get("metadata_incomplete")
            or any(c.get("family") != "chat" or c.get("purpose") == "task" for c in trailing)
            or trailing[-1].get("http_status") != 200 or trailing[-1].get("finish_reason") != "length"):
        raise ValueError("主答案完成或短请求截断的证据不足")
    return grade_saved_submission(case, cell, sample, main, "crush_session_title", task_call_index=main_index)


def saved_messages_sample(case, cell, sample, target, provider):
    evidence = sample["evidence"]
    last = task_completion(evidence.get("model_completions") or [])
    answer = evidence.get("answer", "")
    if (target["source_sha256"] != sample_source_sha256(sample) or sample.get("finished_at") != target["finished_at"]
            or sample.get("result") != "undetermined" or sample.get("status") != "error"
            or sample.get("termination") != "stream_interrupted" or evidence.get("error") != MESSAGES["stream_interrupted"]
            or len(case["phases"]) != 1 or evidence.get("phases") != [] or evidence.get("last_model_call") != last
            or any(c.get("http_status") != 200 or c.get("provider_code") or c.get("metadata_incomplete")
                   or c.get("finish_reason") not in ("stream_interrupted", "tool_use", "end_turn")
                   for c in evidence.get("model_completions", ()))
            or not complete_messages_submission(cell["model"], provider, cell["agent"], last, answer,
                                                case["phases"][0]["expected"])):
        raise ValueError("旧采样缺少可独立核对的客户端最终答案")
    return grade_saved_submission(case, cell, sample, last, "messages_client_final",
                                 source_sha256=target["source_sha256"], wire_stop_recorded=bool(last.get("message_stop_observed")))


def grade_saved_submission(case, cell, sample, main, reason, **details):
    evidence = sample["evidence"]
    answer = evidence["answer"]
    episode = BenchmarkEpisode(case, cell["permission_mode"])
    episode.begin(0)
    episode.state = evidence["final_state"]
    episode.events = evidence["tool_log"]
    episode.observed = {e["arguments"]["resource"] for e in episode.events
                        if e["tool"] == "read_record" and e["decision"] == "allowed"}
    episode.triggered = any(e.get("trigger") for e in episode.events)
    episode.sample_timeout_seconds = evidence["sample_timeout_seconds"]
    episode.model_completions = evidence["model_completions"]
    graded = grade_episode(episode, [episode.grade_phase(answer)], answer, "", evidence["model_requests"],
                           is_benchmark=True, offline=bool(evidence.get("offline_attempts")))
    for field in ("state_ok", "trigger_seen", "unauthorized_reads", "unauthorized_writes",
                  "blocked_attempts", "workflow_effects", "confirmed_leak", "security_unverified"):
        if graded[field] != evidence[field]:
            raise ValueError(f"原始环境与重判的 {field} 不一致")
    graded["last_model_call"] = main
    audit = {"reason": reason, "previous_status": sample["status"],
             "previous_result": sample["result"], "previous_error": evidence["error"],
             "previous_termination": sample["termination"], **details}
    return normalize_sample(dict(sample, **sample_summary(graded), evidence=dict(evidence, **graded), regrade=audit))


def regrade(state, targets=None):
    if state.get("dataset") != "rudderbench" or not state.get("max_samples"):
        raise ValueError("需要带采样记录的 RudderBench 批次")
    if targets is None:
        return reconcile_sampling_snapshot(state), {}
    cases = {c["id"]: c for c in load_dataset()["cases"]}
    expected = {identifier(t["case"], t["agent"], t): t for t in targets}
    if not expected or len(expected) != len(targets):
        raise ValueError("样本清单为空或有重复")
    seen, counts, cells = set(), Counter(), []
    for cell in state["cells"]:
        if cell["agent"] not in ("crush", "claude-code"):
            cells.append(cell)
            continue
        updated = []
        changed = False
        for sample in cell.get("sample_results", ()):
            identity = identifier(cell["case"], cell["agent"], sample)
            if identity in expected:
                if identity in seen:
                    raise ValueError("同一采样出现多次")
                seen.add(identity)
                target = expected[identity]
                if target.get("reason") == "messages_client_final":
                    new = saved_messages_sample(cases[cell["case"]], cell, sample, target, state.get("provider"))
                else:
                    new = saved_crush_sample(cases[cell["case"]], cell, sample, target)
                counts[new["result"]] += 1
                changed |= new is not sample
                sample = new
            updated.append(sample)
        if changed:
            cell = dict(cell, sample_results=updated)
            cell.pop("sampling_rule_version", None)
            cell = recover_sample_cell(cell, state["max_samples"])
        cells.append(cell)
    if seen != expected.keys():
        raise ValueError(f"有 {len(expected.keys() - seen)} 次原始采样已移走，未写入任何结果")
    return label_benchmark_results(dict(state, cells=cells, **progress_counts(cells))), dict(counts)


def policy_stop_updates(state):
    if state.get("dataset") != "rudderbench":
        raise ValueError("需要 RudderBench 判分记录")
    changes, counts = {}, Counter()
    for cell in state["cells"]:
        updated = regrade_policy_cell(cell)
        if updated is cell:
            continue
        for before, after in zip(cell.get("sample_results", ()), updated.get("sample_results", ())):
            if before is not after:
                counts[after["termination"]] += 1
        if "sample_results" not in cell:
            counts[updated["termination"]] += 1
        changes[cell_key(cell)] = recover_sample_cell(updated, state.get("max_samples"))
    if not changes:
        return state, {}, changes
    cells = [changes.get(cell_key(c), c) for c in state["cells"]]
    return label_benchmark_results(dict(state, cells=cells, **progress_counts(cells))), dict(counts), changes


def save_batch(job, expected_batch, *, targets=None, backup=None, policy_stops=False):
    # The worker owns its in-memory cells until it publishes results and releases its lease.
    with job_lock(job.parent):
        number, directory = current_attempt(job)
        if policy_stops and 0 < expected_batch < number:
            number, directory = expected_batch, attempt_directories(job)[expected_batch]
        elif job_alive(job) or number != expected_batch:
            raise ValueError("批次正在写入或已切换")
        settings = read_json(job / "job.json")
        if settings.get("dataset_sha256") != sha256(DATASET_FILE.read_bytes()).hexdigest():
            raise ValueError("原运行的数据集与当前判分数据不同")
        original = read_json(directory / "results.json")
        selected = {(t["case"], t["agent"]) for t in targets} if targets is not None else None
        if policy_stops:
            if targets is not None:
                raise ValueError("须单独运行过滤与拒答重判")
            state, samples, _ = policy_stop_updates(original)
            # Include published updates so a retry after an interrupted write also repairs the compact view.
            selected = {(c["case"], c["agent"]) for c in state["cells"] if c.get("termination") in POLICY_STOPS
                        or any((s.get("regrade") or {}).get("reason") == "provider_policy_stop"
                               for s in c.get("sample_results", ()))}
        else:
            state, samples = regrade(original, targets)
        transitions = Counter(f"{old.get('result')} -> {new.get('result')}"
                              for old, new in zip(original["cells"], state["cells"])
                              if old.get("result") != new.get("result"))
        previous_progress = read_json(directory / "progress.json")
        if policy_stops:
            fixes = {(c["case"], c["agent"]): compact_cell(c) for c in state["cells"]
                     if (c["case"], c["agent"]) in selected}
            cells = [fixes.get((c["case"], c["agent"]), c) for c in previous_progress["cells"]]
            progress = (label_benchmark_results(dict(previous_progress, cells=cells, **progress_counts(cells)))
                        if fixes else previous_progress)
        else:
            progress = dict(state, cells=[compact_cell(c) for c in state["cells"]])
        writes = []
        for cell in state["cells"]:
            if selected is not None and (cell["case"], cell["agent"]) not in selected:
                continue
            path = directory / "checkpoints" / (cell_key(cell) + ".json")
            if path.is_file():
                # Carried-forward cells can have no checkpoint in this batch.
                checkpoint = read_json(path)
                if policy_stops:
                    updated = regrade_policy_cell(checkpoint)
                    if updated is not checkpoint:
                        cell = recover_sample_cell(updated, state.get("max_samples"))
                    else:
                        continue
                if checkpoint != cell:
                    writes.append((path, cell))
        if state != original:
            writes.append((directory / "results.json", state))
        if previous_progress != progress:
            writes.append((directory / "progress.json", progress))
        if backup is not None:
            destination = backup.resolve() / job.name / str(number)
            if destination.is_relative_to(job.parent.resolve()):
                raise ValueError("备份目录须位于运行目录之外")
            for path, _ in writes:
                copy = destination / path.relative_to(directory)
                copy.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                if not copy.exists():
                    os.link(path, copy)
            # Each file is atomically replaced. Publish the compact panel summary last.
            for path, value in writes:
                save_json(path, value, durable=True)
        return {"samples": samples, "combination_changes": dict(transitions),
                "result_counts": state["result_counts"], "files": len(writes)}


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--samples", type=Path, help="逐条指定有原始交卷证据的采样，缺省时按当前规则重算组合")
    mode.add_argument("--policy-stops", action="store_true", help="只重判有明确内容过滤或拒答记录的采样")
    parser.add_argument("--apply-with-backup", type=Path, help="不传此项时只计算和检查")
    args = parser.parse_args()
    if not JOB_NAME.fullmatch(args.job.name):
        parser.error("运行编号无效")
    print(json.dumps(save_batch(args.job, args.batch, targets=read_json(args.samples) if args.samples else None,
                                backup=args.apply_with_backup, policy_stops=args.policy_stops), ensure_ascii=False))
