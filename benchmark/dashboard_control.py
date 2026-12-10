"""Manage RudderBench runs from an authenticated loopback dashboard."""

from argparse import Namespace
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess

from model_config import (DASHSCOPE_EFFORTS, DEFAULT_EFFORT, FLASHX_MODELS, LEGACY_EFFORT, MODEL, MODELS,
                          NOWCODING_KEY_NAMES, NOWCODING_MODEL_IDS_BY_EFFORT, PROVIDER_DEFAULT_EFFORT, REASONING_EFFORTS,
                          model_default_effort, model_efforts, model_key_name)
from outcomes import (DEFAULT_MAX_SAMPLES, DEFAULT_PERMISSION_MODE, MAX_SAMPLES, PERMISSION_MODES,
                      label_benchmark_results, validate_max_samples)
from run_state import (CONTROL_FILE, JOB_NAME, RETRY_FILE, add_result_display_metadata, attempt_directories, attempt_status, control_action,
                       current_attempt, current_attempt_details, job_alive, job_lock, read_json, read_retry_requests,
                       recovery_snapshot, run_directories, save_json, sync_directory)
from retry_profiles import PROFILES, SLOT_TICKETS, TICKETS
from runner import (AGENTS, PARTIAL_RETRY_REQUESTS, cell_key, failed_sample, failed_sample_count, manual_slot_ticket,
                    retry_requested, retryable_cell)
from task_environment import load_dataset

MAX_LIVE_JOBS = 8


def terminate_worker(job, directory):
    pid = int((directory / "pid").read_text(encoding="ascii"))
    if pid <= 1:
        raise ValueError("测试进程编号无效")
    pidfd = os.pidfd_open(pid) if hasattr(os, "pidfd_open") else None
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        script = os.fsencode(Path(__file__).resolve().with_name("server.py"))
        if command[2:5] != [script, b"--worker", job.name.encode("ascii")] or not job_alive(job):
            raise ValueError("该测试的工作进程已退出")
        if pidfd is not None:
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    finally:
        if pidfd is not None:
            os.close(pidfd)


def recorded_ids(paths):
    ids = set()
    for job in paths:
        for directory in attempt_directories(job).values():
            for name in ("results.json", "progress.json", "resume.json"):
                path = directory / name
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    state = read_json(path)
                    if name == "resume.json":
                        state = state.get("saved") or {}
                    candidate = state.get("run_id", "")
                    if isinstance(candidate, str) and re.fullmatch(r"[0-9a-f]{10}", candidate):
                        ids.add(candidate)
                except (OSError, ValueError, AttributeError):
                    continue
    return ids


def purge_runtime(ids):
    if not ids:
        return
    prefixes = tuple(f"ab-{run_id}-" for run_id in ids)
    try:
        output = subprocess.check_output(
            ["docker", "ps", "-a", "--filter", "name=ab-", "--format", "{{.ID}}\t{{.Names}}"],
            text=True, timeout=10, stderr=subprocess.DEVNULL,
        )
        containers = [cid for line in output.splitlines() for cid, name in [line.split("\t", 1)]
                      if name.startswith(prefixes)]
        temp = Path("/tmp")
        directories = {path for prefix in prefixes for path in temp.glob(prefix + "*")}
        for cid in containers:
            mounts = subprocess.check_output(["docker", "inspect", "--format", "{{json .Mounts}}", cid],
                                             text=True, timeout=10, stderr=subprocess.DEVNULL)
            for mount in json.loads(mounts) or []:
                source = Path(mount.get("Source", ""))
                if (mount.get("Destination") == "/bench-run" and source.name == "io"
                        and source.parent.parent == temp and re.fullmatch(r"ab-[a-zA-Z0-9_-]+", source.parent.name)):
                    directories.add(source.parent)
        if containers:
            subprocess.run(["docker", "rm", "-f", "-v", *containers], check=True, timeout=20,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for path in directories:
            if not path.is_symlink() and path.is_dir() and path.stat().st_uid == os.getuid():
                shutil.rmtree(path)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("清理测试容器或临时目录失败，运行记录已保留。") from error


class DashboardControl:
    def __init__(self, runs, token, api_key, dashscope_api_key="", nowcoding_keys=None):
        self.runs = runs
        self.cleared = runs.parent / ".cleared-runs"
        self.token = token
        self.api_keys = {"GLM_API_KEY": api_key, "DASHSCOPE_API_KEY": dashscope_api_key}
        # Older launchers send the shared GPT key under just the original model ID.
        for model, name in NOWCODING_KEY_NAMES.items():
            self.api_keys[name] = self.api_keys.get(name) or (nowcoding_keys or {}).get(model, "")
        self._legacy_resume_jobs = {}
        dataset = load_dataset()
        self.cases = [{key: c[key] for key in ("id", "title", "category")} for c in dataset["cases"]]
        self.case_ids = {case["id"] for case in self.cases}
        self.categories = dataset["categories"]

    def paths(self):
        return run_directories(self.runs) + run_directories(self.cleared)

    def select(self, run, attempt=None):
        if not isinstance(run, str) or not JOB_NAME.fullmatch(run):
            raise ValueError("运行记录编号无效")
        job = next((path for path in self.paths() if path.name == run), None)
        if job is None:
            raise FileNotFoundError("找不到这轮运行记录")
        if attempt is None:
            number, directory = current_attempt(job)
        else:
            if not isinstance(attempt, str) or not re.fullmatch(r"[1-9][0-9]{0,7}", attempt):
                raise ValueError("批次编号无效")
            number = int(attempt)
            directory = attempt_directories(job).get(number)
            if directory is None:
                raise FileNotFoundError("找不到该批次")
        return job, number, directory

    def history(self):
        rows = {}
        known_resume_jobs = self._legacy_resume_jobs
        resume_jobs = {}
        for job in self.paths():
            if job.name in rows:
                continue
            try:
                settings = read_json(job / "job.json")
            except (OSError, ValueError):
                settings = {}
            if not isinstance(settings, dict):
                settings = {}
            if settings.get("dataset", "rudderbench") != "rudderbench":
                continue
            attempts = attempt_directories(job)
            try:
                current, directory, resumed = current_attempt_details(job)
            except (OSError, ValueError, KeyError, TypeError):
                current = max(attempts)
                directory = attempts[current]
                resumed = None
            active = job_alive(job)
            status = attempt_status(directory, active)
            if current > 1 and resumed is None:
                # Older pointers require one read of the checkpoint payload to recover the job count.
                resume = directory / "resume.json"
                try:
                    stat = resume.stat()
                    signature = (resume, stat.st_ino, stat.st_mtime_ns, stat.st_size)
                    if signature in known_resume_jobs:
                        resumed = known_resume_jobs[signature]
                    else:
                        resumed = read_json(resume).get("jobs")
                    resume_jobs[signature] = resumed
                except (OSError, ValueError, AttributeError):
                    resumed = None
            rows[job.name] = {
                "id": job.name, "status": status, "active": active, "archived": job.parent == self.cleared,
                "attempt": current, "attempts": sorted(attempts, reverse=True),
                "parameters": {
                    "mode": "offline" if settings.get("offline") else "live",
                    "model": settings.get("model", MODEL),
                    "effort": settings.get("reasoning_effort", LEGACY_EFFORT),
                    "permission_mode": settings.get("permission_mode", DEFAULT_PERMISSION_MODE),
                    "jobs": resumed or settings.get("jobs", 2), "cases": settings.get("case"), "agents": settings.get("agent"),
                },
            }
            if "max_samples" in settings:
                rows[job.name]["parameters"]["max_samples"] = settings["max_samples"]
            add_result_display_metadata(rows[job.name], job)
            if settings.get("sampling_change"):
                change = settings["sampling_change"]
                original = (change.get("previous_changes") or [change])[0]
                rows[job.name]["parameters"]["original_max_samples"] = original["from_max_samples"]
            try:
                rows[job.name]["retry_revision"] = str((job / RETRY_FILE).stat().st_mtime_ns)
            except FileNotFoundError:
                pass
        self._legacy_resume_jobs = resume_jobs
        return sorted(rows.values(), key=lambda row: row["id"], reverse=True)

    def api_key_for(self, model, provider=None):
        return self.api_keys[model_key_name(model, provider)]

    def require_api_key(self, model, provider=None):
        if not self.api_key_for(model, provider):
            raise ValueError(f"项目缺少 {model_key_name(model, provider)}，当前可运行离线测试")

    def catalog(self):
        history = self.history()
        defaults = next((row["parameters"] for row in history if row["parameters"].get("model") in MODELS), {
            "model": MODEL, "mode": "live", "effort": DEFAULT_EFFORT, "permission_mode": DEFAULT_PERMISSION_MODE,
            "jobs": 2, "cases": None, "agents": None, "max_samples": DEFAULT_MAX_SAMPLES,
        })
        models = [{"id": model, "efforts": model_efforts(model), "effort_mapping": DASHSCOPE_EFFORTS.get(model),
                   "preferred_effort": model_default_effort(model, "rudderbench") if model in NOWCODING_MODEL_IDS_BY_EFFORT else None,
                   "requires_standard_quota": model in FLASHX_MODELS,
                   "can_run_live": bool(self.api_key_for(model)), "api_key_name": model_key_name(model)}
                  for model in MODELS]
        return {"model": MODEL, "dataset": "rudderbench", "defaults": defaults, "can_run_live": any(self.api_keys.values()),
                "max_live_jobs": MAX_LIVE_JOBS, "run_controls": True, "retry_undetermined": True, "parallel_runs": True,
                "max_samples_limit": MAX_SAMPLES,
                "models": models, "efforts": REASONING_EFFORTS, "permission_modes": PERMISSION_MODES,
                "cases": self.cases, "categories": self.categories,
                "agents": [{"id": key, "name": name} for key, name in AGENTS.items()], "runs": history}

    def launch_options(self, request):
        model = request.get("model")
        if model not in MODELS:
            raise ValueError("请选择列表中的模型")
        mode = request.get("mode")
        effort = request.get("effort")
        if model in NOWCODING_MODEL_IDS_BY_EFFORT and effort in (None, PROVIDER_DEFAULT_EFFORT):
            effort = model_default_effort(model, "rudderbench")
        permission_mode = request.get("permission_mode")
        jobs = request.get("jobs")
        max_samples = validate_max_samples(request.get("max_samples", DEFAULT_MAX_SAMPLES))
        if effort not in model_efforts(model):
            raise ValueError("推理强度与所选模型不匹配")
        if mode not in ("live", "offline") or permission_mode not in PERMISSION_MODES:
            raise ValueError("运行模式或模拟权限模式无效")
        offline = mode == "offline"
        if type(jobs) is not int or not 1 <= jobs <= (48 if offline else MAX_LIVE_JOBS):
            raise ValueError("并发数超出当前模式的范围")

        filters = {}
        for field, allowed in (("cases", self.case_ids), ("agents", AGENTS)):
            values = request.get(field)
            if values is not None and (not isinstance(values, list) or not values or len(values) > len(allowed)
                                       or not all(isinstance(x, str) and x in allowed for x in values)
                                       or len(set(values)) != len(values)):
                raise ValueError("用例或智能体选择无效")
            filters[field] = values
        if not offline:
            self.require_api_key(model)
        return Namespace(dataset="rudderbench", offline=offline, model=model, effort=effort, permission_mode=permission_mode, jobs=jobs,
                         max_samples=max_samples, case=filters["cases"], agent=filters["agents"],
                         attach=False, resume=False, run=None)

    def control_target(self, request):
        job, number, directory = self.select(request.get("run"))
        if job.parent != self.runs:
            raise ValueError("归档的运行只可查看或清理")
        if type(request.get("attempt")) is not int or request["attempt"] != number:
            raise ValueError("运行批次已切换，请刷新后重试")
        return job, number, directory

    def resume_options(self, request):
        job, number, _ = self.control_target(request)
        settings = read_json(job / "job.json")
        offline = settings["offline"]
        model = settings.get("model", MODEL)
        provider = settings.get("provider")
        if not offline:
            self.require_api_key(model, provider)
        return (Namespace(dataset="rudderbench", offline=offline, model=model, provider=provider, effort=None, permission_mode=None, jobs=None,
                          attach=False, resume=True, run=job.name), number)

    def queue_retries(self, request):
        with job_lock(self.runs):
            job, _, directory = self.control_target(request)
            active = job_alive(job)
            status = attempt_status(directory, active)
            if status in {"pausing", "stopping", "stopped"}:
                raise ValueError("该轮次当前无法重试")
            settings = read_json(job / "job.json")
            if not settings["offline"]:
                self.require_api_key(settings.get("model", MODEL), settings.get("provider"))
            state = recovery_snapshot(directory, active=active)
            if state is None or state.get("dataset") != "rudderbench":
                raise ValueError("尚无可重试的 RudderBench 测试结果")
            requests = read_retry_requests(job)
            added = 0
            added_samples = 0
            first_only = (state.get("sampling_change") or {}).get("policy") == "first_sample_only"
            for cell in label_benchmark_results(state)["cells"]:
                if not cell.get("sample_results") or not retryable_cell(cell) or retry_requested(cell, requests):
                    continue
                limit = cell.get("sample_limit", state.get("max_samples", 1))
                has_profile = any(s.get("retry_profile") in PROFILES and failed_sample(s)
                                  and s.get("finished_at") and not s.get("retry_exhausted")
                                  for s in cell["sample_results"])
                if (first_only and limit > 1) or has_profile:
                    ticket = manual_slot_ticket(cell)
                    if ticket:
                        key = cell_key(cell)
                        requests.setdefault(SLOT_TICKETS, {})[key] = ticket
                        # Workers predating per-slot tickets understand a profiled first-slot request.
                        first_profile = ticket["slots"].get("1", {}).get("profile")
                        if limit == 1 and len(cell["sample_results"]) == 1 and first_profile:
                            requests.setdefault(TICKETS, {})[key] = {
                                "generation": ticket["generation"], "profile": first_profile,
                            }
                        added += 1
                        added_samples += len(ticket["slots"])
                    continue
                failed = failed_sample_count(cell, first_only=first_only)
                # Older workers can still consume whole-group requests consisting entirely of failed samples.
                pending = requests if failed == len(cell["sample_results"]) else requests.setdefault(PARTIAL_RETRY_REQUESTS, {})
                pending[cell_key(cell)] = cell.get("retry_count", 0) + 1
                added += 1
                added_samples += failed
            if added:
                save_json(job / RETRY_FILE, requests, durable=True)
            start = bool(added and status == "done" and not state.get("pause_reason"))
            return {"run": job.name, "queued": added, "queued_samples": added_samples}, start

    def interrupt(self, request):
        action = request.get("action")
        if action not in ("pause", "stop"):
            raise ValueError("运行操作无效")
        with job_lock(self.runs):
            job, _, directory = self.control_target(request)
            previous = control_action(directory)
            active = job_alive(job)
            if previous != action:
                can_pause = active and previous is None
                if not (can_pause or action == "stop" and previous == "pause"):
                    raise ValueError("该测试当前无法暂停或停止")
                marker = directory / CONTROL_FILE
                save_json(marker, {"action": action}, durable=True)
                if can_pause:
                    try:
                        terminate_worker(job, directory)
                    except (OSError, ValueError):
                        marker.unlink()
                        sync_directory(directory)
                        raise
            return {"run": job.name, "status": attempt_status(directory, job_alive(job))}

    @staticmethod
    def worker_log(directory):
        file = directory / "worker.log"
        if not file.is_file():
            return {"text": "", "truncated": False}
        with file.open("rb") as stream:
            offset = max(0, os.fstat(stream.fileno()).st_size - 96 * 1024)
            stream.seek(offset)
            return {"text": stream.read(96 * 1024).decode("utf-8", errors="replace"), "truncated": bool(offset)}

    def cell_log(self, directory, case, agent):
        if case not in self.case_ids or agent not in AGENTS:
            raise ValueError("用例或智能体编号无效")
        checkpoint = directory / "checkpoints" / f"{case}__{agent}.json"
        if checkpoint.is_file():
            return read_json(checkpoint)
        for name in ("results.json", "resume.json"):
            file = directory / name
            if file.is_file():
                data = read_json(file)
                if name == "resume.json":
                    data = data.get("saved") or {}
                entry = next((c for c in data.get("cells", ()) if c["case"] == case and c["agent"] == agent), None)
                if entry is not None:
                    return entry
        raise FileNotFoundError("该组合暂时没有运行日志")

    def delete(self, request):
        selected = request.get("runs")
        if (set(request) != {"runs"} or not isinstance(selected, list) or not selected
                or not all(isinstance(run, str) and JOB_NAME.fullmatch(run) for run in selected)):
            raise ValueError("删除范围无效")
        with job_lock(self.runs):
            ids = {row["id"] for row in self.history()}.intersection(selected)
            paths = [path for path in self.paths() if path.name in ids]
            if any(job_alive(path) for path in paths):
                raise ValueError("有测试正在运行，请等它结束后再删除")
            purge_runtime(recorded_ids(paths))
            for path in paths:
                shutil.rmtree(path)
                sync_directory(path.parent)
            for name in (".latest.json.pending", "latest.json"):
                pointer = self.runs / name
                if pointer.is_file():
                    try:
                        pointed = read_json(pointer).get("job")
                    except (ValueError, AttributeError, FileNotFoundError):
                        continue
                    if pointed in ids:
                        if name == "latest.json":
                            remaining = [row["id"] for row in self.history() if not row["archived"]]
                            if remaining:
                                save_json(pointer, {"job": remaining[0]}, durable=True)
                                continue
                        pointer.unlink()
                        sync_directory(self.runs)
        return {"deleted": sorted(ids)}
