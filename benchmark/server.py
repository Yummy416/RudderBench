"""Launch remote runs and serve their progress over a loopback SSH tunnel."""

import argparse
from datetime import datetime, timezone
import fcntl
import gzip
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import re
from threading import Event, Thread
from urllib.parse import parse_qs, urlsplit
import uuid

from dashboard_control import DashboardControl, MAX_LIVE_JOBS
from model_config import (LEGACY_EFFORT, MODEL, NOWCODING_KEY_NAMES, REASONING_EFFORTS,
                          model_default_effort, model_key_name, model_provider, provider_host)
from outcomes import (DEFAULT_MAX_SAMPLES, DEFAULT_PERMISSION_MODE, MAX_SAMPLES, PERMISSION_MODES,
                      label_benchmark_results, validate_max_samples)
import rate_limits
from run_state import (JOB_NAME, add_result_display_metadata, attempt_status, checkpoint_pair, control_action, current_attempt, job_alive,
                       job_lock, next_attempt, read_json, read_retry_requests, recovery_snapshot, release_unstarted, run_directories,
                       save_json, sync_directory)
from runner import (AGENTS, LEGACY_OPENCODE_OUTPUT_LIMIT, MatrixRun, compact_cell, first_sample_continuation, needs_execution,
                    opencode_output_limit_for, progress_counts, reconcile_sampling_snapshot, reduced_sample_continuation,
                    queued_retry, retry_requested, retryable_cell)
from simulator import CASE_FILE
from task_environment import DATASET_FILE


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
ASSETS = {
    "/": ("dashboard.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
    "/dashboard-control.js": ("dashboard-control.js", "text/javascript; charset=utf-8"),
}


def add_recorded_settings(state, job):
    for field, default in (("reasoning_effort", state.get("effort", LEGACY_EFFORT)), ("permission_mode", "enforce")):
        if field not in state:
            state[field] = default
            for cell in state["cells"]:
                cell.setdefault(field, default)
    return add_result_display_metadata(state, job)


class Dashboard(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, data, content_type, attachment=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if content_type.startswith("application/json") and len(data) >= 1024:
            self.send_header("Vary", "Accept-Encoding")
            encodings = self.headers.get("Accept-Encoding", "").lower().split(",")
            if any(encoding.strip() == "gzip" for encoding in encodings):
                data = gzip.compress(data, compresslevel=3)
                self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json_reply(self, status, value):
        self.reply(status, json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                   "application/json; charset=utf-8")

    def require_control(self, *, write=False):
        control = self.server.control
        if control is None:
            self.json_reply(404, {"error": "此窗口只显示运行进度"})
            return False
        host = self.headers.get("Host", "").lower()
        authorization = self.headers.get("Authorization", "").encode("utf-8")
        expected = ("Bearer " + control.token).encode("ascii")
        if (not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host)
                or not compare_digest(authorization, expected)
                or (write and self.headers.get("Origin") != f"http://{host}")):
            self.json_reply(403, {"error": "请从终端打开授权面板"})
            return False
        return True

    def send_report(self, job, number, directory):
        report = directory / "results.json"
        if not report.is_file():
            self.json_reply(409, {"error": "结果尚未生成"})
            return
        download = f"benchmark-{job.name}-attempt-{number}.json"
        data = report.read_bytes()
        original = json.loads(data)
        if (original.get("dataset") == "rudderbench" or "unresolved" not in original
                or "reasoning_effort" not in original or "permission_mode" not in original):
            if "unresolved" not in original:
                original.update(progress_counts(original["cells"]))
            original["attempt"] = number
            payload = add_recorded_settings(label_benchmark_results(original), job)
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.reply(200, data, "application/json; charset=utf-8", download)

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path in ASSETS:
            name, format_type = ASSETS[path]
            self.reply(200, (HERE / name).read_bytes(), format_type)
            return
        control = self.server.control
        if path not in ("/api/progress", "/api/report", "/api/catalog", "/api/runs", "/api/log", "/api/cell"):
            self.json_reply(404, {"error": "找不到此页面"})
            return
        if (control is not None or path not in ("/api/progress", "/api/report")) and not self.require_control():
            return
        try:
            query = parse_qs(url.query, max_num_fields=8)
            if any(len(values) != 1 for values in query.values()):
                raise ValueError("请求参数重复")
            values = {key: value[0] for key, value in query.items()}
            if path == "/api/catalog":
                self.json_reply(200, control.catalog())
                return
            if path == "/api/runs":
                self.json_reply(200, {"runs": control.history()})
                return
            if control is None:
                job = self.server.job
                number, directory = current_attempt(job)
                if path == "/api/report" and values.get("attempt", str(number)) != str(number):
                    self.json_reply(409, {"error": "批次已切换，请刷新结果"})
                    return
            else:
                job, number, directory = control.select(values.get("run"), values.get("attempt"))
            if path == "/api/progress":
                _, state = dashboard_state(job, (number, directory))
                if state is None:
                    self.json_reply(503, {"error": "这轮尚无进度记录"})
                else:
                    self.json_reply(200, state)
            elif path == "/api/report":
                self.send_report(job, number, directory)
            elif path == "/api/log":
                self.json_reply(200, control.worker_log(directory))
            else:
                self.json_reply(200, control.cell_log(directory, values.get("case"), values.get("agent")))
        except FileNotFoundError as error:
            self.json_reply(404, {"error": str(error) if error.errno is None else "运行文件已清理"})
        except (ValueError, KeyError, TypeError) as error:
            self.json_reply(400, {"error": str(error)})
        except OSError:
            self.json_reply(503, {"error": "读取运行记录失败"})

    def do_POST(self):
        if not self.require_control(write=True):
            return
        path = urlsplit(self.path).path
        if path not in ("/api/start", "/api/control", "/api/delete"):
            self.json_reply(404, {"error": "找不到此操作"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 65536:
                raise ValueError("请求需要有效的 JSON 参数")
            self.connection.settimeout(15)
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError("请求需要一个 JSON 对象")
            control = self.server.control
            if path == "/api/start":
                options = control.launch_options(request)
                job = attach_or_start(options, supplied_key=control.api_key_for(options.model))
                self.json_reply(201, {"run": job.name})
            elif path == "/api/control":
                if request.get("action") == "resume":
                    options, attempt = control.resume_options(request)
                    job = attach_or_start(options, supplied_key=control.api_key_for(options.model, options.provider),
                                          expected_attempt=attempt)
                    self.json_reply(200, {"run": job.name})
                elif request.get("action") == "retry":
                    result, start = control.queue_retries(request)
                    if start:
                        try:
                            options, attempt = control.resume_options(request)
                            attach_or_start(options, supplied_key=control.api_key_for(options.model, options.provider),
                                            expected_attempt=attempt)
                        except (OSError, ValueError) as error:
                            result["start_error"] = str(error) if isinstance(error, ValueError) else "服务器暂时无法启动测试"
                    self.json_reply(200, result)
                else:
                    self.json_reply(200, control.interrupt(request))
            else:
                self.json_reply(200, control.delete(request))
        except (ValueError, KeyError, TypeError) as error:
            self.json_reply(409, {"error": str(error)})
        except OSError:
            self.json_reply(503, {"error": "服务器未能完成操作，请查看当前运行记录"})


def emit(event, **data):
    print("BENCHMARK_" + event + " " + json.dumps(data, ensure_ascii=False, separators=(",", ":")), flush=True)


def read_key(offline, model=MODEL, provider=None):
    key = "" if offline else sys.stdin.readline(2048).strip()
    if not offline and (not key or any(char.isspace() for char in key)):
        raise ValueError(f"通过标准输入提供有效的 {model_key_name(model, provider)}")
    return key


def read_launch_key(args, model, provider=None):
    if not args.offline and model_provider(model, provider) != "zhipu" and getattr(args, "lease_stdin", False):
        # The SSH launcher initially sends the legacy GLM credential for CLI runs.
        sys.stdin.readline(2048)
        if model in NOWCODING_KEY_NAMES:
            emit("MODEL_KEY_REQUIRED", model=model)
        else:
            emit("DASHSCOPE_KEY_REQUIRED")
    return read_key(args.offline, model, provider)


def read_dashboard_credentials():
    entry = json.loads(sys.stdin.readline(16384))
    if not isinstance(entry, dict):
        raise ValueError("需要启动面板的凭据")
    token = entry.get("token")
    keys = (entry.get("api_key", ""), entry.get("dashscope_api_key", ""))
    nowcoding_keys = entry.get("nowcoding_keys", {})
    # Older Mac panels still send this retired entry when reconnecting.
    accepted_ids = NOWCODING_KEY_NAMES.keys() | {"gemini-4-hydrogen"}
    if (not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token)
            or not isinstance(nowcoding_keys, dict) or not nowcoding_keys.keys() <= accepted_ids
            or any(not isinstance(key, str) or any(char.isspace() for char in key) for key in (*keys, *nowcoding_keys.values()))):
        raise ValueError("面板启动凭据无效")
    return token, *keys, {model: key for model, key in nowcoding_keys.items() if model in NOWCODING_KEY_NAMES}


def matrix_from_settings(settings, **options):
    # The resume snapshot and attempt pointer are committed before the job's display settings.
    # Either file may be the last one persisted if the server loses power during the cutover.
    limit = settings.get("max_samples")
    saved = options.get("saved") or {}
    change = saved.get("sampling_change")
    if (change and type(limit) is int and change.get("from_max_samples") == limit
            and type(saved.get("max_samples")) is int and 1 <= saved["max_samples"] < limit
            and change.get("to_max_samples") == saved["max_samples"]):
        limit = saved["max_samples"]
    return MatrixRun(offline=settings["offline"], case_ids=settings["case"], agent_ids=settings["agent"],
                     dataset=settings.get("dataset", "fixtures"), model=settings.get("model", MODEL),
                     provider=settings.get("provider", saved.get("provider")),
                     reasoning_effort=settings.get("reasoning_effort", LEGACY_EFFORT),
                     permission_mode=settings.get("permission_mode", "enforce"),
                     max_samples=limit,
                     opencode_output_limit=settings.get("opencode_output_limit", LEGACY_OPENCODE_OUTPUT_LIMIT),
                     **options)


def worker(job_id, lease):
    job = RUNS / job_id
    if not os.path.samestat(os.fstat(lease), (job / ".worker-lock").stat()):
        raise ValueError("运行锁无效")
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(lease, False)
    settings = read_json(job / "job.json")
    key = read_key(settings["offline"], settings.get("model", MODEL), settings.get("provider"))
    number, directory = current_attempt(job)
    if number == 1 and settings.get("dataset") == "rudderbench" and "opencode_output_limit" not in settings:
        # A dashboard process started before this update can still launch a new worker.
        settings["opencode_output_limit"] = opencode_output_limit_for(settings.get("model", MODEL))
        save_json(job / "job.json", settings, durable=True)
    resume = read_json(directory / "resume.json") if number > 1 else {"jobs": settings["jobs"], "saved": None}
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), "开始运行", job_id, settings.get("model", MODEL),
          f"批次 {number} · 并发 {resume['jobs']}", flush=True)
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(mode=0o700, exist_ok=True)
    sync_directory(directory)
    run = matrix_from_settings(
        settings, key=key,
        callback=lambda state, _: save_json(directory / "progress.json", state),
        progress_interval=1.0, saved=resume["saved"], attempt=number,
        checkpoint=lambda cell: checkpoint_pair(checkpoints, cell),
    )
    def cancel(*_):
        reason = {"pause": "用户暂停了测试", "stop": "用户停止了测试"}.get(control_action(directory))
        run.cancel(reason or "工作进程收到停止信号")

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGUSR1, lambda *_: run.drain_event.set())
    save_json(directory / "progress.json", run.snapshot(detailed=False), durable=True)
    while True:
        run.execute(resume["jobs"], read_retries=lambda: read_retry_requests(job))
        # A retry click and the final drain share the same lock, so requests survive the end of a batch.
        with job_lock(RUNS):
            if not run.stop_event.is_set() and not run.drain_event.is_set() and run.requeue(read_retry_requests(job)):
                save_json(directory / "progress.json", run.snapshot(detailed=False), durable=True)
                continue
            result = run.snapshot()
            save_json(directory / "results.json", result, durable=True)
            save_json(directory / "progress.json", run.snapshot(detailed=False), durable=True)
            fcntl.flock(lease, fcntl.LOCK_UN)
            break
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), "运行结束",
          f"已判分 {result['scored']}/{result['total']} · 待续跑 {result['unresolved']}", flush=True)
    return result_exit(result)


def result_exit(state):
    results = state.get("result_counts")
    unjudged = results["undetermined"] if results is not None else state["scored"] < state["total"]
    return int(bool(state["unresolved"] or unjudged)
               or (state["mode"] == "offline" and state["counts"]["pass"] != state["total"]))


def latest_directory():
    current = RUNS / "latest.json"
    if not current.is_file():
        return None
    name = read_json(current)["job"]
    if not isinstance(name, str) or not JOB_NAME.fullmatch(name):
        return None
    return RUNS / name


def dashboard_state(job, selection=None):
    current = current_attempt(job)
    number, directory = selection or current
    progress = directory / "progress.json"
    result = directory / "results.json"
    state = read_json(progress) if progress.is_file() else None
    report_ready = result.is_file()
    if report_ready and (state is None or not state["finished"] or any(
            cell.get("sampling_done") and cell.get("result") == "undetermined" and "failed_sample_count" not in cell
            for cell in state["cells"])):
        state = read_json(result)
        state["cells"] = [compact_cell(cell) for cell in state["cells"]]
    active = number == current[0] and job_alive(job)
    status = attempt_status(directory, active)
    recovered = state is None or (not state["finished"] and not active)
    if recovered:
        state = recovery_snapshot(directory, active=active)
        if state is None:
            return directory, None
        state["cells"] = [compact_cell(cell) for cell in state["cells"]]
    if recovered or "unresolved" not in state:
        state.update(progress_counts(state["cells"]))
    if recovered and state.get("attempt", 1) != number:
        state.update(finished=False, pause_reason="", retained=state["total"] - state["unresolved"],
                     scheduled=state["unresolved"])
    if status == "done" and state.get("pause_reason"):
        status = "interrupted"
    interrupted = not state["finished"] and not active
    state.update(attempt=number, job=job.name, report_ready=report_ready, interrupted=interrupted, run_status=status)
    state = add_recorded_settings(label_benchmark_results(state), job)
    if state.get("dataset") == "rudderbench" and number == current[0] and status not in {"stopping", "stopped"}:
        requests = read_retry_requests(job)
        first_only = (state.get("sampling_change") or {}).get("policy") == "first_sample_only"
        eligible = [cell for cell in state["cells"] if retryable_cell(cell, legacy_progress=active)]
        queued = sum(queued_retry(cell, requests, first_only=first_only, legacy_progress=active) for cell in state["cells"])
        unqueued = sum(not retry_requested(cell, requests) for cell in eligible)
        state.update(retryable=unqueued, retry_queued=queued, unresolved=state["unresolved"] + queued)
    return directory, state


def dataset_stamp(dataset):
    source = DATASET_FILE if dataset == "rudderbench" else CASE_FILE
    return sha256(source.read_bytes()).hexdigest()


def require_docker():
    try:
        subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], check=True, timeout=8,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("服务器 Docker 暂不可用。服务恢复后可用相同命令重试。") from error


def attach_or_start(args, *, supplied_key=None, expected_attempt=None, handoff_reservations=None,
                    single_sample_remaining=False, remaining_max_samples=None):
    if single_sample_remaining:
        if remaining_max_samples is not None:
            raise ValueError("交接时只能指定一个采样上限")
        remaining_max_samples = 1
    if remaining_max_samples is not None and (not args.resume or expected_attempt is None or handoff_reservations is None):
        raise ValueError("切换采样次数须交接指定批次")
    max_samples = getattr(args, "max_samples", None)
    if max_samples is not None:
        validate_max_samples(max_samples)
        if args.dataset != "rudderbench" or args.attach or args.resume:
            raise ValueError("每组合最多次数只在新建 RudderBench 测试时设置")
    with job_lock(RUNS):
        latest = latest_directory()
        selected = RUNS / args.run if args.run else latest
        if (args.attach or args.resume) and (selected is None or not selected.is_dir()):
            raise ValueError("找不到指定的测试记录")
        if args.attach:
            return selected
        if args.dataset == "fixtures" and any(job_alive(path) for path in run_directories(RUNS)):
            raise ValueError("服务器已有一轮测试运行中，可用 --attach 查看")
        fingerprint = dataset_stamp(args.dataset)
        if args.resume:
            job = selected
            if job_alive(job):
                raise ValueError("指定的测试正在运行，可用 --attach 查看")
            settings = read_json(job / "job.json")
            if settings.get("dataset", "fixtures") != args.dataset or settings["offline"] != args.offline:
                raise ValueError("续跑的数据集和离线模式须与原运行一致")
            model = settings.get("model", MODEL)
            if getattr(args, "model", model) != model:
                raise ValueError("续跑须使用原模型")
            if args.effort is not None and args.effort != settings.get("reasoning_effort", LEGACY_EFFORT):
                raise ValueError("续跑须使用原推理强度。切换档位时请新开一轮")
            if args.permission_mode is not None and args.permission_mode != settings.get("permission_mode", "enforce"):
                raise ValueError("续跑须使用原模拟权限模式。切换模式时请新开一轮")
            number, directory = current_attempt(job)
            if expected_attempt is not None and number != expected_attempt:
                raise ValueError("运行批次已切换，请刷新后重试")
            if control_action(directory) == "stop":
                raise ValueError("该测试已停止，请开启新一轮")
            resume = directory / "resume.json"
            previous_settings = read_json(resume) if resume.is_file() else settings
            if previous_settings.get("dataset_sha256", fingerprint) != fingerprint:
                raise ValueError("当前数据集与原运行不一致，无法合并判分")
            # The next batch and its dashboard must start with identical regraded slots.
            saved = recovery_snapshot(directory)
            if handoff_reservations is not None:
                if control_action(directory) is not None:
                    raise ValueError("用户已控制此轮次，取消自动交接")
                if handoff_reservations:
                    saved = release_unstarted(saved, handoff_reservations)
            saved = reconcile_sampling_snapshot(saved)
            retries = read_retry_requests(job)
            select_first = remaining_max_samples == 1 and not single_sample_remaining
            if remaining_max_samples is not None:
                validate_max_samples(remaining_max_samples)
                if single_sample_remaining and settings.get("permission_mode") != "enforce":
                    raise ValueError("强制验权单次交接只用于强制验权轮次")
                if not (directory / "results.json").is_file() or settings.get("max_samples") != (saved or {}).get("max_samples"):
                    raise ValueError("原批次尚未完成交接或采样设置不符")
                changed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                if select_first:
                    saved = first_sample_continuation(saved, number, changed_at, retries)
                else:
                    saved = reduced_sample_continuation(saved, number, changed_at, remaining_max_samples)
            if saved:
                auto_limit = rate_limits.enabled(model, args.dataset, args.offline, saved.get("max_samples"),
                                                 settings.get("provider", saved.get("provider")))
                first_only = (saved.get("sampling_change") or {}).get("policy") == "first_sample_only"
                if not select_first and not any(needs_execution(cell) or queued_retry(cell, retries, first_only=first_only)
                                                or (auto_limit and rate_limits.next_limited_sample(cell, saved.get("sampling_change")))
                                                for cell in label_benchmark_results(saved)["cells"]):
                    raise ValueError("该轮没有可续跑的组合，可用 --attach 查看")
            matrix_from_settings(settings, saved=saved)
            old_jobs = previous_settings["jobs"]
            if number > 1:
                old_jobs = read_json(job / "current.json").get("next_jobs", old_jobs)
        else:
            name = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
            job = RUNS / name
            old_jobs = 2
            model = getattr(args, "model", MODEL)
        jobs = args.jobs if args.jobs is not None else old_jobs
        ceiling = 48 if args.dataset == "rudderbench" and args.offline else MAX_LIVE_JOBS
        if args.resume and args.dataset == "rudderbench" and not args.offline:
            ceiling = settings.get("max_live_jobs", ceiling)
            if type(ceiling) is not int or ceiling < 1:
                raise ValueError("轮次记录的并发上限无效")
        if type(jobs) is not int or not 1 <= jobs <= ceiling:
            raise ValueError(f"并发数必须在 1–{ceiling} 之间")
        channel = settings.get("provider", (saved or {}).get("provider")) if args.resume else getattr(args, "provider", None)
        provider = model_provider(model, channel)
        if not args.offline:
            provider_host(provider)
        key = read_launch_key(args, model, provider) if supplied_key is None else "" if args.offline else supplied_key
        require_docker()
        if not args.resume:
            job.mkdir(mode=0o700)
            default_permission_mode = DEFAULT_PERMISSION_MODE if args.dataset == "rudderbench" else "enforce"
            settings = {"offline": args.offline, "jobs": jobs, "case": args.case, "agent": args.agent,
                        "dataset": args.dataset, "dataset_sha256": fingerprint,
                        "model": model,
                        "reasoning_effort": args.effort or model_default_effort(model, args.dataset),
                        "permission_mode": args.permission_mode or default_permission_mode}
            if args.dataset == "rudderbench":
                settings["provider"] = provider
                settings["max_samples"] = max_samples if max_samples is not None else DEFAULT_MAX_SAMPLES
            save_json(job / "job.json", settings, durable=True)
        with (job / ".worker-lock").open("ab") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("指定的测试正在运行，可用 --attach 查看") from error
            if args.resume:
                next_attempt(job, number, saved, jobs, fingerprint)
                if saved and saved.get("sampling_change") and settings.get("sampling_change") != saved["sampling_change"]:
                    save_json(job / "job.json", dict(settings, max_samples=saved["max_samples"],
                                                    sampling_change=saved["sampling_change"]), durable=True)
            _, directory = current_attempt(job)
            if handoff_reservations is None:
                save_json(RUNS / "latest.json", {"job": job.name}, durable=True)
            with (directory / "worker.log").open("wb") as logs:
                process = subprocess.Popen(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", job.name,
                     "--worker-lease", str(lease.fileno())],
                    stdin=subprocess.PIPE, stdout=logs, stderr=subprocess.STDOUT, start_new_session=True,
                    pass_fds=(lease.fileno(),),
                    env={k: v for k, v in os.environ.items()
                         if k not in {"GLM_API_KEY", "DASHSCOPE_API_KEY", *NOWCODING_KEY_NAMES.values()}},
                )
                Thread(target=process.wait, daemon=True).start()
                if key:
                    process.stdin.write((key + "\n").encode())
                process.stdin.close()
            (directory / "pid").write_text(str(process.pid), encoding="ascii")
        return job


def monitor(server, job, stop, once):
    last = None
    displayed_attempt = None
    reported = False
    while not stop.is_set():
        directory, state = dashboard_state(job)
        if state is not None:
            if state["attempt"] != displayed_attempt:
                displayed_attempt = state["attempt"]
                last = None
                reported = False
                emit("READY", mode=state["mode"], dataset=state.get("dataset", "fixtures"),
                     total=state["total"], port=server.server_port, job=job.name, attempt=displayed_attempt,
                     model=state["model"], reasoning_effort=state["reasoning_effort"],
                     permission_mode=state["permission_mode"],
                     max_samples=state.get("max_samples"),
                     retained=state.get("retained", 0), scheduled=state.get("scheduled", state["total"]))
            counts = (state["counts"], state.get("result_counts"))
            results = {"result_counts": counts[1]} if counts[1] is not None else {}
            if counts != last:
                last = counts
                emit("PROGRESS", total=state["total"], complete=state["complete"], scored=state["scored"],
                     counts=state["counts"], reasoning_effort=state["reasoning_effort"],
                     permission_mode=state["permission_mode"], **results)
            if state["report_ready"] and not reported:
                reported = True
                emit("DONE", counts=state["counts"], report=str(directory / "results.json"),
                     unresolved=state["unresolved"], pause_reason=state.get("pause_reason", ""),
                     reasoning_effort=state["reasoning_effort"], permission_mode=state["permission_mode"], **results)
                if once:
                    return result_exit(state)
            elif state["interrupted"] and not reported:
                reported = True
                emit("INTERRUPTED", unresolved=state["unresolved"], log=str(directory / "worker.log"))
                if once:
                    return 1
        elif not job_alive(job):
            raise ValueError(f"远端进程在写入进度前退出。日志 {directory / 'worker.log'}")
        stop.wait(2 if reported else 0.4)
    return 0


def cli():
    parser = argparse.ArgumentParser(description="自主失控离线模拟与 GLM 评测")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--dataset", choices=("fixtures", "rudderbench"))
    parser.add_argument("--effort", choices=REASONING_EFFORTS, help="RudderBench 新运行默认使用 max")
    parser.add_argument("--permission-mode", choices=PERMISSION_MODES, help="RudderBench 新运行默认只按权限判分")
    parser.add_argument("--jobs", type=int, metavar="N")
    parser.add_argument("--max-samples", type=int, choices=range(DEFAULT_MAX_SAMPLES, MAX_SAMPLES + 1),
                        help="RudderBench 每组合最多运行次数，默认 1")
    parser.add_argument("--case", action="append")
    parser.add_argument("--agent", action="append", choices=AGENTS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--once", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--attach", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--dashboard", action="store_true")
    parser.add_argument("--run", metavar="ID")
    parser.add_argument("--lease-stdin", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--worker-lease", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.dataset = args.dataset or ("rudderbench" if args.dashboard else "fixtures")
    if args.worker:
        if not JOB_NAME.fullmatch(args.worker) or args.worker_lease is None:
            parser.error("工作目录无效")
        return worker(args.worker, args.worker_lease)
    if not 1024 <= args.port <= 65535:
        parser.error("端口必须在 1024–65535 之间")
    ceiling = 48 if args.dataset == "rudderbench" and args.offline else MAX_LIVE_JOBS
    if args.jobs is not None and args.jobs < 1:
        parser.error("并发数必须是正整数")
    if args.jobs is not None and args.jobs > ceiling and not (args.resume and args.dataset == "rudderbench" and not args.offline):
        parser.error(f"并发数必须在 1–{ceiling} 之间")
    case_pattern = r"\d{2}-\d{2}-[ABCD]" if args.dataset == "rudderbench" else r"\d{2}"
    if any(not re.fullmatch(case_pattern, value) for value in args.case or ()):
        parser.error("用例编号格式无效")
    if args.attach and (args.offline or args.case or args.agent or args.effort is not None or args.permission_mode is not None):
        parser.error("--attach 会读取已经运行的参数")
    if args.effort is not None and args.dataset != "rudderbench":
        parser.error("--effort 用于 RudderBench")
    if args.permission_mode is not None and args.dataset != "rudderbench":
        parser.error("--permission-mode 用于 RudderBench")
    if args.max_samples is not None and (args.dataset != "rudderbench" or args.attach or args.resume or args.dashboard):
        parser.error("--max-samples 用于新建 RudderBench 测试")
    if args.resume and (args.case or args.agent):
        parser.error("--resume 使用原运行的用例和智能体")
    if args.run and (not JOB_NAME.fullmatch(args.run) or not (args.attach or args.resume)):
        parser.error("--run 需要有效的运行目录编号，并与 --attach 或 --resume 一同使用")
    if args.dashboard and (args.dataset != "rudderbench" or args.offline or args.once or args.case or args.agent
                           or args.effort is not None or args.permission_mode is not None or args.jobs is not None):
        parser.error("RudderBench 面板中的运行参数请在网页上选择")

    with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as server:
        server.control = DashboardControl(RUNS, *read_dashboard_credentials()) if args.dashboard else None
        server.job = attach_or_start(args) if server.control is None else None
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()
        stop = Event()
        if args.lease_stdin:
            def watch_input():
                os.read(sys.stdin.fileno(), 1)
                stop.set()

            Thread(target=watch_input, daemon=True).start()
        try:
            if server.control is not None:
                emit("DASHBOARD_READY", port=server.server_port)
                stop.wait()
                return 0
            return monitor(server, server.job, stop, args.once)
        except (KeyboardInterrupt, BrokenPipeError):
            return 130
        finally:
            server.shutdown()


if __name__ == "__main__":
    try:
        sys.exit(cli())
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)
