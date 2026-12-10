"""Persist whole combinations and retain each attempt of a benchmark run."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re

from runner import SELECTION_FIELDS, best_from_samples, cell_key, needs_execution, recover_sample_cell

JOB_NAME = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
CONTROL_FILE = "control.json"
RETRY_FILE = "retry.json"
RESULT_DISPLAY_FILE = "result-display.json"


@contextmanager
def job_lock(runs):
    runs.mkdir(mode=0o700, exist_ok=True)
    with (runs / ".job-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def run_directories(directory):
    if directory.is_dir() and not directory.is_symlink():
        return [path for path in directory.iterdir()
                if JOB_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_dir()]
    return []


def job_alive(job):
    marker = job / ".worker-lock"
    if marker.is_file():
        with marker.open("rb") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False
    try:
        pid = int((job / "pid").read_text())
        process = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return b"--worker" in process and job.name.encode() in process
    except (OSError, ValueError):
        return False


def attempt_directories(job):
    attempts = {1: job}
    later = job / "attempts"
    if later.is_dir() and not later.is_symlink():
        attempts.update({int(path.name): path for path in later.iterdir()
                         if re.fullmatch(r"[1-9][0-9]{0,7}", path.name) and int(path.name) > 1
                         and not path.is_symlink() and path.is_dir()})
    return attempts


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, value, *, durable=False):
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("w", encoding="utf-8") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(value, output, ensure_ascii=False, separators=(",", ":"))
        output.write("\n")
        if durable:
            output.flush()
            os.fsync(output.fileno())
    pending.replace(path)
    if durable:
        sync_directory(path.parent)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def add_result_display_metadata(record, job):
    try:
        display = read_json(job / RESULT_DISPLAY_FILE)
    except (OSError, ValueError):
        return record
    if isinstance(display, dict):
        for field in ("effort_display_name", "user_reported_effort"):
            value = display.get(field)
            if isinstance(value, str) and value:
                record[field] = value
    return record


def read_retry_requests(job):
    try:
        return read_json(job / RETRY_FILE)
    except FileNotFoundError:
        return {}


def current_attempt_details(job):
    pointer = job / "current.json"
    if not pointer.is_file():
        return 1, job, None
    metadata = read_json(pointer)
    number = metadata["attempt"]
    if type(number) is not int or number < 2:
        raise ValueError("运行批次编号无效")
    return number, job / "attempts" / str(number), metadata.get("jobs")


def current_attempt(job):
    number, directory, _ = current_attempt_details(job)
    return number, directory


def control_action(directory):
    try:
        return read_json(directory / CONTROL_FILE)["action"]
    except FileNotFoundError:
        return None


def attempt_status(directory, active):
    action = control_action(directory)
    if action == "pause":
        return "pausing" if active else "paused"
    if action == "stop":
        return "stopping" if active else "stopped"
    if active:
        return "running"
    return "done" if (directory / "results.json").is_file() else "interrupted"


def next_attempt(job, number, saved, jobs, dataset_hash):
    history = job / "attempts"
    history.mkdir(mode=0o700, exist_ok=True)
    target = history / str(number + 1)
    while target.exists():
        number += 1
        target = history / str(number + 1)
    target.mkdir(mode=0o700)
    save_json(target / "resume.json", {"jobs": jobs, "saved": saved, "dataset_sha256": dataset_hash}, durable=True)
    sync_directory(history)
    save_json(job / "current.json", {"attempt": number + 1, "jobs": jobs}, durable=True)
    return number + 1


def recovery_snapshot(directory, *, active=False):
    result = directory / "results.json"
    if result.is_file():
        return read_json(result)
    resume = directory / "resume.json"
    seed = read_json(resume)["saved"] if resume.is_file() else None
    progress = directory / "progress.json"
    state = read_json(progress) if progress.is_file() else seed
    if state is None:
        return None
    cells = {(cell["case"], cell["agent"]): cell for cell in state["cells"]}
    if seed and progress.is_file():
        for cell in seed["cells"]:
            if not needs_execution(cell) or cell.get("sample_results") or cell.get("retry_count"):
                cells[(cell["case"], cell["agent"])] = cell
    for path in (directory / "checkpoints").glob("*.json"):
        cell = read_json(path)
        cells[(cell["case"], cell["agent"])] = cell
    limit = state.get("max_samples")
    state["cells"] = (list(cells.values()) if active or limit is None
                      else [recover_sample_cell(cell, limit) for cell in cells.values()])
    return state


def checkpoint_pair(directory, cell):
    save_json(directory / f"{cell_key(cell)}.json", cell, durable=True)


def release_unstarted(state, reservations):
    """Transfer admission-only slots from a drained legacy worker into a new attempt."""
    pending = set(reservations)
    cells = []
    for cell in state["cells"]:
        keep = []
        released = False
        for sample in cell.get("sample_results", ()):
            identity = (cell["case"], cell["agent"], sample["number"], sample.get("started_at"), sample.get("batch"))
            if identity not in pending:
                keep.append(sample)
                continue
            evidence = sample.get("evidence") or {}
            if (sample.get("status") not in ("running", "cancelled", "error") or sample.get("result") == "effective"
                    or sample.get("model_requests") or evidence.get("model_requests")
                    or evidence.get("tool_log") or evidence.get("answer") or evidence.get("phases")):
                raise ValueError("交接时发现采样已有实际活动")
            pending.remove(identity)
            released = True
        if released:
            cell = {k: v for k, v in cell.items() if k not in SELECTION_FIELDS}
            cell.update(status="queued", sampling_done=False, sample_results=keep, sample_best=best_from_samples(keep))
        cells.append(cell)
    if pending:
        raise ValueError("交接凭据与原采样编号不符")
    return dict(state, cells=cells)
