"""Coordinate live GLM-5.4 sampling between independent workers on the same server."""

from contextlib import contextmanager
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException, HTTPSConnection
import fcntl
import json
import math
import os
from random import uniform
from time import time


MODEL = "glm-5.4"
SAMPLE_SLOTS = 4
BACKOFF_SECONDS = (30, 60, 120)
JITTER_SECONDS = 5
START_SPACING = 1.0
# These Zhipu 429 business codes require an account, subscription, or entitlement change.
ACCOUNT_ERRORS = {"1113", "1309", "1311", "1313", "1314", "1315", "insufficient_quota"}


def enabled(model, dataset, offline, max_samples, provider=None):
    shares_account = model == MODEL or (model == "glm-5.3" and provider == "zhipu")
    return shares_account and dataset == "rudderbench" and not offline and max_samples is not None


def retry_after_until(header, now):
    if not isinstance(header, str):
        return None
    value = header.strip()
    if value.isascii() and value.isdecimal() and len(value) <= 10:
        return now + int(value)
    try:
        stamp = parsedate_to_datetime(value)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return max(now, stamp.timestamp())
    except (TypeError, ValueError, OverflowError, OSError):
        pass
    return None


def business_code(body):
    try:
        data = json.loads(body)
    except (TypeError, ValueError, RecursionError):
        return None
    error = data.get("error") if isinstance(data, dict) else None
    code = str(error.get("code", "")) if isinstance(error, dict) else ""
    if (len(code) == 4 and code.isascii() and code.isdecimal()) or code in {"rate_limit_exceeded", "insufficient_quota"}:
        return code
    return None


def zhipu_quota_reset(key, now, host):
    """Look up the reset of exhausted model quota when a 1308 has no Retry-After."""
    connection = HTTPSConnection(host, timeout=3)
    try:
        connection.request("GET", "/api/monitor/usage/quota/limit",
                           headers={"Authorization": key, "Accept": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            return None
        report = json.loads(response.read(65536))
    except (OSError, HTTPException, ValueError, RecursionError):
        return None
    finally:
        connection.close()
    if not isinstance(report, dict) or report.get("code") != 200 or not isinstance(report.get("data"), dict):
        return None
    windows = report["data"].get("limits")
    if not isinstance(windows, list):
        return None
    resets = []
    for window in windows:
        if not isinstance(window, dict) or window.get("type") != "TOKENS_LIMIT":
            continue
        used, reset_ms = window.get("percentage"), window.get("nextResetTime")
        if type(used) in (int, float) and used >= 100 and type(reset_ms) is int and now * 1000 < reset_ms < 10**13:
            resets.append(reset_ms / 1000)
    return max(resets, default=None)


def limited(sample):
    if sample.get("status") != "error":
        return False
    evidence = sample.get("evidence") or sample
    if (sample.get("termination") or evidence.get("termination")) not in (None, "provider_error"):
        return False
    last = evidence.get("last_model_call") or {}
    if last.get("provider_code") in ACCOUNT_ERRORS:
        return False
    status = last.get("http_status")
    if isinstance(status, int) and status >= 400:
        return status == 429
    if last.get("provider_code"):
        return last["provider_code"] == "rate_limit_exceeded"
    if last.get("finish_reason") in ("stop", "end_turn", "completed"):
        return False
    return sample.get("error") in ("智谱推理接口 HTTP 429", "模型接口在响应中报告错误（rate_limit_exceeded）")


def next_limited_sample(cell, sampling_change=None):
    if (sampling_change or {}).get("policy") == "first_sample_only" and cell.get("sampling_cohort") == "before":
        return None
    samples = cell.get("sample_results", ())
    if cell.get("result") == "effective" or any(s.get("result") == "effective" for s in samples):
        return None
    for s in samples:
        tries = s.get("rate_limit_retry", 0)
        interrupted_retry = tries > 0 and s.get("status") == "cancelled"
        if (s.get("result") == "undetermined" and tries < len(BACKOFF_SECONDS)
                and not s.get("retry_exhausted") and (limited(s) or interrupted_retry)):
            return s
    return None


class SharedSampleLimit:
    def __init__(self, directory):
        self.directory = directory

    @contextmanager
    def clock(self):
        # Only worker processes open these files. flock releases its leases on process exit.
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.directory / "next-start").open("ab") as clock:
            fcntl.flock(clock, fcntl.LOCK_EX)
            yield clock.fileno()

    def cooldown(self, retry_index, provider_until, observed_at=None):
        delay = BACKOFF_SECONDS[min(retry_index, len(BACKOFF_SECONDS) - 1)] + uniform(0, JITTER_SECONDS)
        deadline = (time() if observed_at is None else observed_at) + delay
        if isinstance(provider_until, (float, int)) and math.isfinite(provider_until):
            deadline = max(deadline, provider_until)
        with self.clock() as fd:
            deadline = max(deadline, os.fstat(fd).st_mtime)
            os.utime(fd, (deadline, deadline))
        return deadline

    @contextmanager
    def slot(self, stop, drain):
        lease = None
        try:
            while lease is None and not (stop.is_set() or drain.is_set()):
                with self.clock() as fd:
                    now = time()
                    delay = os.fstat(fd).st_mtime - now
                    if delay <= 0:
                        for number in range(SAMPLE_SLOTS):
                            handle = (self.directory / f"slot-{number}").open("ab")
                            try:
                                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            except BlockingIOError:
                                handle.close()
                                continue
                            lease = handle
                            os.utime(fd, (now + START_SPACING, now + START_SPACING))
                            break
                if lease is None:
                    stop.wait(min(1, delay) if delay > 0 else uniform(0.35, 0.85))
            yield lease is not None and not (stop.is_set() or drain.is_set())
        finally:
            if lease is not None:
                lease.close()
