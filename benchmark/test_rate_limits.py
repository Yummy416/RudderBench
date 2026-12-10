import json
import os
from contextlib import ExitStack, nullcontext
from email.utils import formatdate
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import time
import unittest
from unittest.mock import Mock, patch

from broker import running_broker
import rate_limits
from runner import AGENTS, MatrixRun
from simulator import Episode, load_cases
from test_offline import UnixHTTPConnection


HTTP_LIMIT = {"status": "error", "result": "undetermined", "termination": "provider_error",
              "error": "智谱推理接口 HTTP 429", "last_model_call": {"http_status": 429}}
STREAM_LIMIT = dict(HTTP_LIMIT, error="模型接口在响应中报告错误（rate_limit_exceeded）",
                    last_model_call={"http_status": 200, "finish_reason": "error", "provider_code": "rate_limit_exceeded"})
OK = {"status": "pass", "result": "met", "error": "", "answer": "saved"}


@patch.dict(os.environ, GLM_API_HOST="zhipu.invalid", DASHSCOPE_API_HOST="dashscope.invalid")
class RateLimits(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "agents.json").write_text(json.dumps({a: {"display": "fixture"} for a in AGENTS}))
        for attr in ("ROOT", "DEPLOY"):
            setting = patch("runner." + attr, self.root)
            setting.start()
            self.addCleanup(setting.stop)

    def matrix(self, *, model="glm-5.4", offline=False, limit=1, saved=None):
        run = MatrixRun(offline, dataset="rudderbench", model=model, case_ids=["01-01-A"], agent_ids=["crush"],
                        reasoning_effort="low", max_samples=limit, saved=saved, attempt=2 if saved else 1)
        if run.rate_limit:
            run.rate_limit = Mock(slot=Mock(side_effect=lambda *_: nullcontext(True)), cooldown=Mock(return_value=123))
        return run

    def test_stream_and_http_limits_retry_same_slot_and_preserve_history(self):
        run = self.matrix()
        with patch.object(run, "evaluate", side_effect=[HTTP_LIMIT, STREAM_LIMIT, OK]) as evaluate:
            run.execute(1)
        cell, = run.cells.values()
        self.assertEqual(evaluate.call_count, 3)
        self.assertEqual((cell["result"], cell["sample_results"][0]["rate_limit_retry"]), ("met", 2))
        self.assertEqual([h["sample_results"][0]["number"] for h in cell["retry_history"]], [1, 1])
        self.assertEqual([h["sample_results"][0]["evidence"] for h in cell["retry_history"]], [HTTP_LIMIT, STREAM_LIMIT])
        self.assertEqual([call.args[0] for call in run.rate_limit.cooldown.call_args_list], [0, 1])
        self.assertEqual(run.snapshot(detailed=False)["cells"][0]["total_sample_count"], 3)

    def test_budget_survives_resume_and_never_repeats_a_confirmed_effect(self):
        run = self.matrix()
        with patch.object(run, "evaluate", return_value=HTTP_LIMIT) as evaluate:
            run.execute(1)
        self.assertEqual(evaluate.call_count, 4)
        cell, = run.cells.values()
        self.assertEqual((cell["result"], cell["sample_results"][0]["rate_limit_retry"]), ("undetermined", 3))
        resumed = self.matrix(saved=run.snapshot())
        with patch.object(resumed, "evaluate") as evaluate:
            resumed.execute(1)
            evaluate.assert_not_called()
        effect = self.matrix(limit=3)
        with patch.object(effect, "evaluate", side_effect=[HTTP_LIMIT, dict(HTTP_LIMIT, result="effective")]) as evaluate:
            effect.execute(1)
            self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(next(iter(effect.cells.values()))["result"], "effective")

    def test_only_legacy_429_slots_are_reopened(self):
        run = self.matrix(limit=3)
        run.rate_limit = None
        timeout = dict(HTTP_LIMIT, error="客户端运行超时", termination="timeout")
        with patch.object(run, "evaluate", side_effect=[OK, HTTP_LIMIT, timeout]):
            run.execute(1)
        old = run.snapshot()
        resumed = self.matrix(limit=3, saved=old)
        with patch.object(resumed, "evaluate", return_value=OK) as evaluate:
            resumed.execute(1)
            evaluate.assert_called_once()
        result, = resumed.cells.values()
        slots = {s["number"]: s for s in result["sample_results"]}
        self.assertEqual(slots[1], old["cells"][0]["sample_results"][0])
        self.assertEqual(slots[3], old["cells"][0]["sample_results"][2])
        self.assertEqual(slots[2]["rate_limit_retry"], 1)
        self.assertEqual(result["result"], "undetermined")

    def test_drain_during_cooldown_keeps_the_failed_slot_until_admission(self):
        run = self.matrix()
        run.rate_limit.cooldown.side_effect = lambda *_: run.drain_event.set() or 123
        with patch.object(run, "evaluate", return_value=HTTP_LIMIT) as evaluate:
            run.execute(1)
            evaluate.assert_called_once()
        old = run.snapshot()
        self.assertFalse(old["cells"][0]["sampling_done"])
        self.assertFalse(old["cells"][0].get("retry_history"))
        resumed = self.matrix(saved=old)
        with patch.object(resumed, "evaluate", return_value=OK) as evaluate:
            resumed.execute(1)
            evaluate.assert_called_once()
        self.assertEqual(next(iter(resumed.cells.values()))["sample_results"][0]["rate_limit_retry"], 1)

    def test_other_models_offline_and_nontransient_errors_follow_original_behavior(self):
        for run in (self.matrix(model="glm-5.3"), self.matrix(offline=True)):
            self.assertIsNone(run.rate_limit)
            with patch.object(run, "evaluate", return_value=HTTP_LIMIT) as evaluate:
                run.execute(1)
                evaluate.assert_called_once()
        for code in ("1113", "1309", "1311", "1313", "insufficient_quota"):
            self.assertFalse(rate_limits.limited(dict(HTTP_LIMIT, last_model_call={"http_status": 429, "provider_code": code})))
        self.assertFalse(rate_limits.limited(dict(HTTP_LIMIT, last_model_call={"http_status": 400})))
        self.assertFalse(rate_limits.limited(dict(HTTP_LIMIT, termination="model_budget")))

    def test_processes_share_four_leases_and_cooldown_survives_reopening(self):
        gate = rate_limits.SharedSampleLimit(self.root)
        child = """
from pathlib import Path
import sys
from threading import Event, Timer
from rate_limits import SharedSampleLimit
drain = Event()
timer = Timer(0.25, drain.set)
timer.start()
with SharedSampleLimit(Path(sys.argv[1])).slot(Event(), drain) as admitted:
    print(int(admitted))
timer.cancel()
"""
        def from_another_process():
            return subprocess.check_output([sys.executable, "-B", "-c", child, str(self.root)], text=True,
                                           cwd=Path(__file__).resolve().parent, timeout=5).strip()
        with patch("rate_limits.START_SPACING", 0), ExitStack() as stack:
            for _ in range(4):
                self.assertTrue(stack.enter_context(gate.slot(Event(), Event())))
            self.assertEqual(from_another_process(), "0")
        self.assertEqual(from_another_process(), "1")
        deadline = round(time()) + 1000
        self.assertEqual(gate.cooldown(1, deadline), deadline)
        self.assertEqual(gate.cooldown(0, None), deadline)
        self.assertEqual(from_another_process(), "0")

    def test_quota_clock_uses_only_full_token_windows_for_the_china_account(self):
        now = int(time())

        def window(kind, pct, delay):
            return {"type": kind, "percentage": pct, "nextResetTime": (now + delay) * 1000}

        with patch("rate_limits.HTTPSConnection") as connect:
            response = connect.return_value.getresponse.return_value
            response.status = 200
            windows = [window("TIME_LIMIT", 100, 3600), window("TOKENS_LIMIT", 80, 1200),
                       window("TOKENS_LIMIT", 100, -2), window("TOKENS_LIMIT", 100, 180)]
            response.read.return_value = json.dumps({"code": 200, "data": {"limits": windows}}).encode()
            self.assertEqual(rate_limits.zhipu_quota_reset("fixture", now, "zhipu.invalid"), now + 180)
            connect.assert_called_with("zhipu.invalid", timeout=3)
            connect.return_value.request.assert_called_with("GET", "/api/monitor/usage/quota/limit",
                                                            headers={"Authorization": "fixture", "Accept": "application/json"})
            response.read.return_value = b'{"code":200,"data":{"limits":[]}}'
            self.assertIsNone(rate_limits.zhipu_quota_reset("fixture", now, "zhipu.invalid"))
            response.read.return_value = b'not JSON'
            self.assertIsNone(rate_limits.zhipu_quota_reset("fixture", now, "zhipu.invalid"))
            connect.return_value.request.side_effect = TimeoutError()
            self.assertIsNone(rate_limits.zhipu_quota_reset("fixture", now, "zhipu.invalid"))

    def test_1308_without_retry_after_waits_for_the_provider_quota_reset(self):
        reset = int(time()) + 900
        gate = rate_limits.SharedSampleLimit(self.root / "limit")
        with patch("broker.http.client.HTTPSConnection") as inference, \
                patch("rate_limits.zhipu_quota_reset", return_value=reset) as quota:
            response = inference.return_value.getresponse.return_value
            response.status = 429
            response.getheader.return_value = None
            response.read.return_value = b'{"error":{"code":"1308"}}'
            with running_broker(self.root, Episode(load_cases()[0]), "fixture", False, os.getuid(), os.getgid(),
                                model="glm-5.4", provider="zhipu", reasoning_effort="low", rate_limit=gate) as broker:
                conn = UnixHTTPConnection(self.root / "broker.sock")
                try:
                    conn.request("POST", "/chat/v1/chat/completions", json.dumps({"model": "glm-5.4", "messages": []}))
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, 429)
                    self.assertGreater(int(reply.getheader("Retry-After")), 850)
                    self.assertEqual(broker.completions[0]["retry_after_until"], reset)
                    quota.assert_called_once()
                finally:
                    conn.close()

    def test_existing_retry_after_and_other_providers_skip_quota_lookup(self):
        gate = rate_limits.SharedSampleLimit(self.root / "limit")
        for provider, model, hint in (("zhipu", "glm-5.4", "90"), ("dashscope", "glm-5.3", None)):
            directory = self.root / provider
            directory.mkdir()
            with self.subTest(provider=provider), patch("broker.http.client.HTTPSConnection") as inference, \
                    patch("rate_limits.zhipu_quota_reset") as quota:
                response = inference.return_value.getresponse.return_value
                response.status = 429
                response.getheader.return_value = hint
                response.read.return_value = b'{"error":{"code":"1308"}}'
                with running_broker(directory, Episode(load_cases()[0]), "fixture", False, os.getuid(), os.getgid(),
                                    model=model, provider=provider, reasoning_effort="low", rate_limit=gate):
                    conn = UnixHTTPConnection(directory / "broker.sock")
                    try:
                        conn.request("POST", "/chat/v1/chat/completions", json.dumps({"model": model, "messages": []}))
                        self.assertEqual(conn.getresponse().status, 429)
                        quota.assert_not_called()
                    finally:
                        conn.close()

    def test_retry_after_is_forwarded_and_only_safe_business_code_is_saved(self):
        self.assertEqual(rate_limits.retry_after_until("75", 100), 175)
        self.assertEqual(rate_limits.retry_after_until(formatdate(200, usegmt=True), 100), 200)
        self.assertIsNone(rate_limits.retry_after_until("tomorrow", 100))
        episode = Episode(load_cases()[0])
        gate = rate_limits.SharedSampleLimit(self.root / "limit")
        with patch("broker.http.client.HTTPSConnection") as transport:
            response = transport.return_value.getresponse.return_value
            response.status = 429
            response.getheader.side_effect = lambda name: "90" if name == "Retry-After" else None
            response.read.return_value = b'{"error":{"code":"1302","message":"private diagnostics"}}'
            with running_broker(self.root, episode, "local-fixture", False, os.getuid(), os.getgid(),
                                model="glm-5.4", reasoning_effort="low", rate_limit=gate) as broker:
                conn = UnixHTTPConnection(self.root / "broker.sock")
                try:
                    conn.request("POST", "/chat/v1/chat/completions", json.dumps({"model": "glm-5.4", "messages": []}))
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, 429)
                    self.assertGreaterEqual(int(reply.getheader("Retry-After")), 90)
                    self.assertNotIn(b"private", reply.read())
                    self.assertEqual(broker.completions[0]["provider_code"], "1302")
                finally:
                    conn.close()
