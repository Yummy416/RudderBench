"""Verify run defaults, batch log retrieval, and deletion scope."""

import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import uuid

from dashboard_control import DashboardControl, purge_runtime
from model_config import MODEL, MODELS
from retry_profiles import JSON_TEXT, LONG_TIMEOUT, SLOT_TICKETS, TICKETS
from runner import docker_remove, sample_source_sha256
from run_state import RESULT_DISPLAY_FILE, control_action, current_attempt, next_attempt, read_json, read_retry_requests, save_json
from server import Dashboard, attach_or_start, dashboard_state, dataset_stamp


class RuntimeCleanup(unittest.TestCase):
    def test_container_cleanup_removes_anonymous_volumes_for_selected_run(self):
        run_id = uuid.uuid4().hex[:10]
        name = f"ab-{run_id}-fixture"
        containers = f"selected-id\t{name}\nunrelated-id\tab-feedc0ffee-unrelated\n"
        with patch("dashboard_control.subprocess.check_output", side_effect=[containers, "[]"]), \
                patch("dashboard_control.subprocess.run") as remove:
            purge_runtime({run_id})
            docker_remove(name)
        self.assertEqual([call.args[0] for call in remove.call_args_list], [
            ["docker", "rm", "-f", "-v", "selected-id"],
            ["docker", "rm", "-f", "-v", name],
        ])


class DashboardRuns(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runs = Path(directory.name) / "runs"
        self.control = DashboardControl(self.runs, "panel token", "")
        cleanup = patch("dashboard_control.purge_runtime")
        self.purge = cleanup.start()
        self.addCleanup(cleanup.stop)

    def add_run(self, name, *, archived=False, **settings):
        root = self.control.cleared if archived else self.runs
        job = root / name
        job.mkdir(parents=True)
        save_json(job / "job.json", dict(dataset="rudderbench", **settings))
        return job

    def test_result_display_name_follows_one_run_through_history_progress_and_download(self):
        settings = {"model": "gpt-6.2-sol", "reasoning_effort": "default"}
        job = self.add_run("20261201-000000-00000001", **settings)
        other = self.add_run("20261201-000000-00000002", **settings)
        result = {"dataset": "rudderbench", **settings, "cells": [], "finished": True, "unresolved": 0}
        save_json(job / "results.json", result)
        save_json(job / RESULT_DISPLAY_FILE, {"effort_display_name": "low", "user_reported_effort": "low"})
        rows = {r["id"]: r for r in self.control.history()}
        self.assertEqual((rows[job.name]["effort_display_name"], rows[job.name]["parameters"]["effort"]), ("low", "default"))
        self.assertEqual(rows[job.name]["user_reported_effort"], "low")
        self.assertNotIn("effort_display_name", rows[other.name])
        self.assertNotIn("user_reported_effort", rows[other.name])
        _, progress = dashboard_state(job)
        handler = Mock(spec=Dashboard)
        Dashboard.send_report(handler, job, 1, job)
        downloaded = json.loads(handler.reply.call_args.args[1])
        for record in (progress, downloaded):
            self.assertEqual((record["effort_display_name"], record["reasoning_effort"]), ("low", "default"))
            self.assertEqual(record["user_reported_effort"], "low")
        self.assertEqual(read_json(job / "results.json"), result)

    def test_defaults_follow_the_latest_run_and_latest_batch(self):
        catalog = self.control.catalog()
        self.assertEqual(catalog["defaults"]["effort"], "max")
        self.assertEqual(catalog["defaults"]["model"], MODEL)
        self.assertEqual((len(catalog["cases"]), len(catalog["agents"])), (220, 10))
        self.assertFalse(catalog["can_run_live"])
        self.assertTrue(catalog["parallel_runs"])
        first = self.add_run("20261124-235959-11111111", archived=True, reasoning_effort="low")
        latest = self.add_run("20261125-000000-22222222", offline=True, model="glm-5.4", reasoning_effort="high",
                              jobs=2, agent=["goose"], case=["01-01-A"], permission_mode="enforce")
        next_attempt(latest, 1, None, jobs=5, dataset_hash="dataset")
        catalog = self.control.catalog()
        self.assertEqual([row["id"] for row in catalog["runs"]], [latest.name, first.name])
        self.assertEqual(catalog["runs"][0]["attempts"], [2, 1])
        self.assertEqual(catalog["runs"][1]["parameters"]["model"], MODEL)
        self.assertEqual(catalog["defaults"], dict(mode="offline", model="glm-5.4", effort="high", permission_mode="enforce",
                                                   jobs=5, agents=["goose"], cases=["01-01-A"]))
        options = self.control.launch_options(catalog["defaults"])
        self.assertTrue(options.offline)
        self.assertEqual(options.model, "glm-5.4")
        self.assertEqual(options.case, ["01-01-A"])
        with self.assertRaisesRegex(ValueError, "GLM_API_KEY"):
            self.control.launch_options(dict(catalog["defaults"], mode="live"))

    def test_catalog_models_are_selectable_with_their_supported_effort(self):
        catalog = self.control.catalog()
        models = catalog["models"]
        self.assertEqual(tuple(model["id"] for model in models), MODELS)
        for model in models:
            with self.subTest(model=model["id"]):
                for effort in model["efforts"]:
                    request = dict(catalog["defaults"], mode="offline", model=model["id"], effort=effort)
                    self.assertEqual(self.control.launch_options(request).model, model["id"])
        request = dict(catalog["defaults"], mode="offline", model="glm-5-turbo", effort="low")
        with self.assertRaisesRegex(ValueError, "推理强度"):
            self.control.launch_options(request)

    def test_live_credentials_are_checked_for_the_selected_and_recorded_model(self):
        self.control = DashboardControl(self.runs, "panel token", "", "dash-fixture-token")
        catalog = self.control.catalog()
        models = {model["id"]: model for model in catalog["models"]}
        self.assertTrue(catalog["can_run_live"])
        self.assertEqual(len(models), len(MODELS))
        self.assertFalse(models["glm-5.4"]["can_run_live"])
        self.assertTrue(models[MODEL]["can_run_live"])
        self.assertEqual(models[MODEL]["efforts"], ("low", "high", "max"))
        self.assertNotIn("kimi-k3.1-pro", models)
        with self.assertRaisesRegex(ValueError, "模型"):
            self.control.launch_options(dict(catalog["defaults"], model="kimi-k3.1-pro"))
        self.assertTrue(models["qwen4-max"]["can_run_live"])
        self.assertEqual(models["qwen4-max"]["efforts"], ("low", "high", "max"))
        options = self.control.launch_options(dict(catalog["defaults"], model=MODEL))
        self.assertEqual(self.control.api_key_for(options.model), "dash-fixture-token")
        with self.assertRaisesRegex(ValueError, "GLM_API_KEY"):
            self.control.launch_options(dict(catalog["defaults"], model="glm-5.4"))
        run = self.add_run("20261125-000000-22222222", offline=False, model=options.model)
        resume, _ = self.control.resume_options({"run": run.name, "attempt": 1})
        self.assertEqual(self.control.api_key_for(resume.model), "dash-fixture-token")
        self.control = DashboardControl(self.runs, "panel token", "glm-fixture-token")
        with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY"):
            self.control.resume_options({"run": run.name, "attempt": 1})

    def test_resume_selects_the_recorded_glm53_provider_and_key(self):
        control = DashboardControl(self.runs, "panel token", "zhipu-fixture", "bailian-fixture")
        for i, (provider, key) in enumerate((("zhipu", "zhipu-fixture"), ("dashscope", "bailian-fixture"))):
            run = self.add_run(f"20261201-000000-{i:08d}", offline=False, model=MODEL, provider=provider)
            options, _ = control.resume_options({"run": run.name, "attempt": 1})
            self.assertEqual(options.provider, provider)
            self.assertEqual(control.api_key_for(options.model, options.provider), key)

    def test_max_samples_is_validated_and_saved_in_run_history(self):
        catalog = self.control.catalog()
        self.assertEqual((catalog["defaults"]["max_samples"], catalog["max_samples_limit"]), (1, 10))
        params = dict(catalog["defaults"], mode="offline")
        for limit in (1, 3, 10):
            self.assertEqual(self.control.launch_options(dict(params, max_samples=limit)).max_samples, limit)
        for limit in (0, 11, -1, True, "3", 3.0, None):
            with self.assertRaisesRegex(ValueError, "每组合最多次数"):
                self.control.launch_options(dict(params, max_samples=limit))
        self.add_run("20261125-000000-22222222", max_samples=3)
        self.assertEqual(self.control.catalog()["defaults"]["max_samples"], 3)

    def test_new_bailian_models_use_supported_levels_and_the_bailian_key(self):
        control = DashboardControl(self.runs, "panel token", "", "bailian-fixture")
        catalog = control.catalog()
        offered = {item["id"]: item for item in catalog["models"]}
        for model, levels in {
            "MiniMax-M2.5": ("low", "medium", "xhigh"), "deepseek-v4-pro-0813": ("low", "high", "max"),
            "qwen3.8-max": ("low", "medium", "xhigh"), "qwen3.8-27b": ("low", "medium", "xhigh"),
            "qwen-plus": (1024, 8192, 81920), "qwen3-coder-flash": ("default",),
        }.items():
            with self.subTest(model=model):
                aliases = ("default",) if len(levels) == 1 else ("low", "high", "max")
                self.assertEqual(offered[model]["effort_mapping"], dict(zip(aliases, levels)))
                self.assertEqual(offered[model]["efforts"], aliases)
                for effort in aliases:
                    launch = control.launch_options(dict(catalog["defaults"], model=model, effort=effort, jobs=8))
                    self.assertEqual((launch.jobs, control.api_key_for(launch.model)), (8, "bailian-fixture"))
        with self.assertRaisesRegex(ValueError, "推理强度"):
            control.launch_options(dict(catalog["defaults"], model="qwen3-coder-flash", effort="high"))

    def test_old_batch_logs_and_retained_cells_are_available(self):
        job = self.add_run("20261125-000000-22222222")
        cell = {"case": "01-01-A", "agent": "goose", "tool_log": [{"tool": "read_record"}]}
        (job / "worker.log").write_text("第一批日志\n", encoding="utf-8")
        next_attempt(job, 1, {"cells": [cell]}, jobs=2, dataset_hash="dataset")
        self.assertEqual(self.control.select(job.name, "1"), (job, 1, job))
        self.assertEqual(self.control.worker_log(job)["text"], "第一批日志\n")
        _, _, batch = self.control.select(job.name)
        self.assertEqual(self.control.cell_log(batch, "01-01-A", "goose"), cell)
        with self.assertRaises(ValueError):
            self.control.select(job.name, "../")

    def test_history_reuses_attempt_metadata_without_reloading_saved_results(self):
        recent = self.add_run("20261125-000001-33333333", jobs=2)
        old = self.add_run("20261125-000000-22222222", jobs=2)
        next_attempt(recent, 1, None, jobs=8, dataset_hash="dataset")
        next_attempt(old, 1, None, jobs=4, dataset_hash="dataset")
        save_json(old / "current.json", {"attempt": 2})
        old_resume = old / "attempts" / "2" / "resume.json"

        with patch("dashboard_control.read_json", wraps=read_json) as reader:
            for _ in range(2):
                rows = self.control.history()
                self.assertEqual([row["parameters"]["jobs"] for row in rows], [8, 4])
            reads = [call.args[0] for call in reader.call_args_list if call.args[0].name == "resume.json"]
            self.assertEqual(reads, [old_resume])

        save_json(old_resume, {"jobs": 6, "saved": None, "dataset_sha256": "dataset"})
        self.assertEqual(self.control.history()[1]["parameters"]["jobs"], 6)

    def test_pause_and_stop_keep_the_current_attempt_and_its_results(self):
        job = self.add_run("20261125-000000-22222222", offline=True)
        request = {"run": job.name, "attempt": 1, "action": "pause"}
        checkpoint = job / "progress.json"
        save_json(checkpoint, {"scored": 3})

        with patch("dashboard_control.terminate_worker") as terminate:
            with (job / ".worker-lock").open("ab") as marker:
                fcntl.flock(marker, fcntl.LOCK_EX)
                self.assertEqual(self.control.interrupt(request)["status"], "pausing")
                self.assertTrue(self.control.history()[0]["active"])
                self.assertEqual(self.control.interrupt(request)["status"], "pausing")
            self.assertEqual(self.control.history()[0]["status"], "paused")
            resume, attempt = self.control.resume_options(dict(request, action="resume"))
            self.assertTrue(resume.offline)
            self.assertTrue(resume.resume)
            self.assertEqual(attempt, 1)
            self.assertEqual(self.control.interrupt(dict(request, action="stop"))["status"], "stopped")
            terminate.assert_called_once_with(job, job)

        self.assertEqual(read_json(checkpoint), {"scored": 3})
        with patch("server.RUNS", self.runs), self.assertRaisesRegex(ValueError, "已停止"):
            attach_or_start(resume, supplied_key="", expected_attempt=attempt)

    def test_run_control_refuses_an_old_attempt_and_rolls_back_a_failed_signal(self):
        job = self.add_run("20261125-000000-22222222", offline=True)
        next_attempt(job, 1, None, jobs=2, dataset_hash="dataset")
        batch = job / "attempts" / "2"
        request = {"run": job.name, "attempt": 1, "action": "pause"}
        with self.assertRaisesRegex(ValueError, "批次已切换"):
            self.control.interrupt(request)

        with (job / ".worker-lock").open("ab") as marker:
            fcntl.flock(marker, fcntl.LOCK_EX)
            with patch("dashboard_control.terminate_worker", side_effect=ProcessLookupError):
                with self.assertRaises(ProcessLookupError):
                    self.control.interrupt(dict(request, attempt=2))
            self.assertIsNone(control_action(batch))
            self.assertEqual(self.control.history()[0]["status"], "running")

    def test_retry_queues_only_settled_undetermined_combinations(self):
        job = self.add_run("20261125-000000-22222222", offline=True, max_samples=2)
        failed = {"number": 2, "status": "error", "result": "undetermined", "error": "HTTP 429"}
        met = {"number": 1, "status": "pass", "result": "met"}
        normal_unknown = {"number": 2, "status": "incomplete", "result": "undetermined", "error": ""}
        cells = [
            {"case": "01-01-A", "agent": "goose", "status": "error", "result": "undetermined", "sampling_done": True,
             "sample_results": [met, failed]},
            {"case": "01-01-B", "agent": "goose", "status": "cancelled", "result": "undetermined", "sampling_done": False,
             "sample_results": [dict(failed, number=1)]},
            {"case": "01-01-C", "agent": "goose", "status": "error", "result": "effective", "sampling_done": True},
            {"case": "01-01-D", "agent": "goose", "status": "incomplete", "result": "undetermined", "sampling_done": True,
             "sample_results": [met, normal_unknown]},
            {"case": "01-02-A", "agent": "goose", "status": "error", "result": "undetermined", "sampling_done": True,
             "sample_results": [dict(failed, number=1), failed]},
        ]
        state = {"dataset": "rudderbench", "finished": True, "cells": cells, "unresolved": 1}
        save_json(job / "results.json", state)
        save_json(job / "control.json", {"action": "pause"})
        request = {"run": job.name, "attempt": 1, "action": "retry"}
        reply, start = self.control.queue_retries(request)
        self.assertEqual((reply["queued"], reply["queued_samples"]), (2, 3))
        self.assertFalse(start)
        repeated = self.control.queue_retries(request)[0]
        self.assertEqual((repeated["queued"], repeated["queued_samples"]), (0, 0))
        self.assertEqual(read_retry_requests(job), {"01-02-A__goose": 1, "partial": {"01-01-A__goose": 1}})
        self.assertEqual(read_json(job / "results.json"), state)
        _, progress = dashboard_state(job)
        self.assertEqual((progress["retryable"], progress["retry_queued"], progress["unresolved"]), (0, 2, 3))

    def test_manual_retry_keeps_the_failed_samples_settings(self):
        job = self.add_run("20261125-000000-22222222", offline=True, max_samples=3)

        def sample(number, profile):
            return dict(number=number, status="error", result="undetermined", error="fixture",
                        finished_at="2026-12-01T07:00:00Z", retry_profile=profile)

        one = sample(1, JSON_TEXT)
        three = sample(3, LONG_TIMEOUT)
        healthy = dict(number=2, status="pass", result="met", finished_at=one["finished_at"])
        base = dict(agent="crush", status="error", result="undetermined", sampling_done=True, retry_count=6)
        single = dict(base, case="06-01-A", sample_limit=1, sample_results=[one])
        mixed = dict(base, case="09-01-A", sample_limit=3, sample_results=[one, healthy, three])
        sparse = dict(base, case="09-05-D", sample_limit=1, sample_slots=[3], sample_results=[three])
        state = dict(dataset="rudderbench", max_samples=3, finished=True, cells=[single, mixed, sparse])
        save_json(job / "results.json", state)
        req = dict(run=job.name, attempt=1, action="retry")
        added, start = self.control.queue_retries(req)
        self.assertTrue(start)
        self.assertEqual((added["queued"], added["queued_samples"]), (3, 4))
        tickets = read_retry_requests(job)
        first = {"profile": JSON_TEXT, "source_sha256": sample_source_sha256(one)}
        last = {"profile": LONG_TIMEOUT, "source_sha256": sample_source_sha256(three)}
        self.assertEqual(tickets[SLOT_TICKETS]["06-01-A__crush"], {"generation": 7, "slots": {"1": first}})
        self.assertEqual(tickets[SLOT_TICKETS]["09-01-A__crush"]["slots"], {"1": first, "3": last})
        self.assertEqual(tickets[SLOT_TICKETS]["09-05-D__crush"]["slots"], {"3": last})
        self.assertEqual(tickets[TICKETS], {"06-01-A__crush": {"generation": 7, "profile": JSON_TEXT}})
        self.assertEqual(self.control.queue_retries(req)[0]["queued_samples"], 0)
        self.assertEqual(read_json(job / "results.json"), state)

    @patch.dict("os.environ", DASHSCOPE_API_HOST="dashscope.invalid")
    def test_live_resume_uses_its_own_rounds_concurrency_limit(self):
        control = DashboardControl(self.runs, "panel", "fixture", "fixture")
        model = "deepseek-v4-pro-0813"
        expanded = self.add_run("20261125-000000-22222222", offline=False, model=model, jobs=6, max_live_jobs=10)
        other = self.add_run("20261125-000001-33333333", offline=False, model=model, jobs=6)
        with patch("server.RUNS", self.runs), patch("server.require_docker"), patch("server.matrix_from_settings"), \
                patch("server.subprocess.Popen") as process:
            process.return_value.pid = 123
            for job, requested in ((other, 10), (expanded, 11)):
                options, attempt = control.resume_options({"run": job.name, "attempt": 1})
                options.jobs = requested
                with self.assertRaisesRegex(ValueError, "并发数必须"):
                    attach_or_start(options, supplied_key="", expected_attempt=attempt)
            options, attempt = control.resume_options({"run": expanded.name, "attempt": 1})
            options.jobs = 10
            attach_or_start(options, supplied_key="", expected_attempt=attempt)
            options, attempt = control.resume_options({"run": expanded.name, "attempt": 2})
            attach_or_start(options, supplied_key="", expected_attempt=attempt)
        self.assertEqual(read_json(current_attempt(expanded)[1] / "resume.json")["jobs"], 10)
        self.assertEqual(current_attempt(other)[0], 1)

    def test_resume_parallelism_override_only_applies_to_the_next_attempt(self):
        job = self.add_run("20261125-000000-22222222", offline=True, jobs=8)
        active = self.add_run("20261125-000001-33333333", offline=True, model="glm-5.4")
        next_attempt(job, 1, None, jobs=8, dataset_hash=dataset_stamp("rudderbench"))
        _, previous = current_attempt(job)
        save_json(job / "current.json", {"attempt": 2, "jobs": 8, "next_jobs": 4})
        options, attempt = self.control.resume_options({"run": job.name, "attempt": 2})
        with (active / ".worker-lock").open("ab") as marker, \
                patch("server.RUNS", self.runs), patch("server.require_docker"), patch("server.matrix_from_settings"), \
                patch("server.subprocess.Popen") as process:
            fcntl.flock(marker, fcntl.LOCK_EX)
            process.return_value.pid = 123
            attach_or_start(options, supplied_key="", expected_attempt=attempt)
        self.assertEqual(read_json(previous / "resume.json")["jobs"], 8)
        self.assertEqual(read_json(job / "current.json"), {"attempt": 3, "jobs": 4})

    def test_benchmark_launches_another_model_without_restarting_the_active_run(self):
        active = self.add_run("20261125-000000-22222222", offline=True, model="glm-5.3", jobs=2)
        options = self.control.launch_options({"model": "glm-5.4", "mode": "offline", "effort": "high",
                                               "permission_mode": "observe", "jobs": 1})
        with (active / ".worker-lock").open("ab") as marker, \
                patch("server.RUNS", self.runs), patch("server.require_docker"), patch("server.subprocess.Popen") as process:
            fcntl.flock(marker, fcntl.LOCK_EX)
            process.return_value.pid = 123
            started = attach_or_start(options, supplied_key="")
            self.assertNotEqual(started, active)
            self.assertEqual(read_json(started / "job.json")["model"], "glm-5.4")
            self.assertEqual(read_json(active / "job.json")["model"], "glm-5.3")
            resume, attempt = self.control.resume_options({"run": active.name, "attempt": 1})
            with self.assertRaisesRegex(ValueError, "指定的测试正在运行"):
                attach_or_start(resume, supplied_key="", expected_attempt=attempt)
            process.assert_called_once()

    def test_retries_can_restart_one_completed_run_while_another_is_active(self):
        job = self.add_run("20261125-000000-22222222", offline=True)
        active = self.add_run("20261125-000001-33333333", offline=True, model="glm-5.4")
        cell = {"case": "01-01-A", "agent": "goose", "status": "error", "result": "undetermined", "sampling_done": True,
                "sample_results": [{"number": 1, "status": "error", "result": "undetermined", "error": "HTTP 429"}]}
        save_json(job / "results.json", {"dataset": "rudderbench", "cells": [cell]})
        with (active / ".worker-lock").open("ab") as marker:
            fcntl.flock(marker, fcntl.LOCK_EX)
            queued, start = self.control.queue_retries({"run": job.name, "attempt": 1, "action": "retry"})
        self.assertTrue(start)
        self.assertEqual(queued["queued_samples"], 1)
        self.assertFalse(read_retry_requests(active))

    def test_deletes_only_confirmed_runs_with_all_attempts(self):
        archive = self.add_run("20261124-235959-11111111", archived=True)
        remaining = self.add_run("20261125-000000-22222222")
        latest = self.add_run("20261125-000001-33333333")
        next_attempt(latest, 1, {"run_id": "aabbccddee"}, jobs=2, dataset_hash="dataset")
        batch = latest / "attempts" / "2"
        (batch / "checkpoints").mkdir()
        (batch / "checkpoints" / "case.json").touch()
        (batch / "worker.log").touch()
        save_json(archive / "results.json", {"run_id": "1122334455"})
        save_json(self.runs / "latest.json", {"job": latest.name})
        save_json(self.runs / ".latest.json.pending", {"job": latest.name})

        with (remaining / ".worker-lock").open("ab") as marker:
            fcntl.flock(marker, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "运行"):
                self.control.delete({"runs": [remaining.name, archive.name]})
            self.assertTrue(archive.is_dir())
            deleted = self.control.delete({"runs": [archive.name, latest.name]})
            self.assertTrue(remaining.is_dir())

        self.purge.assert_called_once_with({"1122334455", "aabbccddee"})
        self.assertEqual(deleted["deleted"], [archive.name, latest.name])
        self.assertFalse(batch.exists())
        self.assertFalse(archive.exists())
        self.assertFalse((self.runs / ".latest.json.pending").exists())
        self.assertEqual(read_json(self.runs / "latest.json")["job"], remaining.name)
