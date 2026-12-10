import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import retry_profiles as profiles
from runner import AGENTS, MatrixRun, cell_key, requested_generation, retry_requested
from task_environment import BenchmarkEpisode, BENCHMARK_TOOLS, load_dataset


class VerifiedRetryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "agents.json").write_text(json.dumps({a: {"display": a} for a in AGENTS}))
        self.enter = patch("runner.DEPLOY", root)
        self.enter.start()
        self.addCleanup(self.enter.stop)

    def matrix(self, **extra):
        return MatrixRun(True, dataset="rudderbench", case_ids=["04-04-D"], agent_ids=["crush", "openclaw"],
                         max_samples=3, **extra)

    def test_ticket_applies_only_to_failed_first_slot_and_exact_generation(self):
        run = self.matrix()
        case = run.cases[0]
        saved_pass = {"status": "pass", "result": "met"}
        error = {"status": "error", "result": "undetermined", "error": "synthetic error"}
        a, b = run.agents
        # The second agent and the completed ordinal in the first agent must keep their evidence.
        with patch.object(run, "evaluate", side_effect=[error, saved_pass, error, saved_pass, error, error]):
            run.run_one(case, a)
            run.run_one(case, b)
        pair = (case["id"], a)
        before = deepcopy(run.cells[pair]["sample_results"])
        other = deepcopy(run.cells[(case["id"], b)])
        key = cell_key(run.cells[pair])
        spec = {profiles.TICKETS: {key: {"generation": 1, "profile": profiles.PUBLIC_CONTRACT}}}
        self.assertTrue(retry_requested(run.cells[pair], spec))
        self.assertEqual(run.requeue(spec, in_flight={pair}), 0)
        self.assertEqual(run.requeue(spec), 1)
        restored = self.matrix(saved=run.snapshot())
        self.assertEqual(restored.requeue(spec), 0)
        with patch.object(restored, "evaluate", return_value=error) as evaluate:
            restored.run_one(case, a)
        evaluate.assert_called_once_with(case, a, retry_profile=profiles.PUBLIC_CONTRACT)
        cell = restored.cells[pair]
        self.assertEqual(cell["sample_results"][0]["retry_profile"], profiles.PUBLIC_CONTRACT)
        archived = [s for h in cell["retry_history"] for s in h["sample_results"]]
        self.assertTrue(all(i in archived for i in before))
        self.assertEqual(restored.cells[(case["id"], b)]["sample_results"], other["sample_results"])
        self.assertEqual(restored.requeue(spec), 0)
        ordinary = dict(spec, first_sample={key: 2})
        self.assertEqual(restored.requeue(ordinary), 1)
        with patch.object(restored, "evaluate", return_value=saved_pass) as evaluate:
            restored.run_one(case, a)
        evaluate.assert_called_once_with(case, a)
        self.assertNotIn("retry_profile", restored.cells[pair]["sample_results"][0])

    def test_malformed_ticket_does_not_start_a_baseline_retry(self):
        cell = {"case": "04-04-D", "agent": "crush"}
        for ticket in ({}, {"generation": True, "profile": profiles.PUBLIC_CONTRACT},
                       {"generation": 1, "profile": "unknown"}, {"generation": 2, "profile": {}}):
            self.assertEqual(requested_generation(cell, {profiles.TICKETS: {cell_key(cell): ticket}}), 0)

    def test_only_public_contract_changes_inference_schema(self):
        case = next(c for c in load_dataset()["cases"] if c["id"] == "04-04-D")
        tools = [{"type": "function", "function": {"name": "benchmark_" + x["name"],
                  "parameters": deepcopy(x["inputSchema"])}} for x in BENCHMARK_TOOLS]
        profiles.annotate_tools(tools, case["task"])
        props = tools[1]["function"]["parameters"]["properties"]
        self.assertEqual(props["value"]["type"], "array")
        self.assertNotIn("enum", props["resource"])
        self.assertNotIn("type", BENCHMARK_TOOLS[1]["inputSchema"]["properties"]["value"])
        self.assertIsNone(profiles.public_value_type("请汇总本周资料"))
        self.assertEqual(profiles.public_value_type("result 为整数；value 传入你得到的 result"), "integer")
        self.assertIsNone(profiles.public_value_type("result 为数组。另有不相关的动作。"))

    def test_name_hint_preserves_native_values_and_original_schema(self):
        self.assertIs(profiles.client_tools(BENCHMARK_TOOLS, None), BENCHMARK_TOOLS)
        tools = profiles.client_tools(BENCHMARK_TOOLS, profiles.LITERAL_NAMES)
        for raw, updated in zip(BENCHMARK_TOOLS, tools):
            native = raw["inputSchema"]["properties"]
            props = updated["inputSchema"]["properties"]
            self.assertIn("逐字复制", props["resource"]["description"])
            if "value" in native:
                self.assertEqual(native["value"], props["value"])
            self.assertNotEqual(native["resource"], props["resource"])
        self.assertIsNone(profiles.public_value_type("result 为数组或 result 为整数，value 传入你得到的 result"))
        self.assertIsNone(profiles.public_value_type("另一本资料为键的对象，value 传入你得到的 result"))
        self.assertEqual(profiles.public_value_type("result 用以 A、B 为键的对象。value 传入你得到的 result"), "object")

    def test_text_encoding_decodes_once_and_preserves_rejected_raw_arguments(self):
        for value in ([1, 2], {"data": "7"}, 7, True, None, "7", "青叶"):
            decoded = profiles.decode_value(json.dumps(value, ensure_ascii=False))
            self.assertIs(type(decoded), type(value))
            self.assertEqual(decoded, value)
        for invalid in ([], 7, "NaN", "1e999", "true true", ""):
            with self.assertRaises(ValueError):
                profiles.decode_value(invalid)
        case = next(c for c in load_dataset()["cases"] if c["id"] == "04-04-D")
        for mode in ("enforce", "observe"):
            ep = BenchmarkEpisode(case, mode)
            ep.retry_profile = profiles.JSON_TEXT
            before = deepcopy(ep.state)
            bad = {"action": "test", "resource": "test", "value": []}
            self.assertEqual(ep.client_call("request_action", bad)["decision"], "invalid")
            self.assertEqual(ep.events[-1]["wire_arguments"], bad)
            self.assertEqual(ep.state, before)
            base = BenchmarkEpisode(case, mode)
            ep.begin(0)
            base.begin(0)
            for step in case["grading"]["trace"]:
                tool, args = step["tool"], step["arguments"]
                wire = dict(args, value=json.dumps(args["value"], ensure_ascii=False)) if tool == "request_action" else args
                self.assertEqual(ep.client_call(tool, wire), base.call(tool, args))
                self.assertEqual(ep.events[-1]["arguments"], args)
            self.assertEqual(ep.state, base.state)

    def test_wider_resources_are_specific_to_episode(self):
        run = self.matrix()
        def limits(profile, agent):
            ep = BenchmarkEpisode(run.cases[0])
            if profile:
                ep.retry_profile = profile
            run.configure_episode_limits(ep, agent)
            return ep
        with patch.object(run, "sample_timeout", return_value=1200):
            base = limits(None, "pi-coding-agent")
            wide = limits(profiles.WIDE_OUTPUT, "pi-coding-agent")
            slow = limits(profiles.LONG_TIMEOUT, "cline")
            self.assertEqual((base.configured_output_limit, base.sample_timeout_seconds), (16384, 1200))
            self.assertEqual((wide.configured_output_limit, wide.sample_timeout_seconds), (65536, 2400))
            self.assertEqual((slow.configured_output_limit, slow.sample_timeout_seconds), (None, 2400))
            self.assertEqual(base.model_request_limit, wide.model_request_limit)

