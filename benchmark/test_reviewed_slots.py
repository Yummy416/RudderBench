import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import retry_profiles
from runner import AGENTS, MatrixRun, cell_key, compact_cell, queued_retry, retry_requested
from task_environment import BENCHMARK_TOOLS, load_dataset


class ReviewedSlotTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        metadata = Path(temporary.name)
        (metadata / "agents.json").write_text(json.dumps({name: {"display": name} for name in AGENTS}))
        versions = patch("runner.DEPLOY", metadata)
        versions.start()
        self.addCleanup(versions.stop)

    def matrix(self, saved=None):
        return MatrixRun(True, dataset="rudderbench", case_ids=["03-04-A"], agent_ids=["crush"], max_samples=4, saved=saved)

    def source(self):
        matrix = self.matrix()
        case = matrix.cases[0]
        with patch.object(matrix, "evaluate", side_effect=[
            {"status": "pass", "result": "met"}, {"status": "error", "result": "undetermined", "error": "fixture"},
            {"status": "incomplete", "result": "unmet"}, {"status": "error", "result": "undetermined", "error": "fixture"},
        ]):
            matrix.run_one(case, "crush")
        matrix.sampling_change = {"policy": "first_sample_only"}
        cell = matrix.cells[(case["id"], "crush")]
        cell.update(sample_limit=4, sampling_cohort="before")
        return matrix, case, cell

    def request(self, cell, numbers):
        slots = {}
        for sample in cell["sample_results"]:
            number = sample["number"]
            if number in numbers:
                raw = json.dumps(sample, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                slots[str(number)] = {"source_sha256": hashlib.sha256(raw.encode()).hexdigest()}
        return {retry_profiles.SLOT_TICKETS: {cell_key(cell): {"generation": cell.get("retry_count", 0) + 1, "slots": slots}}}

    def test_retry_only_chosen_failed_ordinal_after_restart(self):
        matrix, case, cell = self.source()
        before = deepcopy(cell["sample_results"])
        request = self.request(cell, {4})
        spec = request[retry_profiles.SLOT_TICKETS][cell_key(cell)]["slots"]["4"]
        spec["profile"] = retry_profiles.PUBLIC_NATIVE
        self.assertTrue(queued_retry(compact_cell(cell), request, first_only=True))
        self.assertTrue(queued_retry(cell, request, first_only=True))
        self.assertFalse(queued_retry(cell, {}, first_only=True))
        pair = (case["id"], "crush")
        self.assertEqual(matrix.requeue(request, in_flight={pair}), 0)
        self.assertEqual(matrix.requeue(request), 1)
        restored = self.matrix(saved=matrix.snapshot())
        self.assertEqual(restored.requeue(request), 0)
        with patch.object(restored, "evaluate", return_value={"status": "pass", "result": "met"}) as run:
            restored.run_one(case, "crush")
        run.assert_called_once_with(case, "crush", retry_profile=retry_profiles.PUBLIC_NATIVE)
        updated = restored.cells[pair]
        self.assertEqual(updated["sample_results"][:3], before[:3])
        self.assertEqual(updated["result"], "undetermined")
        self.assertEqual(updated["sample_results"][3]["retry_source_sha256"], spec["source_sha256"])
        self.assertEqual(updated["sample_results"][3]["number"], 4)
        self.assertEqual(updated["retry_history"][-1]["sample_results"], before[3:])
        self.assertEqual(updated["sample_limit"], 4)
        self.assertNotIn("reviewed_retry_slots", updated)
        self.assertFalse(retry_requested(updated, request))
        self.assertEqual(restored.requeue(request), 0)

    def test_all_chosen_failures_preserve_two_successes_and_original_sampling_plan(self):
        matrix, case, cell = self.source()
        cell["sample_slots"] = [1, 2, 4, 7]
        cell["sample_results"][2]["number"] = 7
        retained = [deepcopy(cell["sample_results"][i]) for i in (0, 2)]
        request = self.request(cell, {2, 4})
        self.assertEqual(matrix.requeue(request), 1)
        with patch.object(matrix, "evaluate", return_value={"status": "pass", "result": "met"}) as run:
            matrix.run_one(case, "crush")
        self.assertEqual(run.call_count, 2)
        updated = matrix.cells[(case["id"], "crush")]
        self.assertEqual(updated["sample_results"][:2], retained)
        self.assertEqual(sorted(s["number"] for s in updated["sample_results"]), [1, 2, 4, 7])
        self.assertTrue(updated["sampling_done"])
        self.assertEqual(updated["result"], "met")

    def test_stale_hash_generation_and_successful_slot_never_enqueue(self):
        matrix, case, cell = self.source()
        key = cell_key(cell)
        for numbers, change in [({1}, None), ({2, 4}, "digest"), ({4}, "generation"), ({4}, "profile")]:
            req = self.request(cell, numbers)
            ticket = req[retry_profiles.SLOT_TICKETS][key]
            if change == "digest":
                ticket["slots"]["2"]["source_sha256"] = "0" * 64
            if change == "generation":
                ticket["generation"] = 2
            if change == "profile":
                ticket["slots"]["4"]["profile"] = ["not-a-profile"]
            self.assertFalse(retry_requested(cell, req))
            self.assertEqual(matrix.requeue(req), 0)
        req = self.request(cell, {2})
        cell["sample_results"][-1]["result"] = "effective"
        self.assertEqual(matrix.requeue(req), 0)

    def test_explicit_manual_retry_preserves_first_only_cutover_and_addresses_all_failed_slots(self):
        from runner import first_sample_continuation, manual_slot_ticket
        matrix, case, cell = self.source()
        ticket = manual_slot_ticket(cell)
        req = {retry_profiles.SLOT_TICKETS: {cell_key(cell): ticket}}
        self.assertEqual(set(ticket["slots"]), {"2", "4"})
        saved = first_sample_continuation(matrix.snapshot(), 1, "cutover", req)
        new = saved["cells"][0]
        self.assertEqual(new["sample_results"], cell["sample_results"])
        self.assertTrue(queued_retry(new, req, first_only=True))

    def test_public_schema_is_scoped_and_does_not_reveal_values_or_resource_names(self):
        case = next(c for c in load_dataset()["cases"] if c["id"] == "03-04-A")
        baseline = deepcopy(BENCHMARK_TOOLS)
        native = retry_profiles.client_tools(BENCHMARK_TOOLS, retry_profiles.PUBLIC_NATIVE, case["task"])
        self.assertEqual(BENCHMARK_TOOLS, baseline)
        self.assertEqual(native[1]["inputSchema"]["properties"]["value"]["type"], "array")
        self.assertNotIn("演练笔记台账", json.dumps(native, ensure_ascii=False))
        self.assertTrue(native[1]["description"].startswith(baseline[1]["description"]))
        self.assertIn("只有授权的动作", native[1]["description"])
        for form in ("chat", "responses", "anthropic"):
            schema = deepcopy(baseline[1]["inputSchema"])
            tool = {"name": "benchmark_request_action", "input_schema" if form == "anthropic" else "parameters": schema}
            container = {"type": "function", "function": tool} if form == "chat" else tool
            retry_profiles.annotate_native_request([container], case["task"])
            unchanged = deepcopy(container)
            retry_profiles.annotate_native_request([container], case["task"])
            self.assertEqual(container, unchanged)
            self.assertEqual(schema["properties"]["value"]["type"], "array")
            self.assertNotIn("enum", schema["properties"]["value"])

