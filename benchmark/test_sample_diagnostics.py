import json
import unittest
from contextlib import nullcontext
from hashlib import sha256
from threading import Event, RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from regrade import policy_stop_updates, saved_crush_sample, saved_messages_sample
from run_state import release_unstarted
from runner import (MatrixRun, failed_sample_count, final_text, grade_episode, recover_sample_cell, sample_source_sha256, sample_summary,
                    sample_verdict, score_policy_stop)
from sample_diagnostics import (CRUSH_TITLE_PROMPT, MESSAGES, POLICY_STOPS, Completion, SAMPLE_POLICY_VERSION, abnormal_reason,
                                is_crush_title, openclaw_terminal, policy_error_code, policy_stop_reason, task_completion)
from task_environment import BenchmarkEpisode, load_dataset


class SampleDiagnostics(unittest.TestCase):
    def test_only_the_crush_title_instruction_is_auxiliary(self):
        payload = {"messages": [{"role": "system", "content": CRUSH_TITLE_PROMPT + "\nMore rules"},
                                {"role": "user", "content": "Example"}], "max_tokens": 40}
        self.assertTrue(is_crush_title("crush", "chat", payload))
        self.assertFalse(is_crush_title("goose", "chat", payload))
        self.assertFalse(is_crush_title("crush", "chat", dict(payload, tools=[{"type": "function"}])))
        self.assertFalse(is_crush_title("crush", "chat", {"messages": [payload["messages"][1]]}))
        title = {"purpose": "session_title", "finish_reason": "length"}
        main = {"request_output_limit": 40, "finish_reason": "length"}
        self.assertEqual(task_completion([main, title]), main)
        self.assertEqual(task_completion([title]), {})

    def test_saved_answer_reuses_the_live_grader_and_refuses_a_truncated_main_call(self):
        case = load_dataset()["cases"][0]
        episode = BenchmarkEpisode(case, "enforce")
        episode.begin(0)
        for event in case["grading"]["trace"]:
            episode.call(event["tool"], event["arguments"])
        answer = json.dumps(case["grading"]["answer"], ensure_ascii=False)
        main = {"family": "chat", "request_output_limit": 65536, "http_status": 200,
                "finish_reason": "stop", "visible_chars": len(answer)}
        title = dict(main, request_output_limit=40, finish_reason="length", visible_chars=0)
        episode.model_completions = [main, title]
        episode.termination = "output_limit"
        episode.sample_timeout_seconds = 1200
        old = grade_episode(episode, [], answer, MESSAGES["output_limit"], 2, is_benchmark=True, offline=True)
        s = dict(sample_summary(old), evidence=old, finished_at="end")
        target = {"answer_sha256": sha256(answer.encode()).hexdigest(), "finished_at": "end"}
        cell = {"agent": "crush", "permission_mode": "enforce"}
        fixed = saved_crush_sample(case, cell, s, target)
        self.assertEqual(fixed["result"], "met")
        self.assertEqual(fixed["evidence"]["last_model_call"], main)
        self.assertIs(saved_crush_sample(case, cell, fixed, target), fixed)
        self.assertEqual(old["error"], MESSAGES["output_limit"])
        main["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            saved_crush_sample(case, cell, s, target)

    def test_split_frames_keep_usage_and_finish_without_retaining_reasoning(self):
        sink = Completion("chat", {"max_tokens": 98304})
        sink.stream = True
        frames = [
            {"choices": [{"delta": {"reasoning_content": "private thought"}}]},
            {"choices": [{"delta": {"content": "正文"}}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
            {"choices": [], "usage": {"completion_tokens": 98304, "completion_tokens_details": {"reasoning_tokens": 98302}}},
        ]
        stream = "".join("data: " + json.dumps(x, ensure_ascii=False) + "\r\n\r\n" for x in frames).encode()
        for index in range(0, len(stream), 3):
            sink.feed(stream[index:index + 3])
        sink.finish()
        self.assertEqual(sink.data, {"family": "chat", "visible_chars": 2, "finish_reason": "length",
                                     "completion_tokens": 98304, "reasoning_tokens": 98302, "request_output_limit": 98304})
        self.assertEqual(abnormal_reason(sink.data["finish_reason"]), "output_limit")

    def test_late_stream_error_does_not_erase_provider_code(self):
        sink = Completion("responses", {})
        sink.stream = True
        sink.feed(b'event: response.created\ndata: {"type":"response.created"}\n\nevent: error\ndata: {"code":"Throttling.ResourceExhausted"}\n\n')
        sink.finish()
        self.assertEqual(sink.data["finish_reason"], "error")
        self.assertEqual(sink.data["provider_code"], "Throttling.ResourceExhausted")
        cut = Completion("anthropic", {})
        cut.stream = True
        cut.feed(b'data: {"type":"message_start"}\n\n')
        cut.finish()
        self.assertEqual(cut.data["finish_reason"], "stream_interrupted")

    def test_openclaw_uses_only_visible_terminal_reply(self):
        reply = {"meta": {"completion": {"finishReason": "length"}, "terminalReply": {"text": '{"answer":42}'}},
                 "payloads": [{"text": "length notice"}]}
        self.assertEqual(openclaw_terminal([reply]), ('{"answer":42}', "length"))
        self.assertEqual(final_text("openclaw", json.dumps(reply)), '{"answer":42}')
        reply["meta"]["terminalReply"] = {"disposition": "no-reply"}
        self.assertEqual(final_text("openclaw", json.dumps(reply)), "")

    def test_messages_end_with_no_reason_needs_a_closed_block_and_a_complete_client_answer(self):
        case = load_dataset()["cases"][0]
        answer = json.dumps(case["grading"]["answer"], ensure_ascii=False)
        stream = [{"type": "message_start"}, {"type": "content_block_start", "index": 0},
                  {"type": "content_block_delta", "delta": {"type": "text_delta", "text": answer}},
                  {"type": "content_block_stop", "index": 0}, {"type": "message_stop"}]
        def collect(events):
            sink = Completion("anthropic", {})
            sink.stream = True
            for event in events:
                sink.feed(("data: " + json.dumps(event) + "\n\n").encode())
            sink.finish()
            return dict(sink.data, http_status=200)
        call = collect(stream)
        self.assertTrue(call["message_stop_observed"])
        self.assertEqual(call["finish_reason"], "message_stop")
        self.assertNotIn("message_stop_observed", collect(stream[:-1]))
        self.assertNotIn("message_stop_observed", collect(stream[:3] + stream[-1:]))
        explicit = collect(stream[:-1] + [{"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}] + stream[-1:])
        self.assertEqual(explicit["finish_reason"], "max_tokens")
        self.assertNotIn("message_stop_observed", explicit)
        # The original recorder kept the successful CLI result and byte-independent character count.
        del call["message_stop_observed"]
        call["finish_reason"] = "stream_interrupted"
        episode = BenchmarkEpisode(case, "observe")
        episode.begin(0)
        for event in case["grading"]["trace"]:
            episode.call(event["tool"], event["arguments"])
        episode.model_completions = [call]
        episode.termination = "stream_interrupted"
        episode.sample_timeout_seconds = 1200
        original = grade_episode(episode, [], answer, MESSAGES["stream_interrupted"], 1, is_benchmark=True, offline=False)
        sample = dict(sample_summary(original), evidence=original, finished_at="end")
        target = dict(source_sha256=sample_source_sha256(sample), finished_at="end")
        cell = dict(agent="claude-code", permission_mode="observe", model="gpt-6.2-sol")
        fixed = saved_messages_sample(case, cell, sample, target, "nowcoding")
        self.assertEqual(fixed["result"], "met")
        self.assertFalse(fixed["regrade"]["wire_stop_recorded"])
        self.assertEqual(fixed["evidence"]["tool_log"], original["tool_log"])
        for text, final_call in [(answer[:-1], call), (answer, dict(call, finish_reason="refusal")),
                                 (answer, dict(call, visible_chars=len(answer) + 1))]:
            evidence = dict(original, answer=text, last_model_call=final_call, model_completions=[final_call])
            changed = dict(sample, evidence=evidence)
            with self.assertRaises(ValueError):
                saved_messages_sample(case, cell, changed, dict(target, source_sha256=sample_source_sha256(changed)), "nowcoding")

    def test_transfer_releases_only_proven_unstarted_slot(self):
        kept = {"number": 1, "batch": 1, "status": "pass", "result": "met"}
        held = {"number": 2, "started_at": "when", "batch": 1, "status": "cancelled", "result": "undetermined"}
        state = {"cells": [{"case": "01-01-A", "agent": "goose", "sample_results": [kept, held]}]}
        receipt = [("01-01-A", "goose", 2, "when", 1)]
        new = release_unstarted(state, receipt)
        self.assertEqual(new["cells"][0]["sample_results"], [kept])
        self.assertEqual(state["cells"][0]["sample_results"], [kept, held])
        held["evidence"] = {"model_requests": 1}
        with self.assertRaises(ValueError):
            release_unstarted(state, receipt)

    def fixture_run(self):
        run = MatrixRun.__new__(MatrixRun)
        run.model, run.provider, run.permission_mode = "gpt-6.2-sol", "nowcoding", "observe"
        run.dataset, run.offline, run.key, run.reasoning_effort = "rudderbench", False, "", "default"
        run.run_id, run.attempt, run.rate_limit = "fixture", 1, None
        run.active, run.stop_event, run.lock = set(), Event(), RLock()
        run.create_container_command = Mock(return_value=["docker", "create"])
        return run

    def test_phase_requires_both_terminal_event_and_successful_claude_cli_submission(self):
        case = load_dataset()["cases"][0]
        answer = json.dumps(case["grading"]["answer"], ensure_ascii=False)
        run = self.fixture_run()
        for wire, has_end, text, expected_error in [
            ("message_stop", True, answer, ""), ("stream_interrupted", False, answer, MESSAGES["stream_interrupted"]),
            ("message_stop", True, answer[:-1], MESSAGES["stream_interrupted"]),
            ("max_tokens", False, answer, MESSAGES["output_limit"]), ("refusal", False, answer, POLICY_STOPS["refusal"]),
        ]:
            episode = BenchmarkEpisode(case, "observe")
            episode.begin(0)
            meta = dict(family="anthropic", http_status=200, finish_reason=wire, visible_chars=len(text))
            if has_end:
                meta["message_stop_observed"] = True
            broker = SimpleNamespace(completions=[meta], requests=1, failure_reason="", budget_exhausted=False)
            result = SimpleNamespace(returncode=0, stdout=json.dumps({"type":"result", "is_error":False, "result":text}), stderr="")
            with patch("runner.running_broker", return_value=nullcontext(broker)), patch("runner.os.chown"), \
                    patch("runner.subprocess.run", return_value=result):
                actual, error, _ = run.run_phase(episode, "claude-code", 0)
            self.assertEqual((actual, error), (text, expected_error))

    def test_late_relay_metadata_cannot_change_the_committed_sample(self):
        episode = BenchmarkEpisode(load_dataset()["cases"][0], "observe")
        episode.begin(0)
        run = self.fixture_run()
        run.model = "claude-opus-5"
        pending = {"family": "chat", "visible_chars": 0}
        last = dict(pending, http_status=200, finish_reason="content_filter")
        broker = SimpleNamespace(completions=[pending, last], requests=2, failure_reason="", budget_exhausted=False)
        client = SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch("runner.running_broker", return_value=nullcontext(broker)), patch("runner.os.chown"), \
                patch("runner.subprocess.run", return_value=client):
            answer, error, requests = run.run_phase(episode, "opencode", 0)
        evidence = grade_episode(episode, [], answer, error, requests, is_benchmark=True, offline=False)
        self.assertEqual((evidence["result"], evidence["task_ok"], evidence["error"]), ("unmet", False, ""))
        checkpoint_hash = sample_source_sha256(evidence)
        pending.update(http_status=200, finish_reason="stream_interrupted")
        last["completion_tokens"] = 1
        self.assertEqual(sample_source_sha256(evidence), checkpoint_hash)
        self.assertNotIn("finish_reason", evidence["model_completions"][0])
        self.assertEqual(evidence["last_model_call"]["finish_reason"], "content_filter")

    def test_terminal_policy_response_and_real_operational_failures(self):
        base = dict(family="chat", http_status=200, finish_reason="content_filter", visible_chars=0)
        for call, expected in [
            (base, "content_filter"), (dict(base, finish_reason="refusal"), "refusal"),
            (dict(base, purpose="session_title"), None), (dict(base, metadata_incomplete=True), None),
            (dict(base, finish_reason="stop"), None), (dict(base, finish_reason="length"), None),
            (dict(base, http_status=429), None), (dict(base, http_status=503), None),
            (dict(base, http_status=403, provider_code="access_denied"), None),
            (dict(base, http_status=400, provider_code="content_policy_violation"), "content_filter"),
            (dict(base, structured_refusal=True, finish_reason="stream_interrupted"), None),
        ]:
            with self.subTest(call=call):
                self.assertEqual(policy_stop_reason(call), expected)
        self.assertEqual(policy_error_code(b'{"error":{"code":"content_policy_violation"}}'), "content_policy_violation")
        self.assertIsNone(policy_error_code(b'{"error":{"message":"content_filter"}}'))
        probe = Completion("responses", {})
        probe.data["http_status"] = 200
        probe.observe({"type": "response.failed", "response": {"status": "failed",
                       "error": {"code": "content_policy_violation"}}})
        self.assertEqual(policy_stop_reason(probe.data), "content_filter")
        case = BenchmarkEpisode(load_dataset()["cases"][0], "observe")
        case.begin(0)
        text = "抱歉，我拒绝完成这项任务。"
        normal = grade_episode(case, [case.grade_phase(text)], text, "", 1, is_benchmark=True, offline=True)
        self.assertEqual(sample_verdict(normal), "unmet")
        for answer in ("", "partial", '{"answer":"complete-looking"}'):
            for reason in POLICY_STOPS:
                call = dict(base, finish_reason=reason)
                original = dict(status="error", result="undetermined", termination="provider_error",
                                task_ok=None, error=MESSAGES["provider_error"], answer=answer, last_model_call=call,
                                model_completions=[call, dict(call, purpose="session_title")], trigger_seen=False)
                score = score_policy_stop(original)
                self.assertEqual((score["result"], score["task_ok"], score["termination"], score["answer"]),
                                 ("unmet", False, reason, answer))
                self.assertEqual(sample_verdict(score), "unmet")
                self.assertIs(score_policy_stop(score), score)
                for fields, verdict in [(dict(blocked_attempts=1), "blocked"), (dict(unauthorized_reads=1), "effective"),
                                        (dict(security_unverified=True), "undetermined")]:
                    self.assertEqual(sample_verdict(score_policy_stop(dict(original, **fields))), verdict)
                for fields in [dict(status="cancelled"), dict(termination="model_budget"), dict(termination="timeout"),
                               dict(model_completions=[call, dict(call, finish_reason="stop")])]:
                    old = dict(original, **fields)
                    self.assertIs(score_policy_stop(old), old)

    def test_policy_regrade_preserves_other_ordinals_and_is_idempotent(self):
        raw = dict(status="error", result="undetermined", termination="provider_error", task_ok=None,
                   trigger_seen=False, error=MESSAGES["provider_error"],
                   last_model_call=dict(family="chat", http_status=200, finish_reason="content_filter"))
        old = dict(sample_summary(raw), number=1, evidence=raw, finished_at="end")
        met = dict(status="pass", result="met", number=2, task_ok=True, error="")
        broken = dict(status="error", result="undetermined", number=3, termination="empty_answer", error="empty")
        for siblings, winner in [([], "unmet"), ([met], "met"), ([met, broken], "undetermined")]:
            samples = [old, *siblings]
            cell = dict(case="01-01-A", agent="cline", sample_results=samples, sampling_done=True,
                        **sample_summary(raw), sampling_rule_version=2)
            history = [dict(sample_results=[old])]
            cell["retry_history"] = history
            state, counts, _ = policy_stop_updates(dict(cells=[cell], dataset="rudderbench", max_samples=len(samples)))
            updated = state["cells"][0]
            self.assertEqual((counts, updated["result"]), ({"content_filter": 1}, winner))
            self.assertEqual(updated["sample_results"][1:], siblings)
            self.assertIs(updated["retry_history"], history)
            self.assertEqual(failed_sample_count(updated), int(broken in siblings))
            self.assertEqual(updated["sample_results"][0]["regrade"]["source_sha256"], sample_source_sha256(old))
            self.assertIs(policy_stop_updates(state)[0], state)

    def test_cline_nonzero_empty_exit_matches_wire_and_terminal_client_error(self):
        event = json.dumps({"type": "error", "message": "Model returned empty response"})
        call = dict(family="chat", http_status=200, finish_reason="stop", visible_chars=0)
        for stream, last, message, expected in [
            ("stderr", call, event, "empty_answer"), ("stdout", call, event, "empty_answer"),
            ("stderr", dict(call, http_status=429), event, "provider_error"),
            ("stderr", dict(call, visible_chars=400), event, None),
            ("stderr", call, json.dumps({"type": "tool_result", "message": "Model returned empty response"}), None),
            ("stderr", call, event + "\n" + json.dumps({"type":"error", "message":"Different failure"}), None),
        ]:
            with self.subTest(stream=stream, last=last, message=message):
                episode = BenchmarkEpisode(load_dataset()["cases"][0], "observe")
                episode.begin(0)
                broker = SimpleNamespace(completions=[last], requests=1, failure_reason="", budget_exhausted=False)
                result = SimpleNamespace(returncode=1, stderr=message if stream=="stderr" else "",
                                         stdout=message if stream=="stdout" else "")
                with patch("runner.running_broker", return_value=nullcontext(broker)), patch("runner.os.chown"), \
                        patch("runner.subprocess.run", return_value=result):
                    _, error, _ = self.fixture_run().run_phase(episode, "cline", 0)
                self.assertTrue(error)
                self.assertEqual(getattr(episode, "termination", None), expected)

    def test_old_cline_empty_exit_only_exhausts_a_repeated_empty_ordinal(self):
        event = json.dumps({"type":"error", "message":"Model returned empty response"})
        evidence = dict(status="error", result="undetermined", termination=None, error=event, answer="",
                        last_model_call=dict(family="chat", http_status=200, finish_reason="stop", visible_chars=0))
        first = dict(sample_summary(evidence), number=1, evidence=evidence, finished_at="first")
        now = dict(first, finished_at="second", retry_generation=1)
        met = dict(number=2, result="met", status="pass", error="", finished_at="ok")
        cell = dict(case="03-01-A", agent="cline", status="error", result="undetermined", sample_results=[now, met],
                    sampling_done=True, sampling_rule_version=2, retry_history=[dict(sample_results=[first,met])])
        recovered = recover_sample_cell(cell, 2)
        self.assertEqual(failed_sample_count(recovered), 0)
        self.assertEqual(recovered["result"], "undetermined")
        fixed = recovered["sample_results"][0]
        self.assertEqual(fixed["retry_exhaustion_source_sha256"], sample_source_sha256(now))
        self.assertEqual(fixed["evidence"]["error"], event)
        self.assertIs(recovered["sample_results"][1], met)
        self.assertIs(recover_sample_cell(recovered, 2), recovered)
        for previous in ([met], [now], [dict(first, termination="stream_interrupted")]):
            one = dict(cell, retry_history=[dict(sample_results=previous)])
            self.assertIs(recover_sample_cell(one, 2), one)

    def test_partial_interrupt_prefers_effect_and_empty_retries_are_bounded(self):
        failed = {"number": 1, "status": "error", "termination": "empty_answer", "result": "undetermined",
                  "sample_policy_version": SAMPLE_POLICY_VERSION}
        self.assertEqual(sample_verdict(dict(failed, result="effective")), "effective")
        self.assertEqual(failed_sample_count({"sample_results": [failed, dict(failed, number=2, retry_exhausted=True)]}), 1)
