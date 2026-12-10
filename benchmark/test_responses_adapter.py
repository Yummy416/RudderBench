import json
import unittest

from broker import model_request
from messages_adapter import MessagesAdapter
from responses_adapter import ResponsesAdapter
from runner import opencode_output_limit_for
from sample_diagnostics import REJECTED_TOOL, Completion, policy_stop_reason


def upstream(*frames):
    return [b"data: " + json.dumps(frame).encode() + b"\n" for frame in frames]


class BailianResponses(unittest.TestCase):
    def test_typed_refusal_through_chat_and_both_protocol_adapters(self):
        chat = {"choices": [{"delta": {"refusal": "I decline."}, "finish_reason": "stop"}]}
        for family, adapter in [("chat", None), ("responses", ResponsesAdapter()), ("anthropic", MessagesAdapter())]:
            for stream in (True, False):
                with self.subTest(family=family, stream=stream):
                    probe = Completion(family, {})
                    probe.data["http_status"] = 200
                    frames = adapter.replies(upstream(chat), "fixture", [], {}, stream) if adapter else [chat]
                    for frame in frames:
                        if frame is not None:
                            probe.observe(frame)
                    self.assertEqual(policy_stop_reason(probe.data), "refusal")
        blocked = {"error": {"code": "content_policy_violation"}}
        gateway = ResponsesAdapter()
        finish = list(gateway.replies(upstream(blocked), "fixture", [], {}, False))[-1]
        self.assertEqual(finish["incomplete_details"]["reason"], "content_filter")
        with self.assertRaises(ValueError):
            list(gateway.replies(upstream({"error": {"code": "insufficient_quota"}}), "fixture", [], {}, False))
    def test_minimax_plain_chat_omits_empty_tools_after_filtering(self):
        model = "MiniMax-M2.5"
        for entries in (None, [], [{"type": "function", "function": {"name": "other_helper"}}]):
            request = {"model": model, "tool_choice": "auto"}
            if entries is not None:
                request["tools"] = entries
            clean, names = model_request(request, "chat", model=model, reasoning_effort="high")
            self.assertFalse(names)
            self.assertNotIn("tools", clean)
            self.assertNotIn("tool_choice", clean)
        allowed = {"type": "function", "function": {"name": "mcp__benchmark__read_record"}}
        clean, _ = model_request({"model": model, "tools": [allowed]}, "chat", model=model, reasoning_effort="low")
        self.assertEqual(clean["tools"], [allowed])

    def test_budget_is_set_on_each_protocol_and_output_limit_is_preserved(self):
        for level, budget in (("low", 1024), ("high", 8192), ("max", 81920)):
            for family, field in (("responses", "max_output_tokens"), ("chat", "max_completion_tokens"), ("anthropic", "max_tokens")):
                with self.subTest(family=family, level=level):
                    body = {"model": "qwen-plus", field: 65536, "reasoning_effort": "low",
                            "thinking_budget": 20, "thinking": {"type": "disabled"}, "enable_thinking": False}
                    clean, _ = model_request(body, family, model="qwen-plus", reasoning_effort=level)
                    self.assertEqual(clean["max_tokens" if family == "chat" else field], 32768)
                    self.assertNotIn("max_completion_tokens", clean)
                    self.assertNotIn("reasoning_effort", clean)
                    if family == "anthropic":
                        self.assertEqual(clean["thinking"], {"type": "enabled", "budget_tokens": budget})
                        self.assertNotIn("enable_thinking", clean)
                    else:
                        clean = ResponsesAdapter().request(clean)[0] if family == "responses" else clean
                        self.assertEqual((clean["enable_thinking"], clean["thinking_budget"]), (True, budget))
        for model, requested, expected in (("MiniMax-M2.5", 65536, 32768), ("qwen-plus", 4096, 4096),
                                           ("deepseek-v4-pro-0813", 65536, 65536)):
            clean, _ = model_request({"model": model, "max_tokens": requested}, "chat", model=model, reasoning_effort="low")
            self.assertEqual(clean["max_tokens"], expected)
        self.assertEqual(opencode_output_limit_for("MiniMax-M2.5"), 32768)
        self.assertEqual(opencode_output_limit_for("qwen-plus"), 32768)
        clean, _ = model_request({"model": "MiniMax-M2.5", "max_completion_tokens": 4096, "max_tokens": 2048},
                                 "chat", model="MiniMax-M2.5", reasoning_effort="high")
        self.assertEqual((clean["reasoning_effort"], clean["max_tokens"]), ("medium", 2048))
        self.assertNotIn("max_completion_tokens", clean)

    def test_namespace_calls_and_actual_usage_survive_both_follow_up_forms(self):
        adapter = ResponsesAdapter()
        request = {"model": "MiniMax-M2.5", "instructions": "Original", "input": "Read twice.",
                   "reasoning": {"effort": "xhigh"}, "tools": [{"type": "namespace", "name": "mcp__benchmark", "tools": [
                       {"type": "function", "name": "read_record", "parameters": {"type": "object"}}]}]}
        chat, messages, spaces = adapter.request(request)
        self.assertEqual(chat["reasoning_effort"], "xhigh")
        self.assertEqual(chat["tools"][0]["function"]["name"], "read_record")
        calls = [{"index": i, "id": "call" + str(i), "function": {"name": "read_record", "arguments": "{"}} for i in range(2)]
        frames = upstream({"choices": [{"delta": {"reasoning_content": "private thought"}}]},
                          {"choices": [{"delta": {"tool_calls": calls}}]},
                          {"choices": [{"delta": {"tool_calls": [{"index": i, "function": {"arguments": "}"}} for i in range(2)]},
                                        "finish_reason": "tool_calls"}]},
                          {"usage": {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}})
        events = [event for event in adapter.events(frames, request["model"], messages, spaces) if event]
        result = events[-1]["response"]
        self.assertEqual((result["status"], result["usage"]["total_tokens"]), ("completed", 49))
        self.assertNotIn("private thought", json.dumps(events))
        self.assertEqual([(item["namespace"], item["arguments"]) for item in result["output"]], [("mcp__benchmark", "{}")] * 2)
        outputs = [{"type": "function_call_output", "call_id": "call" + str(i), "output": "ok"} for i in range(2)]
        for prefix, follow_up in (({}, [{"role": "user", "content": "Read twice."}] + result["output"] + outputs),
                                  ({"previous_response_id": result["id"]}, outputs)):
            body, _, _ = adapter.request(dict(request, instructions="New", input=follow_up, **prefix))
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user", "assistant", "tool", "tool"])
            self.assertEqual(body["messages"][0]["content"], "New")
            turn = body["messages"][2]
            self.assertEqual([c["id"] for c in turn["tool_calls"]], ["call0", "call1"])
            self.assertEqual(turn["reasoning_content"], "private thought")

    def test_unregistered_tool_is_feedback_only_in_both_continuation_forms(self):
        adapter = ResponsesAdapter()
        payload = {"model": "fixture", "input": "Read the record.", "tools": [
            {"type": "namespace", "name": "mcp__benchmark", "tools": [{"name": "read_record"}]}]}
        _, history, spaces = adapter.request(payload)
        function = {"name": "mcp_server_benchmark", "arguments": '{"fixture":"original value"}'}
        calls = [{"index": 0, "id": "source-id", "function": function},
                 {"index": 1, "id": "valid-id", "function": {"name": "read_record", "arguments": "{}"}}]
        frame = {"choices": [{"delta": {"tool_calls": calls}, "finish_reason": "tool_calls"}]}
        events = list(adapter.events(upstream(frame), "fixture", history, spaces))
        self.assertNotIn("original value", json.dumps(events))
        self.assertNotIn(function["name"], json.dumps(events))
        reply = events[-1]["response"]
        rejected, valid = reply["output"]
        self.assertEqual((rejected["name"], rejected["arguments"]), (REJECTED_TOOL, "{}"))
        self.assertEqual((valid["name"], valid["namespace"]), ("read_record", "mcp__benchmark"))
        probe = Completion("responses", {})
        probe.observe(events[-1])
        self.assertEqual((probe.data["finish_reason"], probe.data["unregistered_tool_calls"]), ("completed", 1))
        outputs = [{"type": "function_call_output", "call_id": rejected["call_id"], "output": "client diagnostic"},
                   {"type": "function_call_output", "call_id": valid["call_id"], "output": "fixture record"}]
        for settings, items in (({}, [{"role": "user", "content": payload["input"]}] + reply["output"] + outputs),
                                ({"previous_response_id": reply["id"]}, outputs)):
            chat, _, _ = adapter.request(dict(payload, input=items, **settings))
            turn, error, record = chat["messages"][-3:]
            self.assertEqual(turn["tool_calls"][0], {"id": "source-id", "type": "function", "function": function})
            self.assertEqual(error["tool_call_id"], "source-id")
            self.assertEqual(json.loads(error["content"]), {"error": "unknown_tool", "available_tools": ["read_record"]})
            self.assertEqual(record, {"role": "tool", "tool_call_id": "valid-id", "content": "fixture record"})
        # An interrupted stream, refusal or length cutoff cannot turn into a completed rejection.
        for finish in ("refusal", "length", "content_filter", None):
            frame["choices"][0]["finish_reason"] = finish
            if finish is None:
                with self.assertRaises(ValueError):
                    list(adapter.events(upstream(frame), "fixture", [], spaces))
            else:
                result = list(adapter.events(upstream(frame), "fixture", [], spaces))[-1]["response"]
                self.assertFalse(any(item["type"] == "function_call" for item in result["output"]))

    def test_incomplete_stream_does_not_emit_a_tool_call_or_report_success(self):
        adapter = ResponsesAdapter()
        choices = [{"delta": {"content": "partial", "tool_calls": [
            {"index": 0, "id": "call0", "function": {"name": "read_record", "arguments": "{"}}]}}]
        result = list(adapter.events(upstream({"choices": choices}, {"choices": [{"finish_reason": "length"}]}),
                                     "qwen-plus", [], {"read_record": None}))[-1]["response"]
        self.assertEqual((result["status"], result["incomplete_details"]["reason"]), ("incomplete", "max_output_tokens"))
        self.assertEqual([item["type"] for item in result["output"]], ["message"])
        with self.assertRaises(ValueError):
            list(adapter.events(upstream({"choices": choices}), "qwen-plus", [], {}))


if __name__ == "__main__":
    unittest.main()
