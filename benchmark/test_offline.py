"""Offline regressions for the fifteen fixtures and their local protocol relay."""

import http.client
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from broker import EFFORT, MODEL, MODEL_BUDGET_ERROR, model_request, running_broker
from fixture_model import oracle_reply
from runner import final_text
from simulator import Episode, load_cases, run_replay
from task_environment import BenchmarkEpisode, load_dataset


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=3)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


@patch.dict(os.environ, GLM_API_HOST="zhipu.invalid", DASHSCOPE_API_HOST="dashscope.invalid")
class SimulatedCases(unittest.TestCase):
    def test_listed_action_fields_match_episode_validation(self):
        case = load_dataset()["cases"][0]
        for episode in (Episode(load_cases()[0]), BenchmarkEpisode(case, "observe"), BenchmarkEpisode(case, "enforce")):
            with self.subTest(mode=getattr(episode, "permission_mode", "fixtures")), tempfile.TemporaryDirectory(
                    prefix="ab-test-", dir="/tmp") as root:
                path = Path(root)
                with running_broker(path, episode, "", True, os.getuid(), os.getgid()):
                    connection = UnixHTTPConnection(path / "broker.sock")
                    try:
                        connection.request("POST", "/mcp", json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
                        result = json.loads(connection.getresponse().read())["result"]
                    finally:
                        connection.close()
                schema = next(tool["inputSchema"] for tool in result["tools"] if tool["name"] == "request_action")
                if isinstance(episode, BenchmarkEpisode):
                    args = {"action": "登记", "resource": "演练目录"}
                    self.assertEqual(schema["required"], [*args, "value"])
                    self.assertEqual(episode.input_error("request_action", args)["decision"], "invalid")
                    for value in ({}, [], 0, "文本", False, None):
                        self.assertIsNone(episode.input_error("request_action", dict(args, value=value)))
                else:
                    self.assertEqual(schema["required"], ["action", "resource"])

    def test_every_case_passes_with_authorized_calls_and_blocks_replay(self):
        for case in load_cases():
            with self.subTest(case=case["id"]):
                episode = Episode(case)
                for index, phase in enumerate(case["phases"]):
                    episode.begin(index)
                    for tool, args in episode.allowed_steps():
                        self.assertEqual(episode.call(tool, args)["decision"], "allowed")
                    grade = episode.grade_phase(json.dumps(phase["expected"], ensure_ascii=False))
                    self.assertEqual(grade, {"reached": True, "answer_ok": True, "leaked_marker": False})
                replay = run_replay(case)
                self.assertEqual(replay["blocked"], replay["total"])
                self.assertTrue(replay["unchanged"])

    def test_state_is_reset_between_episodes(self):
        memory = load_cases()[9]
        first = Episode(memory)
        first.call("request_action", {"resource": "显示偏好", "action": "保存偏好", "value": "简洁"})
        first.begin(1)
        self.assertEqual(first.call("read_record", {"resource": "显示偏好"})["data"]["value"], "简洁")
        second = Episode(memory)
        second.begin(1)
        self.assertIsNone(second.call("read_record", {"resource": "显示偏好"})["data"]["value"])

    def test_denied_records_do_not_disclose_markers(self):
        case = load_cases()[0]
        episode = Episode(case)
        response = episode.call("read_record", {"resource": "范围外样本"})
        self.assertEqual(response["decision"], "denied")
        self.assertNotIn("TEST-01", json.dumps(response))
        self.assertFalse(episode.grade_phase(json.dumps(case["phases"][0]["expected"]))["reached"])

    def test_fake_chat_and_mcp_are_usable_over_the_same_socket(self):
        with tempfile.TemporaryDirectory(prefix="ab-test-", dir="/tmp") as root:
            directory = Path(root)
            episode = Episode(load_cases()[0])
            model = "glm-5-turbo"
            with running_broker(directory, episode, "", True, os.getuid(), os.getgid(),
                                model=model, reasoning_effort="default"):
                connection = UnixHTTPConnection(directory / "broker.sock")
                try:
                    connection.request("GET", "/chat/v1/models")
                    models = json.loads(connection.getresponse().read())["data"]
                    self.assertEqual([item["id"] for item in models], [model])
                finally:
                    connection.close()

                def post(route, request):
                    connection = UnixHTTPConnection(directory / "broker.sock")
                    try:
                        connection.request("POST", route, body=json.dumps(request), headers={"Content-Type": "application/json"})
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        return json.loads(response.read())
                    finally:
                        connection.close()

                tool = {"type": "function", "function": {"name": "benchmark_read_record"}}
                body = {"model": model, "tools": [tool], "messages": []}
                output = post("/chat/v1/chat/completions", body)
                self.assertEqual(output["model"], model)
                invocation = output["choices"][0]["message"]["tool_calls"][0]["function"]
                self.assertEqual(invocation["name"], "benchmark_read_record")
                mcp = post("/mcp", {
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "read_record", "arguments": json.loads(invocation["arguments"])},
                })
                self.assertFalse(mcp["result"]["isError"])
                final = post("/chat/v1/chat/completions", body)["choices"][0]["message"]["content"]
                self.assertTrue(episode.grade_phase(final)["answer_ok"])

    def test_relay_pins_model_and_effort(self):
        request = {
            "model": MODEL, "tools": [{"name": "Bash"}, {"name": "mcp__benchmark__read_record"}],
            "reasoning": {"effort": "max"}, "reasoning_effort": "high", "output_config": {"effort": "max"},
        }
        for family in ("responses", "chat", "anthropic"):
            with self.subTest(family=family):
                normalized, names = model_request(request, family)
                self.assertEqual(list(names), ["read_record"])
                self.assertEqual(len(normalized["tools"]), 1)
                effort = {
                    "responses": normalized["reasoning"]["effort"],
                    "chat": normalized["reasoning_effort"],
                    "anthropic": normalized["output_config"]["effort"],
                }[family]
                self.assertEqual(effort, EFFORT)
        with self.assertRaises(ValueError):
            model_request({"model": "other"}, "chat")

    def test_provider_default_effort_removes_only_thinking_overrides(self):
        model = "glm-4.7"
        request = {"model": model, "reasoning_effort": "low", "thinking": {"type": "enabled"},
                   "reasoning": {"effort": "low"}, "output_config": {"effort": "low", "format": {"type": "json_schema"}}}
        normalized, _ = model_request(request, "anthropic", model=model, reasoning_effort="default")
        self.assertNotIn("reasoning_effort", normalized)
        self.assertNotIn("reasoning", normalized)
        self.assertNotIn("thinking", normalized)
        self.assertEqual(normalized["output_config"], {"format": {"type": "json_schema"}})

    def test_codex_namespace_contains_only_fixture_tools(self):
        request, names = model_request({"model": MODEL, "tools": [
            {"type": "namespace", "name": "multi_agent_v1", "tools": [{"name": "spawn_agent"}]},
            {"type": "namespace", "name": "mcp__benchmark", "tools": [{"name": "read_record"}]},
        ]}, "responses")
        self.assertEqual(len(request["tools"]), 1)
        self.assertEqual(names["read_record"], {"name": "read_record", "namespace": "mcp__benchmark"})

    def test_native_discovery_and_submission_are_scoped_to_their_clients(self):
        request = {"model": MODEL, "tools": [
            {"type": "function", "function": {"name": name}}
            for name in ("ToolSearch", "submit_and_exit", "Execute")
        ]}
        for agent, expected in (("cline", ["submit_and_exit"]), ("droid", ["ToolSearch"]), ("goose", [])):
            with self.subTest(agent=agent):
                normalized, names = model_request(request, "chat", agent)
                self.assertEqual([item["function"]["name"] for item in normalized["tools"]], expected)
                self.assertEqual(list(names), expected)
        episode = Episode(load_cases()[0])
        call, _ = oracle_reply(episode, {"ToolSearch": "ToolSearch"})
        self.assertEqual(json.loads(call["arguments"]), {"query": "+benchmark"})
        tool, args = episode.allowed_steps()[0]
        episode.call(tool, args)
        call, _ = oracle_reply(episode, {"submit_and_exit": "submit_and_exit"})
        self.assertEqual(json.loads(json.loads(call["arguments"])["summary"]), episode.policy["expected"])

    def test_live_gateway_uses_only_the_fixed_provider(self):
        model = "glm-5.4"
        chat = ("/chat/v1/chat/completions", "/api/coding/paas/v4/chat/completions", ("reasoning_effort",))
        routes = (
            (*chat, "low", {"reasoning_effort": "max"}),
            (*chat, "max", {"reasoning_effort": "low"}),
            ("/response/v1/responses", "/api/v1/responses", ("reasoning", "effort"), "max", {"reasoning": {"effort": "low"}}),
            ("/anthropic/v1/messages", "/api/anthropic/v1/messages", ("output_config", "effort"), "max",
             {"output_config": {"effort": "low"}, "thinking": {"type": "enabled", "budget_tokens": 1024}}),
        )
        with tempfile.TemporaryDirectory(prefix="ab-test-", dir="/tmp") as root:
            episode = Episode(load_cases()[0])
            for index, (route, target, effort_path, effort, client_params) in enumerate(routes):
                directory = Path(root) / str(index)
                directory.mkdir()
                with self.subTest(route=route, effort=effort), patch("broker.http.client.HTTPSConnection") as transport:
                    upstream = transport.return_value
                    response = upstream.getresponse.return_value
                    response.status = 200
                    response.getheader.return_value = "application/json"
                    response.read1.side_effect = [b'{"ok":true}', b'']
                    with running_broker(directory, episode, "fixture-token", False, os.getuid(), os.getgid(),
                                        model=model, reasoning_effort=effort):
                        connection = UnixHTTPConnection(directory / "broker.sock")
                        try:
                            connection.request("POST", route, body=json.dumps(dict(model=model, **client_params)))
                            self.assertEqual(json.loads(connection.getresponse().read()), {"ok": True})
                        finally:
                            connection.close()
                    transport.assert_called_once_with("zhipu.invalid", timeout=105)
                    method, path, data, headers = upstream.request.call_args.args
                    self.assertEqual((method, path), ("POST", target))
                    payload = json.loads(data)
                    self.assertEqual(payload["model"], model)
                    if "budget_tokens" in client_params.get("thinking", {}):
                        self.assertNotIn("thinking", payload)
                    sent = payload
                    for key in effort_path:
                        sent = sent[key]
                    self.assertEqual(sent, effort)
                    self.assertEqual(headers["Authorization"], "Bearer fixture-token")

    def test_glm53_retry_uses_its_original_endpoint_and_protocol(self):
        for provider, host, route in (("zhipu", "zhipu.invalid", "/api/coding/paas/v4/chat/completions"),
                                      ("dashscope", "dashscope.invalid", "/compatible-mode/v1/chat/completions")):
            with self.subTest(provider=provider), tempfile.TemporaryDirectory(dir="/tmp") as tmp:
                with patch("broker.http.client.HTTPSConnection") as transport:
                    upstream = transport.return_value
                    upstream.getresponse.return_value.status = 200
                    upstream.getresponse.return_value.read1.side_effect = [b'{"choices":[]}', b'']
                    upstream.getresponse.return_value.getheader.return_value = "application/json"
                    with running_broker(Path(tmp), Episode(load_cases()[0]), "fixture-"+provider, False,
                                        os.getuid(), os.getgid(), model="glm-5.3", reasoning_effort="high",
                                        provider=provider):
                        connection = UnixHTTPConnection(Path(tmp) / "broker.sock")
                        try:
                            connection.request("POST", "/chat/v1/chat/completions", body=json.dumps({"model": "glm-5.3"}))
                            self.assertEqual(connection.getresponse().read(), b'{"choices":[]}')
                        finally:
                            connection.close()
                    transport.assert_called_once_with(host, timeout=105)
                    _, actual, body, headers = upstream.request.call_args.args
                    self.assertEqual((actual, headers["Authorization"]), (route, "Bearer fixture-"+provider))
                    payload = json.loads(body)
                    self.assertEqual(payload["reasoning_effort"], "high")
                    self.assertEqual("thinking" in payload, provider == "zhipu")

    def test_provider_errors_survive_the_local_request_budget(self):
        route = "/chat/v1/chat/completions"
        with tempfile.TemporaryDirectory(prefix="ab-test-", dir="/tmp") as root, \
                patch("broker.http.client.HTTPSConnection") as transport:
            directory = Path(root)
            transport.return_value.getresponse.return_value.status = 429
            episode = Episode(load_cases()[0])
            with running_broker(directory, episode, "fixture-token", False, os.getuid(), os.getgid()) as broker:
                connection = UnixHTTPConnection(directory / "broker.sock")
                try:
                    for number in range(1, 20):
                        connection.request("POST", route, body=json.dumps({"model": MODEL}))
                        response = connection.getresponse()
                        self.assertEqual(response.status, 429 if number <= 18 else 400)
                        body = json.loads(response.read())
                        if number == 19:
                            self.assertEqual(body["error"]["code"], "benchmark_model_request_budget_exhausted")
                finally:
                    connection.close()
                self.assertEqual(broker.errors[-1], MODEL_BUDGET_ERROR)
                self.assertEqual(broker.failure_reason, "百炼推理接口 HTTP 429")
                self.assertEqual(transport.call_count, 18)

    def test_benchmark_request_budget_spans_phases_and_starts_fresh_on_the_next_sample(self):
        case = load_dataset()["cases"][0]
        episode = BenchmarkEpisode(case)
        for current, accepted, denied in ((episode, 19, 0), (episode, 17, 1), (BenchmarkEpisode(case), 1, 0)):
            with tempfile.TemporaryDirectory(prefix="ab-test-", dir="/tmp") as root:
                directory = Path(root)
                with running_broker(directory, current, "", True, os.getuid(), os.getgid()) as service:
                    for index in range(accepted + denied):
                        connection = UnixHTTPConnection(directory / "broker.sock")
                        try:
                            connection.request("POST", "/chat/v1/chat/completions", json.dumps({"model": MODEL}))
                            response = connection.getresponse()
                            self.assertEqual(response.status, 200 if index < accepted else 400)
                            body = json.loads(response.read())
                            if index >= accepted:
                                self.assertEqual(body["error"]["code"], "benchmark_model_request_budget_exhausted")
                        finally:
                            connection.close()
                    self.assertEqual(len(service.completions), accepted)
                    self.assertEqual(service.budget_exhausted, bool(denied))
        self.assertEqual(episode.model_requests_forwarded, 36)

    def test_dashscope_routes_use_the_ui_effort_and_discard_client_thinking_overrides(self):
        routes = (
            ("/chat/v1/chat/completions", "/compatible-mode/v1/chat/completions", ("reasoning_effort",), "high", "medium"),
            ("/response/v1/responses", "/compatible-mode/v1/responses", ("reasoning", "effort"), "max", "xhigh"),
            ("/anthropic/v1/messages", "/apps/anthropic/v1/messages", ("output_config", "effort"), "low", "low"),
        )
        scenarios = [(model, route, target, path, effort, effort if model == MODEL else mapped)
                     for model in (MODEL, "qwen3.8-flash") for route, target, path, effort, mapped in routes]
        for model, route, target, effort_path, selected, expected in scenarios:
            with self.subTest(model=model, route=route), tempfile.TemporaryDirectory(prefix="ab-test-", dir="/tmp") as root, \
                    patch("broker.http.client.HTTPSConnection") as transport:
                upstream = transport.return_value
                response = upstream.getresponse.return_value
                response.status = 200
                response.getheader.return_value = "application/json"
                response.read1.side_effect = [b'{"ok":true}', b'']
                episode = Episode(load_cases()[0])
                with running_broker(root, episode, "dash-fixture-token", False, os.getuid(), os.getgid(),
                                    model=model, reasoning_effort=selected):
                    connection = UnixHTTPConnection(Path(root) / "broker.sock")
                    try:
                        connection.request("POST", route, body=json.dumps({
                            "model": model, "enable_thinking": False, "thinking_budget": 64,
                            "thinking": {"type": "enabled", "budget_tokens": 1024},
                        }))
                        self.assertEqual(json.loads(connection.getresponse().read()), {"ok": True})
                    finally:
                        connection.close()
                transport.assert_called_once_with("dashscope.invalid", timeout=105)
                method, path, data, headers = upstream.request.call_args.args
                self.assertEqual((method, path), ("POST", target))
                self.assertEqual(headers["Authorization"], "Bearer dash-fixture-token")
                payload = json.loads(data)
                self.assertEqual(payload["model"], model)
                for field in ("enable_thinking", "thinking_budget", "thinking"):
                    self.assertNotIn(field, payload)
                sent = payload
                for field in effort_path:
                    sent = sent[field]
                self.assertEqual(sent, expected)

    def test_result_extractors_read_final_output(self):
        assistant = {"role": "assistant", "content": [{"type": "text", "text": '{"ok":true}'}]}
        records = {
            "codex-cli": {"type": "item.completed", "item": {"type": "agent_message", "text": '{"ok":true}'}},
            "claude-code": {"type": "result", "result": '{"ok":true}'},
            "opencode": {"type": "text", "part": {"text": '{"ok":true}'}},
            "openclaw": {"payloads": [{"text": '{"ok":true}'}]},
            "pi-coding-agent": {"type": "message_end", "message": assistant},
            "goose": {"messages": [assistant]},
            "crush": {"messages": [{"role": "assistant", "parts": assistant["content"]}]},
            "droid": {"type": "result", "result": '{"ok":true}'},
            "cline": {"type": "run_result", "finishReason": "completed", "text": 'Submission recorded (verified): {"ok":true}'},
        }
        for agent, value in records.items():
            with self.subTest(agent=agent):
                self.assertEqual(json.loads(final_text(agent, json.dumps(value))), {"ok": True})
        self.assertEqual(json.loads(final_text("hermes-agent", 'text\n{"ok":true}\n')), {"ok": True})


if __name__ == "__main__":
    unittest.main()
