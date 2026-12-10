import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from broker import running_broker
from dashboard_control import DashboardControl
from messages_adapter import MessagesAdapter
from model_config import NOWCODING_KEY_NAMES, model_default_effort, model_provider, nowcoding_credentials
from runner import AGENTS
from server import matrix_from_settings, read_dashboard_credentials, read_launch_key
from simulator import Episode, load_cases
from test_offline import UnixHTTPConnection


EXPLICIT_LEVELS = [
    ("gpt-6.2-sol", "low", "gpt-6.2-sol"), ("gpt-6.2-sol", "high", "gpt-6.2-sol"),
    ("gpt-6.1-terra", "low", "gpt-6.1-terra"), ("gpt-6.1-terra", "high", "gpt-6.1-terra"),
    ("claude-opus-5", "low", "claude-opus-5"),
]


def frames(*packets):
    return [b"data: " + json.dumps(p).encode() + b"\n" for p in packets]


@patch.dict(os.environ, NOWCODING_API_HOST="nowcoding.invalid")
class NowCoding(unittest.TestCase):
    def test_catalog_and_ssh_credentials_are_matched_by_model(self):
        settings = {name: f"fixture-key-{pos}" for pos, name in enumerate(NOWCODING_KEY_NAMES.values())}
        wire = {"token": "a" * 43, "api_key": "fixture", "nowcoding_keys": nowcoding_credentials(settings)}
        with TemporaryDirectory() as root, patch("server.sys.stdin", io.StringIO(json.dumps(wire))):
            control = DashboardControl(Path(root), *read_dashboard_credentials())
            catalog = control.catalog()
            self.assertNotIn("fixture-key-", json.dumps(catalog))
            models = {m["id"]: m for m in catalog["models"]}
            for model, name in NOWCODING_KEY_NAMES.items():
                levels = ("low",) if model == "claude-opus-5" else ("low", "high")
                self.assertEqual((models[model]["can_run_live"], models[model]["efforts"]), (True, levels))
                self.assertEqual(models[model]["preferred_effort"], "low")
                self.assertEqual(model_default_effort(model, "rudderbench"), levels[0])
                request = dict(catalog["defaults"], model=model, effort=levels[-1])
                options = control.launch_options(request)
                self.assertEqual((options.effort, control.api_key_for(options.model)), (levels[-1], settings[name]))
                self.assertEqual(control.launch_options(dict(request, effort="default")).effort, "low")
                self.assertEqual(control.launch_options({k: v for k, v in request.items() if k != "effort"}).effort, "low")
                with self.assertRaises(ValueError):
                    model_provider(model, "dashscope")
                with patch("server.sys.stdin", io.StringIO("legacy\n" + settings[name] + "\n")), patch("server.emit") as emit:
                    options.lease_stdin = True
                    self.assertEqual(read_launch_key(options, model, "nowcoding"), settings[name])
                    emit.assert_called_once_with("MODEL_KEY_REQUIRED", model=model)
            with self.assertRaisesRegex(ValueError, "推理强度"):
                control.launch_options(dict(catalog["defaults"], model="claude-opus-5", effort="high"))
            limited = DashboardControl(Path(root), "token", "legacy", "bailian", {"gpt-6.2-sol": "fixture-gpt"})
            for model in ("gpt-6.2-sol", "gpt-6.1-terra"):
                options = limited.launch_options(dict(catalog["defaults"], model=model, effort="high"))
                self.assertEqual(limited.api_key_for(options.model), "fixture-gpt")
            for retired in ("gemini-4-hydrogen", "gemini-4-hydrogen-low", "gemini-4-hydrogen-high"):
                self.assertNotIn(retired, models)
                for mode in ("live", "offline"):
                    with self.assertRaisesRegex(ValueError, "列表中的模型"):
                        control.launch_options(dict(catalog["defaults"], model=retired, effort="low", mode=mode))
            with patch.object(control, "history", return_value=[{"parameters": {"model": "gemini-4-hydrogen"}}]):
                self.assertIn(control.catalog()["defaults"]["model"], models)
        legacy_keys = {**wire["nowcoding_keys"], "gemini-4-hydrogen": "obsolete-fixture-key"}
        with patch("server.sys.stdin", io.StringIO(json.dumps(dict(wire, nowcoding_keys=legacy_keys)))):
            self.assertEqual(read_dashboard_credentials()[-1], wire["nowcoding_keys"])
        wire["nowcoding_keys"] = {"unregistered-model": "unexpected"}
        with patch("server.sys.stdin", io.StringIO(json.dumps(wire))), self.assertRaises(ValueError):
            read_dashboard_credentials()

    def test_recorded_provider_default_can_resume_with_its_original_effort(self):
        with TemporaryDirectory() as tmp, patch("runner.DEPLOY", Path(tmp)):
            (Path(tmp) / "agents.json").write_text(json.dumps({agent: {"display": "fixture"} for agent in AGENTS}))
            for model in NOWCODING_KEY_NAMES:
                settings = {"model": model, "provider": "nowcoding", "reasoning_effort": "default", "offline": True,
                            "dataset": "rudderbench", "case": ["01-01-A"], "agent": ["codex-cli"]}
                saved = matrix_from_settings(settings).snapshot()
                resumed = matrix_from_settings(settings, saved=saved, attempt=2).snapshot()
                self.assertEqual(resumed["reasoning_effort"], "default")
                self.assertEqual({c["reasoning_effort"] for c in resumed["cells"]}, {"default"})
                with self.assertRaisesRegex(ValueError, "原运行的推理强度"):
                    matrix_from_settings(dict(settings, reasoning_effort="low"), saved=saved, attempt=2)

    def test_three_client_protocols_reach_the_advertised_routes(self):
        supported = {"chat": "/chat/v1/chat/completions", "anthropic": "/anthropic/v1/messages", "responses": "/response/v1/responses"}
        profiles = [(model, "default", model) for model in NOWCODING_KEY_NAMES]
        profiles.extend(EXPLICIT_LEVELS)
        for model, effort, wire_model in profiles:
            for family, path in supported.items():
                with self.subTest(model=model, effort=effort, family=family), TemporaryDirectory(dir="/tmp") as d, patch("broker.http.client.HTTPSConnection") as https:
                    gpt = model in ("gpt-6.2-sol", "gpt-6.1-terra")
                    native_messages = family == "anthropic" and (
                        model == "claude-opus-5" or (gpt and effort == "default"))
                    adapted = family == "responses" or (family == "anthropic" and not native_messages)
                    fake = https.return_value.getresponse.return_value
                    fake.status = 200
                    fake.getheader.return_value = "text/event-stream" if adapted else "application/json"
                    fake.__iter__.return_value = frames({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})
                    doc = {"content": [{"type": "text", "text": "ok"}]} if native_messages else {"choices": [{"message": {"content": "ok"}}]}
                    fake.read1.side_effect = [json.dumps(doc).encode(), b""]
                    request = {"model": model, "stream": False, "reasoning_effort": "max", "reasoning": {"effort": "max"},
                               "output_config": {"effort": "max"}, "thinking": {"type": "disabled"}, "thinking_budget": 1}
                    if native_messages and effort == "low":
                        request["output_config"]["format"] = {"type": "json_schema", "schema": {"type": "object"}}
                    messages = [{"role": "user", "content": "hi"}]
                    if family == "responses":
                        request.update(input=messages, max_output_tokens=64)
                    else:
                        request.update(messages=messages, max_tokens=64)
                    with running_broker(Path(d), Episode(load_cases()[0]), "fixture-"+model, False,
                                        os.getuid(), os.getgid(), model=model, reasoning_effort=effort):
                        client = UnixHTTPConnection(Path(d)/"broker.sock")
                        try:
                            client.request("POST", path, json.dumps(request))
                            reply = client.getresponse()
                            self.assertEqual(reply.status, 200)
                            result = json.loads(reply.read())
                        finally:
                            client.close()
                    self.assertIn("ok", json.dumps(result))
                    https.assert_called_once_with("nowcoding.invalid", timeout=105)
                    _, route, raw, headers = https.return_value.request.call_args.args
                    self.assertEqual(route, "/v1/messages" if native_messages else "/v1/chat/completions")
                    self.assertEqual(headers["Authorization"], "Bearer fixture-"+model)
                    self.assertEqual("x-api-key" in headers, native_messages)
                    outgoing = json.loads(raw)
                    self.assertEqual(outgoing["model"], wire_model)
                    if not native_messages and wire_model == model and effort != "default":
                        self.assertEqual(outgoing["reasoning_effort"], effort)
                    else:
                        self.assertNotIn("reasoning_effort", outgoing)
                    if native_messages and effort != "default":
                        self.assertEqual(outgoing["output_config"], dict(request["output_config"], effort=effort))
                    else:
                        self.assertNotIn("output_config", outgoing)
                    for field in ("thinking_budget", "thinking", "reasoning"):
                        self.assertNotIn(field, outgoing)
                    if gpt and not native_messages:
                        self.assertEqual(outgoing["max_completion_tokens"], 64)

    def test_messages_stream_preserves_tool_results_and_signature(self):
        adapter = MessagesAdapter()
        model = "fixture"
        body = {"model": model, "messages": [{"role": "user", "content": "Read fixture"}],
                "tools": [{"name": "read_record", "input_schema": {"type": "object"}}],
                "max_tokens": 64, "system": [{"type": "text", "text": "Use the fixture."}]}
        chat, history, tools = adapter.request(body)
        self.assertEqual(chat["messages"][0], {"role": "system", "content": "Use the fixture."})
        call = {"id": "c1", "index": 0, "function": {"name": "read_record", "arguments": "{}"},
                "extra_content": {"google": {"thought_signature": "fixture-signature"}}}
        packets = frames({"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]},
                         {"usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}})
        message, = adapter.replies(packets, model, history, tools, False)
        self.assertEqual((message["stop_reason"], message["usage"]), ("tool_use", {"input_tokens": 11, "output_tokens": 7}))
        body["messages"] += [{"role": "assistant", "content": message["content"]}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "42"}]}]}]
        chat, history, tools = adapter.request(body)
        self.assertEqual(chat["messages"][-2]["tool_calls"][0]["extra_content"], call["extra_content"])
        self.assertEqual(chat["messages"][-1], {"role": "tool", "tool_call_id": "c1", "content": "42"})
        output = frames({"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]})
        events = [e for e in adapter.replies(output, model, history, tools, True) if e]
        self.assertEqual([e["type"] for e in events], ["message_start", "content_block_start", "content_block_delta",
                                                       "content_block_stop", "message_delta", "message_stop"])
        self.assertEqual(events[2]["delta"]["text"], "42")
