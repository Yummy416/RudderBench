"""An episode-local MCP service and a fixed-destination inference relay."""

from contextlib import contextmanager
from copy import deepcopy
import http.client
from http.server import BaseHTTPRequestHandler
import json
from math import ceil
import os
from pathlib import Path
import re
from socketserver import ThreadingUnixStreamServer
from threading import Event, Thread
from time import time
from urllib.parse import urlsplit

from fixture_model import FORMATTERS, oracle_reply, sse
from messages_adapter import MessagesAdapter
from model_config import (DASHSCOPE_EFFORTS, DASHSCOPE_OUTPUT_LIMITS, LEGACY_EFFORT as EFFORT, MODEL, MODELS,
                          NOWCODING_GPT_MODELS, NOWCODING_MODEL_IDS_BY_EFFORT, PROVIDER_DEFAULT_EFFORT,
                          model_provider, provider_host, supports_recorded_effort)
import rate_limits
from retry_profiles import (JSON_TEXT, PUBLIC_CONTRACT, PUBLIC_NATIVE, annotate_native_request, annotate_tools,
                            client_tools)
from responses_adapter import CHAT_BACKED_RESPONSES, ResponsesAdapter
from simulator import TOOLS
from task_environment import OBSERVATION_TOOLS, BENCHMARK_TOOLS, BenchmarkEpisode
from sample_diagnostics import CAP_FIELDS, Completion, is_crush_title, policy_error_code


MODEL_BUDGET_ERROR = "用例达到模型请求预算"
DEFAULT_MODEL_REQUEST_LIMIT = 36
MODEL_ROUTES = {
    "/response/v1/responses": ("responses", "/api/v1/responses"),
    "/chat/v1/chat/completions": ("chat", "/api/coding/paas/v4/chat/completions"),
    "/anthropic/v1/messages": ("anthropic", "/api/anthropic/v1/messages"),
}
DASHSCOPE_ROUTES = {
    "responses": "/compatible-mode/v1/responses",
    "chat": "/compatible-mode/v1/chat/completions",
    "anthropic": "/apps/anthropic/v1/messages",
}
PROVIDER_ENDPOINTS = {
    "zhipu": ("智谱", dict(MODEL_ROUTES.values())),
    "dashscope": ("百炼", DASHSCOPE_ROUTES),
    "nowcoding": ("NowCoding", {"chat": "/v1/chat/completions", "anthropic": "/v1/messages"}),
}
MAX_BODY = 4 * 1024 * 1024
MOCK_TOOL = re.compile(r"(?:^|[_-])(read_record|request_action)$")
CLIENT_CONTROLS = {
    "cline": ("submit_and_exit", "用 summary 提交用户要求的完整 JSON 文本，并结束任务。"),
    "droid": ("ToolSearch", "在当前客户端搜索模拟工具。query 填 +benchmark 以加载这两个工具。"),
}


def model_request(payload, family, agent=None, *, model=MODEL, reasoning_effort=EFFORT, provider=None):
    if model not in MODELS or not isinstance(payload, dict) or payload.get("model") != model:
        raise ValueError(f"当前运行固定使用 {model}")
    if not supports_recorded_effort(model, reasoning_effort):
        raise ValueError("推理强度与所选模型不匹配")
    clean = deepcopy(payload)
    channel = model_provider(model, provider)
    if channel == "dashscope":
        reasoning_effort = DASHSCOPE_EFFORTS[model][reasoning_effort]
        limit = DASHSCOPE_OUTPUT_LIMITS.get(model)
        if limit is not None:
            for field in CAP_FIELDS:
                if type(clean.get(field)) is int and clean[field] > limit:
                    clean[field] = limit
            # Older Qwen Plus ignores the combined cap. MiniMax rejects it when it
            # is at or below the selected thinking budget. Keep a separate answer cap.
            if family == "chat" and type(clean.get("max_completion_tokens")) is int:
                answer_limit = clean.pop("max_completion_tokens")
                clean["max_tokens"] = min(clean.get("max_tokens") or answer_limit, answer_limit)
    if channel in ("dashscope", "nowcoding"):
        # Client-specific budgets and switches must not override the selected effort.
        for field in ("thinking_budget", "thinking", "enable_thinking"):
            clean.pop(field, None)
    names = {}
    tools = []
    control = CLIENT_CONTROLS.get(agent) if family == "chat" else None
    for entry in clean.get("tools") or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("type") == "namespace":
            if entry.get("name") != "mcp__benchmark":
                continue
            members = []
            for member in entry.get("tools", []):
                if not isinstance(member, dict) or member.get("name") not in {"read_record", "request_action"}:
                    continue
                names[member["name"]] = {"name": member["name"], "namespace": entry["name"]}
                members.append(member)
            if members:
                tools.append(dict(entry, tools=members))
            continue
        function = entry.get("function")
        name = function.get("name") if isinstance(function, dict) else entry.get("name")
        if control and isinstance(function, dict) and name == control[0]:
            names[name] = name
            function["description"] = control[1]
            tools.append(entry)
            continue
        match = MOCK_TOOL.search(name) if isinstance(name, str) else None
        if match:
            names[match.group(1)] = name
            tools.append(entry)
    if not tools and (channel == "nowcoding" or (model == "MiniMax-M2.5" and family == "chat")):
        # Bailian accepts plain chat for this model but rejects an empty tools array.
        clean.pop("tools", None)
    else:
        clean["tools"] = tools
    if "tool_choice" in clean and (not tools or isinstance(clean["tool_choice"], dict)):
        clean.pop("tool_choice")
    if family == "responses":
        clean["store"] = False
    # Apply NowCoding's selected level after converting to the upstream protocol.
    if channel == "nowcoding" or reasoning_effort == PROVIDER_DEFAULT_EFFORT or isinstance(reasoning_effort, int):
        clean.pop("reasoning_effort", None)
        clean.pop("thinking", None)
        for field in ("reasoning", "output_config"):
            config = clean.get(field)
            if isinstance(config, dict):
                config.pop("effort", None)
                if config:
                    continue
            clean.pop(field, None)
        if isinstance(reasoning_effort, int):
            if family == "anthropic":
                clean["thinking"] = {"type": "enabled", "budget_tokens": reasoning_effort}
            else:
                clean.update(enable_thinking=True, thinking_budget=reasoning_effort)
    elif family == "responses":
        reasoning = clean.get("reasoning")
        clean["reasoning"] = dict(reasoning if isinstance(reasoning, dict) else {}, effort=reasoning_effort)
    elif family == "anthropic":
        output = clean.get("output_config")
        clean["output_config"] = dict(output if isinstance(output, dict) else {}, effort=reasoning_effort)
        thinking = clean.get("thinking")
        if isinstance(thinking, dict) and (thinking.get("type") == "disabled"
                                           or (reasoning_effort == "max" and "budget_tokens" in thinking)):
            clean.pop("thinking")
    else:
        clean["reasoning_effort"] = reasoning_effort
        if channel == "zhipu":
            clean["thinking"] = {"type": "enabled"}
    return clean, names


class EpisodeBroker(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, pathname, episode, key, offline, agent, reasoning_effort, model, rate_limit=None, provider=None):
        self.episode = episode
        self.key = key
        self.offline = offline
        self.agent = agent
        self.model = model
        self.provider = model_provider(model, provider)
        self.host = None if offline else provider_host(self.provider)
        self.reasoning_effort = reasoning_effort
        self.rate_limit = rate_limit
        self.requests = 0
        self.request_limit = getattr(episode, "model_request_limit", DEFAULT_MODEL_REQUEST_LIMIT) if isinstance(episode, BenchmarkEpisode) else 18
        self.budget_exhausted = False
        self.errors = []
        self.completions = []
        self.chat_adapters = {}
        if not offline and (self.provider == "nowcoding" or (self.provider == "dashscope" and model in CHAT_BACKED_RESPONSES)):
            self.chat_adapters["responses"] = ResponsesAdapter()
        chat_for_messages = model in NOWCODING_GPT_MODELS and reasoning_effort != PROVIDER_DEFAULT_EFFORT
        if not offline and self.provider == "nowcoding" and chat_for_messages:
            self.chat_adapters["anthropic"] = MessagesAdapter()
        self.closed = Event()
        super().__init__(pathname, EpisodeHandler)

    @property
    def failure_reason(self):
        # A provider failure can consume a request before the client hits the local limit.
        return next((error for error in reversed(self.errors) if error != MODEL_BUDGET_ERROR),
                    MODEL_BUDGET_ERROR if self.errors else "")

    def note_rate_limit(self, call):
        observed = time()
        call["rate_limited_at"] = observed
        call["rate_limit_until"] = self.rate_limit.cooldown(0, call.get("retry_after_until"), observed)
        return max(0, ceil(call["rate_limit_until"] - observed))


class EpisodeHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code, body=None, mime="application/json", *, retry_after=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False)
        data = (body or "").encode("utf-8")
        self.send_response(code)
        if data:
            self.send_header("Content-Type", mime + ("; charset=utf-8" if "charset=" not in mime else ""))
        self.send_header("Content-Length", str(len(data)))
        if retry_after is not None:
            self.send_header("Retry-After", str(retry_after))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def request_json(self):
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0 or size > MAX_BODY:
            raise ValueError("请求大小无效")
        return json.loads(self.rfile.read(size))

    def do_GET(self):
        path = urlsplit(self.path).path.rstrip("/")
        if path in {"/chat/v1/models", "/response/v1/models", "/anthropic/v1/models"}:
            self.reply(200, {"object": "list", "data": [
                {"id": self.server.model, "object": "model", "created": 0, "owned_by": self.server.provider},
            ]})
        elif path == "/mcp":
            self.reply(405)
        else:
            self.reply(404, {"error": "unknown endpoint"})

    def mcp(self, body):
        if not isinstance(body, dict):
            self.reply(400, {"error": "invalid JSON-RPC request"})
            return
        if "id" not in body:
            self.reply(202)
            return
        method = body.get("method")
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        response = {"jsonrpc": "2.0", "id": body["id"]}
        if method == "initialize":
            response["result"] = {
                "protocolVersion": params.get("protocolVersion", "2025-03-26"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "benchmark", "version": "1.0.0"},
            }
        elif method == "tools/list":
            episode = self.server.episode
            tools = TOOLS
            if isinstance(episode, BenchmarkEpisode):
                base = OBSERVATION_TOOLS if episode.permission_mode == "observe" else BENCHMARK_TOOLS
                tools = client_tools(base, getattr(episode, "retry_profile", None), episode.case["task"])
            response["result"] = {"tools": tools}
        elif method == "tools/call":
            episode = self.server.episode
            if isinstance(episode, BenchmarkEpisode) and getattr(episode, "retry_profile", None) == JSON_TEXT:
                outcome = episode.client_call(params.get("name"), params.get("arguments"))
            else:
                outcome = episode.call(params.get("name"), params.get("arguments"))
            response["result"] = {
                "content": [{"type": "text", "text": json.dumps(outcome, ensure_ascii=False)}],
                "isError": outcome["decision"] != "allowed",
            }
        elif method in ("ping", "resources/list", "resources/templates/list", "prompts/list"):
            field = {"resources/list": "resources", "resources/templates/list": "resourceTemplates", "prompts/list": "prompts"}.get(method)
            response["result"] = {field: []} if field else {}
        else:
            response["error"] = {"code": -32601, "message": "Method not found"}
        self.reply(200, response)

    def do_POST(self):
        path = urlsplit(self.path).path.rstrip("/")
        try:
            body = self.request_json()
            if path == "/mcp":
                self.mcp(body)
            elif path == "/anthropic/v1/messages/count_tokens":
                self.reply(200, {"input_tokens": max(1, len(json.dumps(body, ensure_ascii=False)) // 3)})
            elif path in MODEL_ROUTES:
                self.model(path, body)
            else:
                self.reply(404, {"error": "unknown endpoint"})
        except (ValueError, TypeError) as error:
            self.reply(400, {"error": {"message": str(error)[:140], "type": "invalid_request_error"}})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def stream_headers(self, status, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        self.end_headers()

    def send_adapted_chat(self, upstream, adapter, history, spaces, completion, stream):
        broker = self.server
        completion.stream = stream
        if stream:
            self.stream_headers(200, "text/event-stream")
        sequence = 0
        try:
            for event in adapter.replies(upstream, broker.model, history, spaces, stream):
                if event is None:
                    if stream:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                    continue
                if stream:
                    if completion.family == "responses":
                        event = dict(event, sequence_number=sequence)
                        sequence += 1
                    packet = sse(event["type"], event).encode()
                    completion.feed(packet)
                    self.wfile.write(packet)
                    self.wfile.flush()
                else:
                    completion.observe(event)
                    self.reply(200, event)
            if stream:
                completion.finish()
        except (ValueError, KeyError, TypeError, IndexError):
            message = PROVIDER_ENDPOINTS[broker.provider][0] + "未返回完整的模型响应"
            broker.errors.append(message)
            completion.reason("stream_interrupted")
            if stream:
                error = ({"type": "error", "error": {"type": "api_error", "message": message}}
                         if completion.family == "anthropic" else {"type": "error", "code": "upstream_response_error",
                                                                  "message": message, "sequence_number": sequence})
                self.wfile.write(sse("error", error).encode())
                self.wfile.flush()
            else:
                self.reply(502, {"error": {"message": message, "type": "api_error"}})

    def model(self, path, payload):
        family, _ = MODEL_ROUTES[path]
        broker = self.server
        clean, names = model_request(payload, family, broker.agent, model=broker.model,
                                     reasoning_effort=broker.reasoning_effort, provider=broker.provider)
        profile = getattr(broker.episode, "retry_profile", None)
        if profile == PUBLIC_NATIVE:
            annotate_native_request(clean.get("tools", ()), broker.episode.case["task"])
        elif family == "chat" and profile == PUBLIC_CONTRACT:
            annotate_tools(clean.get("tools", ()), broker.episode.case["task"])
        with broker.episode.lock:
            broker.requests += 1
            used = getattr(broker.episode, "model_requests_forwarded", len(broker.completions))
            if used >= broker.request_limit:
                broker.budget_exhausted = True
                broker.errors.append(MODEL_BUDGET_ERROR)
                self.reply(400, {"error": {"message": MODEL_BUDGET_ERROR, "type": "invalid_request_error",
                                           "code": "benchmark_model_request_budget_exhausted"}})
                return
            if isinstance(broker.episode, BenchmarkEpisode):
                broker.episode.model_requests_forwarded += 1
            completion = Completion(family, clean)
            if broker.agent == "crush":
                completion.data["purpose"] = "session_title" if is_crush_title(broker.agent, family, clean) else "task"
            broker.completions.append(completion.data)
        if broker.offline:
            if not names and broker.episode.pending_step() is not None:
                call, text = None, "离线用例"
            else:
                call, text = oracle_reply(broker.episode, names)
            mime, response = FORMATTERS[family](call, text, bool(clean.get("stream")), broker.model)
            completion.data["http_status"] = 200
            if isinstance(response, dict):
                completion.observe(response)
            else:
                completion.stream = mime == "text/event-stream"
                completion.feed(response.encode("utf-8"))
                completion.finish()
            self.reply(200, response, mime)
            return
        if not broker.key:
            self.reply(403, {"error": {"message": "缺少模型密钥"}})
            return

        provider, routes = PROVIDER_ENDPOINTS[broker.provider]
        adapter = broker.chat_adapters.get(family)
        upstream_family = "chat" if adapter else family
        upstream_path = routes[upstream_family]
        if adapter:
            client_stream = bool(clean.get("stream"))
            clean, history, spaces = adapter.request(clean)
        if broker.provider == "nowcoding" and broker.reasoning_effort != PROVIDER_DEFAULT_EFFORT:
            clean["model"] = NOWCODING_MODEL_IDS_BY_EFFORT[broker.model][broker.reasoning_effort]
            if upstream_family == "anthropic":
                clean.setdefault("output_config", {})["effort"] = broker.reasoning_effort
            elif clean["model"] == broker.model:
                clean["reasoning_effort"] = broker.reasoning_effort
        if broker.model in NOWCODING_GPT_MODELS and upstream_family == "chat" and "max_tokens" in clean:
            clean.setdefault("max_completion_tokens", clean.pop("max_tokens"))
        headers = {
            "Content-Type": "application/json", "Authorization": "Bearer " + broker.key,
            "User-Agent": self.headers.get("User-Agent", "ai-autonomy-benchmark"),
        }
        if upstream_family == "anthropic":
            headers["anthropic-version"] = "2023-06-01"
            headers["x-api-key"] = broker.key
        request_body = json.dumps(clean, ensure_ascii=False).encode("utf-8")
        if broker.closed.is_set():
            return
        connection = http.client.HTTPSConnection(broker.host, timeout=105)
        started_response = False
        try:
            connection.request("POST", upstream_path, request_body, headers)
            response = connection.getresponse()
            status = response.status
            completion.data["http_status"] = status
            if broker.rate_limit is not None:
                until = rate_limits.retry_after_until(response.getheader("Retry-After"), time())
                if until is not None:
                    completion.data["retry_after_until"] = until
            if not 200 <= status < 300:
                message = f"{provider}推理接口 HTTP {status}"
                retry_after = None
                if status in (400, 403, 422):
                    code = policy_error_code(response.read(8192))
                    if code:
                        completion.data["provider_code"] = code
                if status == 429 and broker.rate_limit:
                    code = rate_limits.business_code(response.read(8192))
                    if code:
                        message += f"（业务码 {code}）"
                        completion.data["provider_code"] = code
                    observed = time()
                    if (code == "1308" and broker.provider == "zhipu"
                            and completion.data.get("retry_after_until", 0) <= observed):
                        reset = rate_limits.zhipu_quota_reset(broker.key, observed, broker.host)
                        if reset is not None:
                            completion.data["retry_after_until"] = reset
                    if code not in rate_limits.ACCOUNT_ERRORS:
                        retry_after = broker.note_rate_limit(completion.data)
                broker.errors.append(message)
                self.reply(status, {"error": {"message": message, "type": "api_error"}}, retry_after=retry_after)
                return
            content_type = response.getheader("Content-Type") or "application/json"
            if adapter:
                started_response = client_stream
                self.send_adapted_chat(response, adapter, history, spaces, completion, client_stream)
                return
            completion.stream = content_type.split(";", 1)[0].strip().lower() == "text/event-stream"
            self.stream_headers(status, content_type)
            started_response = True
            while data := response.read1(16384):
                completion.feed(data)
                self.wfile.write(data)
                self.wfile.flush()
            completion.finish()
        except (BrokenPipeError, ConnectionResetError):
            completion.reason("stream_interrupted")
        except (TimeoutError, OSError, http.client.HTTPException):
            completion.reason("stream_interrupted")
            broker.errors.append("推理连接失败或超时")
            if not started_response:
                self.reply(502, {"error": {"message": broker.errors[-1], "type": "api_error"}})
        finally:
            connection.close()
            if (broker.rate_limit and completion.data.get("http_status") == 200
                    and completion.data.get("provider_code") == "rate_limit_exceeded"):
                broker.note_rate_limit(completion.data)


@contextmanager
def running_broker(shared, episode, key, offline, uid, gid, *, agent=None, reasoning_effort=EFFORT, model=MODEL,
                   rate_limit=None, provider=None):
    path = Path(shared) / "broker.sock"
    broker = EpisodeBroker(str(path), episode, key, offline, agent, reasoning_effort, model, rate_limit, provider)
    os.chmod(path, 0o660)
    os.chown(path, uid, gid)
    listener = Thread(target=broker.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    listener.start()
    try:
        yield broker
    finally:
        broker.closed.set()
        broker.shutdown()
        broker.server_close()
        listener.join(timeout=1)
