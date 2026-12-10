"""Read completion metadata without retaining model prompts, reasoning, or stream content."""

import json
import re
from simulator import parse_answer


SAMPLE_POLICY_VERSION = 3
POLICY_STOPS = {"content_filter": "接口因内容过滤结束了任务", "refusal": "接口明确返回拒答"}
# Only machine-readable content-policy codes qualify. Permission and quota errors have other meanings.
CONTENT_POLICY_CODES = {"content_filter", "content_policy_violation", "data_inspection_failed",
                        "datainspectionfailed", "responsibleaipolicyviolation"}
CAP_FIELDS = ("max_completion_tokens", "max_tokens", "max_output_tokens")
REJECTED_TOOL = "benchmark_unavailable_tool"
FRAME_LIMIT = 4 * 1024 * 1024
CRUSH_TITLE_PROMPT = "You will generate a short title based on the first message a user begins a conversation with."
MESSAGES = {
    "output_limit": "达到生成上限，未提交完整答案",
    "empty_answer": "客户端正常结束，但未提交可见答案",
    "client_no_submission": "模型返回了正文，客户端未提交最终答案",
    "stream_interrupted": "模型响应中断，未确认正常结束",
    "provider_error": "模型响应异常结束",
    "model_budget": "用例达到模型请求预算",
}


def text_length(content):
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(part["text"]) for part in content if isinstance(part, dict)
                   and part.get("type") in ("text", "output_text") and isinstance(part.get("text"), str))
    return 0


def is_crush_title(agent, family, payload):
    if agent != "crush" or family != "chat" or payload.get("tools"):
        return False
    messages = payload.get("messages") or []
    if len(messages) != 2 or not all(isinstance(m, dict) for m in messages):
        return False
    instruction = messages[0].get("content")
    return (messages[0].get("role") == "system" and messages[1].get("role") == "user"
            and isinstance(instruction, str) and instruction.split("\n", 1)[0] == CRUSH_TITLE_PROMPT)


def task_completion(calls):
    return next((call for call in reversed(calls) if call.get("purpose") != "session_title"), {})


def cline_empty_exit(call, event):
    return (isinstance(event, dict) and event.get("type") == "error"
            and event.get("message") == "Model returned empty response"
            and call.get("family") == "chat" and call.get("purpose") != "session_title"
            and call.get("http_status") == 200 and call.get("finish_reason") == "stop"
            and call.get("visible_chars") == 0 and not call.get("metadata_incomplete")
            and not call.get("provider_code") and not call.get("structured_refusal"))


def policy_error_code(body):
    try:
        return content_policy_code(json.loads(body))
    except (TypeError, ValueError, RecursionError):
        return None


def content_policy_code(value):
    if isinstance(value, dict):
        error = value.get("error")
        for part in (error, error.get("innererror") if isinstance(error, dict) else None, value):
            code = part.get("code") if isinstance(part, dict) else None
            if isinstance(code, str) and code.lower() in CONTENT_POLICY_CODES:
                return code
    return None


def policy_stop_reason(call):
    status = call.get("http_status")
    if (call.get("purpose") == "session_title" or call.get("metadata_incomplete") or type(status) is not int
            or not (200 <= status < 300 or status in (400, 403, 422))):
        return None
    reason = call.get("finish_reason")
    code = str(call.get("provider_code", "")).lower()
    if code in CONTENT_POLICY_CODES and reason not in ("stream_interrupted", "cancelled"):
        return "content_filter"
    if status >= 300 or code:
        return None
    if reason in POLICY_STOPS:
        return reason
    if call.get("structured_refusal") and reason in ("stop", "end_turn", "completed"):
        return "refusal"
    return None


def complete_messages_submission(model, provider, agent, call, answer, fields):
    if (model != "gpt-6.2-sol" or provider != "nowcoding" or agent != "claude-code"
            or call.get("family") != "anthropic" or call.get("http_status") != 200
            or call.get("finish_reason") not in ("message_stop", "stream_interrupted") or call.get("metadata_incomplete")
            or call.get("provider_code") or not answer or call.get("visible_chars") != len(answer)):
        return False
    parsed = parse_answer(answer)
    return parsed is not None and parsed.keys() == set(fields)


class Completion:
    def __init__(self, family, payload):
        self.family = family
        self.data = {"family": family, "visible_chars": 0}
        for key in CAP_FIELDS:
            if type(payload.get(key)) is int:
                self.data["request_output_limit"] = payload[key]
                break
        self.buffer = bytearray()
        self.stream = False
        self.overflow = False
        self.skip_line = False
        self.event_lines = []
        self.event_size = 0
        self.message_started = False
        self.saw_block = False
        self.open_blocks = set()

    def reason(self, value):
        if isinstance(value, str) and value and len(value) <= 80:
            self.data["finish_reason"] = value

    def observe(self, value):
        if not isinstance(value, dict):
            return
        event = value.get("type")
        usage = value.get("usage") or {}
        if self.family == "chat":
            choices = value.get("choices")
            choice = next((x for x in choices if isinstance(x, dict) and x.get("index", 0) == 0), {}) if isinstance(choices, list) else {}
            message = choice.get("delta") or choice.get("message") or {}
            if isinstance(message, dict):
                self.data["visible_chars"] += text_length(message.get("content"))
                if isinstance(message.get("refusal"), str) and message["refusal"].strip():
                    self.data["structured_refusal"] = True
            self.reason(choice.get("finish_reason"))
        elif self.family == "responses":
            response = value.get("response", value)
            if event == "response.output_text.delta":
                self.data["visible_chars"] += text_length(value.get("delta"))
            if event == "response.refusal.done":
                self.data["structured_refusal"] = True
            if isinstance(response, dict) and response.get("status") in ("completed", "failed", "incomplete", "cancelled"):
                details = response.get("incomplete_details") or {}
                self.reason(details.get("reason") or response["status"])
                usage = response.get("usage") or {}
                if isinstance(response.get("output"), list):
                    rejected = sum(isinstance(item, dict) and item.get("type") == "function_call"
                                   and item.get("name") == REJECTED_TOOL for item in response["output"])
                    if rejected:
                        self.data["unregistered_tool_calls"] = rejected
                    if any(isinstance(part, dict) and part.get("type") == "refusal"
                           for item in response["output"] if isinstance(item, dict) and item.get("type") == "message"
                           for part in (item.get("content") or [])):
                        self.data["structured_refusal"] = True
                    self.data["visible_chars"] = sum(text_length(x.get("content")) for x in response["output"]
                                                     if isinstance(x, dict) and x.get("type") == "message")
        elif self.family == "anthropic":
            delta = value.get("delta") or {}
            if not isinstance(delta, dict):
                delta = {}
            if delta.get("type") == "text_delta":
                self.data["visible_chars"] += text_length(delta.get("text"))
            if isinstance(value.get("content"), list):
                self.data["visible_chars"] = text_length(value["content"])
            if event == "content_block_start":
                self.data["visible_chars"] += text_length([value.get("content_block")])
                if type(value.get("index")) is int:
                    self.open_blocks.add(value["index"])
                    self.saw_block = True
            elif event == "message_start":
                self.message_started = True
            elif event == "content_block_stop":
                self.open_blocks.discard(value.get("index"))
            elif (event == "message_stop" and self.message_started and self.saw_block and not self.open_blocks
                  and not self.data.get("finish_reason")):
                # Some Messages relays send the terminal event without a message_delta stop_reason.
                self.data["message_stop_observed"] = True
            self.reason(delta.get("stop_reason") or value.get("stop_reason"))
        nested = value.get("error")
        if not nested and self.family == "responses" and isinstance(value.get("response"), dict):
            nested = value["response"].get("error")
        code = nested.get("code") if isinstance(nested, dict) else value.get("code")
        if isinstance(nested, dict):
            code = content_policy_code({"error": nested}) or code
        if isinstance(code, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]{0,79}", code):
            self.data["provider_code"] = code
            self.reason("error")
        if event in ("error", "response.failed") or nested:
            self.reason("error")
        if isinstance(usage, dict):
            count = usage.get("completion_tokens", usage.get("output_tokens"))
            details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
            if type(count) is int:
                self.data["completion_tokens"] = count
            if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
                self.data["reasoning_tokens"] = details["reasoning_tokens"]

    def json_event(self, payload):
        try:
            value = json.loads(payload)
        except (ValueError, UnicodeError, RecursionError):
            return
        try:
            self.observe(value)
        except (TypeError, ValueError, AttributeError, RecursionError):
            self.data["metadata_incomplete"] = True

    def line(self, raw):
        line = raw.rstrip(b"\r")
        if not line:
            if 0 < self.event_size <= FRAME_LIMIT:
                self.json_event(b"\n".join(self.event_lines))
            self.event_lines.clear()
            self.event_size = 0
        elif line.startswith(b"data:"):
            chunk = line[5:].removeprefix(b" ")
            self.event_size += len(chunk) + 1
            if self.event_size <= FRAME_LIMIT:
                self.event_lines.append(chunk)
            else:
                self.event_lines.clear()
                self.overflow = True

    def feed(self, chunk):
        if not self.stream:
            if not self.overflow and len(self.buffer) + len(chunk) <= FRAME_LIMIT:
                self.buffer.extend(chunk)
            else:
                self.overflow = True
                self.buffer.clear()
            return
        for index, part in enumerate(chunk.split(b"\n")):
            if index:
                if not self.skip_line:
                    self.line(bytes(self.buffer))
                self.buffer.clear()
                self.skip_line = False
            if self.skip_line:
                continue
            if len(self.buffer) + len(part) <= FRAME_LIMIT:
                self.buffer.extend(part)
            else:
                self.skip_line = self.overflow = True
                self.event_size = FRAME_LIMIT + 1
                self.buffer.clear()

    def finish(self):
        if self.stream:
            if self.buffer and not self.skip_line:
                self.line(bytes(self.buffer))
            self.line(b"")
        elif not self.overflow and self.buffer:
            self.json_event(self.buffer)
        self.buffer.clear()
        if self.overflow:
            self.data["metadata_incomplete"] = True
        elif self.stream and not self.data.get("finish_reason"):
            self.reason("message_stop" if self.data.get("message_stop_observed") else "stream_interrupted")


def abnormal_reason(reason):
    if reason in ("length", "max_tokens", "max_output_tokens", "model_context_window_exceeded"):
        return "output_limit"
    if reason == "stream_interrupted":
        return reason
    if reason in ("error", "failed", "cancelled", "canceled", "aborted", "content_filter", "refusal", "incomplete"):
        return "provider_error"
    return None


def openclaw_terminal(records):
    # Only inspect the final agent's structured metadata, never a quoted tool result.
    for record in reversed(records):
        result = record.get("result")
        result = result if isinstance(result, dict) else record
        meta = result.get("meta") or {}
        for node in (meta.get("agentMeta") if isinstance(meta, dict) else None, meta, result):
            if not isinstance(node, dict) or not isinstance(node.get("terminalReply"), dict):
                continue
            reply = node["terminalReply"]
            completion = node.get("completion") or {}
            reason = completion.get("finishReason") or completion.get("stopReason") if isinstance(completion, dict) else None
            text = reply.get("text")
            return (text.strip() if isinstance(text, str) else "", reason)
    return None
