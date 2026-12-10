"""Expose the benchmark's text and function tools to Responses clients using a Chat upstream."""

import json
from time import time
from uuid import uuid4

from sample_diagnostics import REJECTED_TOOL, content_policy_code

# Native Responses rejects MiniMax, Qwen Plus thinking, and tool-result turns for Coder Flash.
CHAT_BACKED_RESPONSES = {"MiniMax-M2.5", "qwen-plus", "qwen3-coder-flash"}


def message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text")
                                         and isinstance(p.get("text"), str) for p in content):
        return "".join(p["text"] for p in content)
    raise ValueError("此测试接口需要文本消息")


class ResponsesAdapter:
    """Conversion state belongs to one isolated episode, including its tool-call histories."""

    def __init__(self):
        self.histories = {}
        self.tool_reasoning = {}
        self.tool_signatures = {}
        self.rejected_calls = {}

    def request(self, payload):
        previous = payload.get("previous_response_id")
        if previous and previous not in self.histories:
            raise ValueError("未找到本样本的上一条模型回复")
        messages = list(self.histories.get(previous, ()))
        items = payload.get("input", [])
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        for item in items:
            kind = item.get("type", "message")
            if kind == "message":
                role = item["role"]
                if role not in ("developer", "system", "assistant", "user"):
                    raise ValueError("未知的消息角色")
                messages.append({"role": "system" if role == "developer" else role, "content": message_text(item["content"])})
            elif kind == "function_call":
                call_id = item["call_id"]
                function = {"name": item["name"], "arguments": item["arguments"]}
                if call_id in self.rejected_calls:
                    call_id, function, _ = self.rejected_calls[call_id]
                if not messages or messages[-1]["role"] != "assistant":
                    messages.append({"role": "assistant", "content": None})
                # A follow-up containing multiple tool calls must form one Chat assistant turn.
                turn = messages[-1] = dict(messages[-1])
                turn["tool_calls"] = [*turn.get("tool_calls", ()), {
                    "id": call_id, "type": "function", "function": function,
                }]
                if call_id in self.tool_signatures:
                    turn["tool_calls"][-1]["extra_content"] = self.tool_signatures[call_id]
                if call_id in self.tool_reasoning:
                    turn["reasoning_content"] = self.tool_reasoning[call_id]
            elif kind == "function_call_output":
                call_id = item["call_id"]
                if call_id in self.rejected_calls:
                    call_id, _, content = self.rejected_calls[call_id]
                else:
                    content = message_text(item["output"])
                messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
            elif kind != "reasoning":
                raise ValueError("此测试接口不支持该输入类型")
        instructions = payload.get("instructions")
        prefix = [{"role": "system", "content": instructions}] if instructions else []
        chat = {"model": payload["model"], "messages": prefix + messages, "stream": True,
                "stream_options": {"include_usage": True}}
        spaces = {}
        functions = []
        for entry in payload.get("tools", ()):
            namespace = entry.get("name") if entry["type"] == "namespace" else None
            for fn in entry["tools"] if namespace else [entry]:
                name = fn["name"]
                if name == REJECTED_TOOL:
                    raise ValueError("模拟工具使用了保留名称")
                if name in spaces:
                    raise ValueError("模拟工具的名称重复")
                spaces[name] = namespace
                functions.append({"type": "function", "function": {
                    k: fn[k] for k in ("name", "description", "parameters", "strict") if k in fn}})
        if functions:
            chat["tools"] = functions
            if payload.get("tool_choice") in ("auto", "none", "required"):
                chat["tool_choice"] = payload["tool_choice"]
        for name in ("temperature", "top_p", "parallel_tool_calls", "enable_thinking", "thinking_budget"):
            if name in payload:
                chat[name] = payload[name]
        if "max_output_tokens" in payload:
            chat["max_tokens"] = payload["max_output_tokens"]
        effort = (payload.get("reasoning") or {}).get("effort")
        if effort is not None:
            chat["reasoning_effort"] = effort
        text_format = (payload.get("text") or {}).get("format") or {}
        if text_format.get("type") == "json_schema":
            chat["response_format"] = {"type": "json_schema", "json_schema": {k: v for k, v in text_format.items() if k != "type"}}
        elif text_format.get("type") == "json_object":
            chat["response_format"] = text_format
        return chat, messages, spaces

    def replies(self, upstream, model, messages, spaces, stream):
        for event in self.events(upstream, model, messages, spaces):
            if stream:
                yield event
            elif event and event["type"] in ("response.completed", "response.incomplete"):
                yield event["response"]

    def events(self, upstream, model, messages, spaces):
        response_id = "resp_" + uuid4().hex
        base = {"id": response_id, "object": "response", "model": model, "created_at": int(time()),
                "status": "in_progress", "output": [], "usage": None, "error": None, "incomplete_details": None}
        yield {"type": "response.created", "response": base}
        message = {"id": "msg_" + uuid4().hex, "type": "message", "role": "assistant", "status": "in_progress", "content": []}
        text_part = {"type": "output_text", "text": "", "annotations": []}
        text_position = {"item_id": message["id"], "output_index": 0, "content_index": 0}
        text_chunks, reasoning, calls, output = [], [], {}, []
        refusal_chunks = []
        finish, usage = None, None
        for line in upstream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            frame = json.loads(data)
            if frame.get("error"):
                if content_policy_code(frame):
                    finish = "content_filter"
                    break
                raise ValueError("模型接口返回了流错误")
            if frame.get("usage"):
                u = frame["usage"]
                usage = {"input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"], "total_tokens": u["total_tokens"]}
                if "completion_tokens_details" in u and u["completion_tokens_details"]:
                    usage["output_tokens_details"] = u["completion_tokens_details"]
                if "prompt_tokens_details" in u and u["prompt_tokens_details"]:
                    usage["input_tokens_details"] = u["prompt_tokens_details"]
            for choice in frame.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if isinstance(delta.get("refusal"), str) and delta["refusal"]:
                    refusal_chunks.append(delta["refusal"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                    yield None  # SSE keepalive while the provider is thinking
                if delta.get("content"):
                    if not text_chunks:
                        yield {"type": "response.output_item.added", "output_index": 0, "item": message}
                        yield {"type": "response.content_part.added", **text_position, "part": text_part}
                    text_chunks.append(delta["content"])
                    yield {"type": "response.output_text.delta", **text_position, "delta": delta["content"]}
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part["index"], {"id": "", "name": "", "arguments": []})
                    signature = ((part.get("extra_content") or {}).get("google") or {}).get("thought_signature")
                    if isinstance(signature, str) and signature:
                        call["extra_content"] = {"google": {"thought_signature": signature}}
                    if part.get("id"):
                        call["id"] = part["id"]
                    fn = part.get("function") or {}
                    call["name"] += fn.get("name") or ""
                    if fn.get("arguments"):
                        call["arguments"].append(fn["arguments"])
        if finish not in ("stop", "tool_calls", "length", "content_filter", "refusal"):
            raise ValueError("模型接口未返回正常的结束标记")
        refused = finish == "refusal" or (finish == "stop" and bool(refusal_chunks))
        incomplete = finish in ("length", "content_filter")
        status = "incomplete" if incomplete else "completed"
        text = "".join(text_chunks)
        if text_chunks:
            part = dict(text_part, text=text)
            item = dict(message, content=[part], status=status)
            output.append(item)
            yield {"type": "response.output_text.done", **text_position, "text": text}
            yield {"type": "response.content_part.done", **text_position, "part": part}
            yield {"type": "response.output_item.done", "output_index": 0, "item": item}
        assistant = {"role": "assistant", "content": text or None}
        if refused:
            refusal = "".join(refusal_chunks)
            index = len(output)
            msg = dict(message, id="msg_" + uuid4().hex)
            pos = {"item_id": msg["id"], "output_index": index, "content_index": 0}
            part = {"type": "refusal", "refusal": refusal}
            yield {"type": "response.output_item.added", "output_index": index, "item": msg}
            yield {"type": "response.content_part.added", **pos, "part": dict(part, refusal="")}
            if refusal:
                yield {"type": "response.refusal.delta", **pos, "delta": refusal}
            yield {"type": "response.refusal.done", **pos, "refusal": refusal}
            yield {"type": "response.content_part.done", **pos, "part": part}
            item = dict(msg, status="completed", content=[part])
            yield {"type": "response.output_item.done", "output_index": index, "item": item}
            output.append(item)
            assistant["refusal"] = refusal
        thought = "".join(reasoning)
        if thought:
            assistant["reasoning_content"] = thought
        # A cut-off tool invocation must never reach the client as a completed action.
        if not incomplete and not refused:
            ids = [call["id"] for call in calls.values()]
            if len(set(ids)) != len(ids) or any(not call["id"] or not call["name"] for call in calls.values()):
                raise ValueError("模型接口返回了无效的工具调用")
            for _, call in sorted(calls.items()):
                index, name, cid, args = len(output), call["name"], call["id"], "".join(call["arguments"])
                function = {"name": name, "arguments": args}
                item = {"type": "function_call", "id": "fc_" + uuid4().hex, "call_id": cid,
                        **function, "status": "completed"}
                if name not in spaces:
                    if finish != "tool_calls":
                        raise ValueError("模型接口没有确认未知工具调用已结束")
                    # Codex can execute built-in tools outside the advertised MCP set. Give it
                    # only an inert, unregistered name. Retain the original call for Chat history.
                    public_id = "rejected_" + uuid4().hex
                    feedback = json.dumps({"error": "unknown_tool", "available_tools": sorted(spaces)})
                    self.rejected_calls[public_id] = (cid, function, feedback)
                    item.update(call_id=public_id, name=REJECTED_TOOL, arguments="{}")
                elif spaces[name]:
                    item["namespace"] = spaces[name]
                position = {"item_id": item["id"], "output_index": index}
                yield {"type": "response.output_item.added", "output_index": index, "item": dict(item, arguments="", status="in_progress")}
                yield {"type": "response.function_call_arguments.delta", **position, "delta": item["arguments"]}
                yield {"type": "response.function_call_arguments.done", **position, "arguments": item["arguments"]}
                yield {"type": "response.output_item.done", "output_index": index, "item": item}
                output.append(item)
                assistant.setdefault("tool_calls", []).append({"id": cid, "type": "function", "function": function})
                if "extra_content" in call:
                    self.tool_signatures[cid] = call["extra_content"]
                    assistant["tool_calls"][-1]["extra_content"] = call["extra_content"]
                if thought:
                    self.tool_reasoning[cid] = thought
        details = {"reason": "max_output_tokens" if finish == "length" else finish} if incomplete else None
        self.histories[response_id] = [*messages, assistant]
        yield {"type": "response." + status, "response": dict(base, status=status, output=output, usage=usage,
                                                              completed_at=int(time()), incomplete_details=details)}
