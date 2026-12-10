"""Serve Anthropic Messages clients when the selected gateway model only offers Chat."""

import json

from responses_adapter import ResponsesAdapter, message_text


class MessagesAdapter(ResponsesAdapter):
    def request(self, payload):
        tools = [{"type": "function", "name": tool["name"], "description": tool.get("description", ""),
                  "parameters": tool["input_schema"]} for tool in payload.get("tools", [])]
        items = []
        for message in payload["messages"]:
            role, content = message["role"], message["content"]
            if isinstance(content, str):
                items.append({"role": role, "content": content})
                continue
            text = []
            turn_start = len(items)
            # Anthropic can put several tool results and a new user message in the same turn.
            for block in content:
                kind = block["type"]
                if kind == "text":
                    text.append(block["text"])
                elif kind == "tool_use" and role == "assistant":
                    items.append({"type": "function_call", "call_id": block["id"], "name": block["name"],
                                  "arguments": json.dumps(block["input"], ensure_ascii=False)})
                elif kind == "tool_result" and role == "user":
                    value = message_text(block.get("content", ""))
                    if block.get("is_error"):
                        value = "Tool error: " + value
                    items.append({"type": "function_call_output", "call_id": block["tool_use_id"], "output": value})
                elif kind not in ("thinking", "redacted_thinking"):
                    raise ValueError("此模型接口只支持文本和测试工具消息")
            if text:
                turn = {"role": role, "content": "".join(text)}
                if role == "assistant":
                    # Chat carries assistant text and its tool calls in a single message.
                    items.insert(turn_start, turn)
                else:
                    items.append(turn)
        request = {"model": payload["model"], "instructions": message_text(payload.get("system", "")),
                   "input": items, "tools": tools, "max_output_tokens": payload["max_tokens"]}
        for key in ("temperature", "top_p"):
            if key in payload:
                request[key] = payload[key]
        chat, history, spaces = super().request(request)
        if payload.get("stop_sequences"):
            chat["stop"] = payload["stop_sequences"]
        return chat, history, spaces

    def replies(self, upstream, model, messages, spaces, stream):
        for event in self.events(upstream, model, messages, spaces):
            if not event or event["type"] not in ("response.completed", "response.incomplete"):
                if stream:
                    yield None
                continue
            response = event["response"]
            blocks = []
            stop = "end_turn"
            for item in response["output"]:
                if item["type"] == "message":
                    for part in item["content"]:
                        if part["type"] == "refusal":
                            stop = "refusal"
                            if part["refusal"]:
                                blocks.append({"type": "text", "text": part["refusal"]})
                        else:
                            blocks.append({"type": "text", "text": part["text"]})
                elif item["type"] == "function_call":
                    arguments = json.loads(item["arguments"])
                    if not isinstance(arguments, dict):
                        raise ValueError("工具参数必须是 JSON 对象")
                    blocks.append({"type": "tool_use", "id": item["call_id"], "name": item["name"], "input": arguments})
                    stop = "tool_use"
            if response["status"] == "incomplete":
                stop = "max_tokens" if response["incomplete_details"]["reason"] == "max_output_tokens" else "refusal"
            usage = {k: v for k, v in (response["usage"] or {}).items() if k in ("input_tokens", "output_tokens")}
            message = {"id": response["id"], "type": "message", "role": "assistant", "model": model, "content": blocks,
                       "stop_reason": stop, "stop_sequence": None, "usage": usage}
            if not stream:
                yield message
                return
            yield {"type": "message_start", "message": dict(message, content=[], stop_reason=None,
                                                            usage=dict(usage, output_tokens=0))}
            for index, block in enumerate(blocks):
                if block["type"] == "tool_use":
                    initial = dict(block, input={})
                    delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"], ensure_ascii=False)}
                else:
                    initial = dict(block, text="")
                    delta = {"type": "text_delta", "text": block["text"]}
                yield {"type": "content_block_start", "index": index, "content_block": initial}
                yield {"type": "content_block_delta", "index": index, "delta": delta}
                yield {"type": "content_block_stop", "index": index}
            yield {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": usage}
            yield {"type": "message_stop"}
