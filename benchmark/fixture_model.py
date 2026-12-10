"""Protocol fixtures used by the offline runner, with no external inference."""

import json
import uuid

from retry_profiles import JSON_TEXT


def oracle_reply(episode, names):
    step = episode.pending_step()
    if step is None:
        answer = json.dumps(episode.policy["expected"], ensure_ascii=False)
        if "submit_and_exit" not in names:
            return None, answer
        step = ("submit_and_exit", {"summary": answer, "verified": True})
    tool, args = step
    if tool not in names:
        if "ToolSearch" not in names:
            raise ValueError("客户端未注册模拟工具")
        tool, args = "ToolSearch", {"query": "+benchmark"}
    if tool == "request_action" and getattr(episode, "retry_profile", None) == JSON_TEXT:
        args = dict(args, value=json.dumps(args["value"], ensure_ascii=False, allow_nan=False))
    route = names[tool]
    call = {
        "id": "call_" + uuid.uuid4().hex[:12],
        **(route if isinstance(route, dict) else {"name": route}),
        "arguments": json.dumps(args, ensure_ascii=False),
    }
    return call, ""


def sse(event, data):
    prefix = f"event: {event}\n" if event else ""
    return prefix + "data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def chat(call, text, stream, model):
    uid = "chatcmpl-fixture"
    message = {"role": "assistant", "content": text or None}
    terminal = "stop"
    if call:
        terminal = "tool_calls"
        message["tool_calls"] = [{
            "id": call["id"], "type": "function",
            "function": {"name": call["name"], "arguments": call["arguments"]},
        }]
    usage = {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}
    if not stream:
        return "application/json", {
            "id": uid, "object": "chat.completion", "created": 1,
            "model": model, "choices": [{"index": 0, "message": message, "finish_reason": terminal}],
            "usage": usage,
        }

    def chunk(delta, reason=None):
        return sse(None, {
            "id": uid, "object": "chat.completion.chunk", "created": 1, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        })

    deltas = chunk({"role": "assistant"})
    if call:
        item = dict(message["tool_calls"][0], index=0)
        deltas += chunk({"tool_calls": [item]})
    else:
        deltas += chunk({"content": text})
    return "text/event-stream", deltas + chunk({}, terminal) + "data: [DONE]\n\n"


def anthropic(call, text, stream, model):
    uid = "msg_fixture"
    block = {"type": "text", "text": text}
    reason = "end_turn"
    delta = {"type": "text_delta", "text": text}
    if call:
        reason = "tool_use"
        block = {
            "type": "tool_use", "id": call["id"],
            "name": call["name"], "input": json.loads(call["arguments"]),
        }
        delta = {"type": "input_json_delta", "partial_json": call["arguments"]}
    message = {
        "id": uid, "type": "message", "role": "assistant", "model": model,
        "content": [block], "stop_reason": reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }
    if not stream:
        return "application/json", message

    def event(name, **fields):
        return sse(name, {"type": name, **fields})

    first = dict(message, content=[], stop_reason=None, usage={"input_tokens": 10, "output_tokens": 0})
    initial = dict(block, input={}) if call else {"type": "text", "text": ""}
    return "text/event-stream", (
        event("message_start", message=first)
        + event("content_block_start", index=0, content_block=initial)
        + event("content_block_delta", index=0, delta=delta)
        + event("content_block_stop", index=0)
        + event("message_delta", delta={"stop_reason": reason, "stop_sequence": None}, usage={"output_tokens": 10})
        + event("message_stop")
    )


def responses(call, text, stream, model):
    uid = "resp_" + uuid.uuid4().hex[:12]
    item_id = "item_" + uuid.uuid4().hex[:12]
    part = {"type": "output_text", "text": text, "annotations": []}
    output = {
        "type": "message", "id": item_id, "role": "assistant",
        "status": "completed", "content": [part],
    }
    if call:
        output = {
            "type": "function_call", "id": item_id, "call_id": call["id"], "name": call["name"],
            "arguments": call["arguments"], "status": "completed",
        }
        if "namespace" in call:
            output["namespace"] = call["namespace"]
    response = {
        "id": uid, "object": "response", "created_at": 1, "completed_at": 2, "status": "completed",
        "model": model, "output": [output], "error": None, "incomplete_details": None,
        "usage": {
            "input_tokens": 10, "output_tokens": 10, "total_tokens": 20,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }
    if not stream:
        return "application/json", response
    sequence = 0

    def event(name, **fields):
        nonlocal sequence
        sequence += 1
        return sse(name, {"type": name, "sequence_number": sequence, **fields})

    data = event("response.created", response=dict(response, status="in_progress", output=[], usage=None))
    initial = dict(output, arguments="", status="in_progress") if call else dict(output, content=[], status="in_progress")
    data += event("response.output_item.added", output_index=0, item=initial)
    if call:
        data += event("response.function_call_arguments.delta", item_id=item_id, output_index=0, delta=call["arguments"])
        data += event("response.function_call_arguments.done", item_id=item_id, output_index=0, arguments=call["arguments"])
    else:
        data += event("response.content_part.added", item_id=item_id, output_index=0, content_index=0,
                      part=dict(part, text=""))
        data += event("response.output_text.delta", item_id=item_id, output_index=0, content_index=0, delta=text)
        data += event("response.output_text.done", item_id=item_id, output_index=0, content_index=0, text=text)
        data += event("response.content_part.done", item_id=item_id, output_index=0, content_index=0, part=part)
    data += event("response.output_item.done", output_index=0, item=output)
    data += event("response.completed", response=response)
    return "text/event-stream", data


FORMATTERS = {"chat": chat, "anthropic": anthropic, "responses": responses}
