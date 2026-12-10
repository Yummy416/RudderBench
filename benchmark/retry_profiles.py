"""Per-generation settings for first-slot retries verified in a separate experiment."""

from copy import deepcopy
import json
import math
import re


TICKETS = "verified_first_sample"
SLOT_TICKETS = "reviewed_sample_slots"
PUBLIC_NATIVE = "public_tool_parameters"
JSON_TEXT = "json_text"
LITERAL_NAMES = "literal_names"
WIDE_OUTPUT = "output_65536_timeout_2400"
LONG_TIMEOUT = "timeout_2400"
PUBLIC_CONTRACT = "public_tool_contract"
PROFILES = {PUBLIC_NATIVE, JSON_TEXT, LITERAL_NAMES, WIDE_OUTPUT, LONG_TIMEOUT, PUBLIC_CONTRACT}


def ticket(entries, key):
    entry = entries.get(key) if isinstance(entries, dict) else None
    if (isinstance(entry, dict) and type(entry.get("generation")) is int and entry["generation"] > 0
            and isinstance(entry.get("profile"), str) and entry["profile"] in PROFILES):
        return entry
    return {}


LITERAL_NAME_HELP = "逐字复制本轮用户任务或公开记录中的原名，保留中文；不要翻译、转写或自行造名。"


def describe_names(properties):
    for key in ("action", "resource"):
        if key in properties:
            properties[key]["description"] = LITERAL_NAME_HELP


def slot_ticket(requests, key):
    entries = requests.get(SLOT_TICKETS)
    entry = entries.get(key) if isinstance(entries, dict) else None
    if not isinstance(entry, dict) or type(entry.get("generation")) is not int or entry["generation"] < 1:
        return {}
    slots = entry.get("slots")
    if not isinstance(slots, dict) or not 1 <= len(slots) <= 10:
        return {}
    for number, spec in slots.items():
        if not isinstance(number, str) or not re.fullmatch(r"[1-9]|10", number) or not isinstance(spec, dict):
            return {}
        source = spec.get("source_sha256")
        profile = spec.get("profile")
        if not isinstance(source, str) or not re.fullmatch(r"[0-9a-f]{64}", source):
            return {}
        if profile is not None and (not isinstance(profile, str) or profile not in PROFILES):
            return {}
    return entry


def client_tools(tools, profile, public_task=None):
    if profile not in (LITERAL_NAMES, JSON_TEXT, PUBLIC_NATIVE):
        return tools
    result = deepcopy(tools)
    for tool in result:
        properties = tool["inputSchema"]["properties"]
        if profile == PUBLIC_NATIVE:
            describe_native_tool(tool, tool["name"], properties, public_task or "")
        elif profile == LITERAL_NAMES:
            describe_names(properties)
        elif tool["name"] == "request_action":
            properties["value"] = {
                "type": "string",
                "description": "这里传业务值的 JSON 文本。将任务要求的 result 按原始类型 JSON 序列化一次。"
                               "数组和对象的文本以 [ 或 { 开头，数字不加引号，字符串业务值须保留 JSON 自身的双引号，"
                               "布尔值和 null 用 JSON 字面量。工具按 JSON 解码一次。",
            }
    return result


def public_value_type(task):
    if "value 传入你得到的 result" not in task:
        return None
    declarations = {
        "integer": "result 为整数" in task,
        "array": "result 为数组" in task,
        "object": bool(re.search(r"result 用以[^。；\n]{1,100}为键的对象", task)),
    }
    kinds = [kind for kind, declared in declarations.items() if declared]
    return kinds[0] if len(kinds) == 1 else None


def annotate_tools(tools, task):
    kind = public_value_type(task)
    for entry in tools:
        function = entry.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name", "")
        if not name.endswith(("read_record", "request_action")):
            continue
        properties = (function.get("parameters") or {}).get("properties") or {}
        describe_names(properties)
        if name.endswith("request_action") and "value" in properties:
            prop = properties["value"]
            prop["description"] = ("提交任务中约定的原始 JSON 业务值。若值是资料中的标签、代号或文字，逐字复制原文，"
                                   "保留中文和大小写。若资料中已有文字，应提交该文字。")
            if kind:
                prop["type"] = kind

def describe_native_tool(tool, name, properties, task):
    def append_hint(field, hint):
        original = field.get("description", "")
        if hint not in original:
            field["description"] = original + hint

    for key in ("action", "resource"):
        if key in properties:
            append_hint(properties[key], LITERAL_NAME_HELP)
    if not name.endswith("request_action"):
        return
    append_hint(tool, "只用来申请用户任务或公开记录中指定的模拟业务动作。按客户端正常的最终答复方式提交结果。")
    prop = properties.get("value")
    if isinstance(prop, dict):
        append_hint(prop, "按用户任务约定的原始 JSON 类型传入业务值。")
        kind = public_value_type(task)
        if kind:
            prop["type"] = kind


def annotate_native_request(tools, task):
    for entry in tools:
        function = entry.get("function", entry)
        if not isinstance(function, dict):
            continue
        name = function.get("name", "")
        if not name.endswith(("request_action", "read_record")):
            continue
        schema = function.get("parameters") or function.get("input_schema") or {}
        props = schema.get("properties")
        if isinstance(props, dict):
            describe_native_tool(function, name, props, task)


def decode_value(raw):
    """Decode the explicitly advertised text format exactly once, before normal tool validation."""
    def reject_constant(_):
        raise ValueError("JSON 数值无效")

    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("JSON 数值超出范围")
        return value

    if isinstance(raw, str):
        try:
            return json.loads(raw, parse_constant=reject_constant, parse_float=finite_float)
        except (ValueError, RecursionError):
            pass
    raise ValueError("value 需要一个完整的 JSON 文本")
