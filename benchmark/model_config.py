"""Model and reasoning levels shared by the benchmark and its launcher."""

import os
from pathlib import Path
import re

MODEL = "glm-5.3"
# IDs returned by the Coding Plan chat and Anthropic model catalogs.
GLM_MODELS = (
    "glm-5.4", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx", "glm-5.3-flashx-legal",
    "glm-5.2", "glm-5.1", "glm-5-turbo", "glm-5", "glm-4.7", "glm-4.6", "glm-4.5-air", "glm-4.5",
)
DASHSCOPE_EFFORTS = {
    MODEL: {"low": "low", "high": "high", "max": "max"},
    "qwen4-max": {"low": "low", "high": "high", "max": "xhigh"},
    "deepseek-v4.1-flash-1017": {"low": "low", "high": "high", "max": "max"},
    "qwen3.8-flash": {"low": "low", "high": "medium", "max": "xhigh"},
    # Bailian assigns different thinking budgets to low (8,192) and medium (32,768).
    "MiniMax-M2.5": {"low": "low", "high": "medium", "max": "xhigh"},
    "deepseek-v4-pro-0813": {"low": "low", "high": "high", "max": "max"},
    "qwen3.8-max": {"low": "low", "high": "medium", "max": "xhigh"},
    "qwen3-coder-flash": {"default": "default"},
    "qwen3.8-27b": {"low": "low", "high": "medium", "max": "xhigh"},
    # This model takes a numeric thinking budget rather than a named effort.
    "qwen-plus": {"low": 1024, "high": 8192, "max": 81920},
}
NOWCODING_GPT_MODELS = ("gpt-6.2-sol", "gpt-6.1-terra")
NOWCODING_KEY_NAMES = {
    **dict.fromkeys(NOWCODING_GPT_MODELS, "NOWCODING_GPT_6_2_SOL_API_KEY"),
    "claude-opus-5": "NOWCODING_CLAUDE_OPUS_5_API_KEY",
}
NOWCODING_MODEL_IDS_BY_EFFORT = {
    **{model: {"low": model, "high": model} for model in NOWCODING_GPT_MODELS},
    "claude-opus-5": {"low": "claude-opus-5"},
}
MODELS = GLM_MODELS + tuple(model for model in DASHSCOPE_EFFORTS if model not in GLM_MODELS) + tuple(NOWCODING_KEY_NAMES)
# These public endpoints reject the 65,536-token answer limit used by OpenCode and Crush.
DASHSCOPE_OUTPUT_LIMITS = {"MiniMax-M2.5": 32768, "qwen-plus": 32768}
FLASHX_MODELS = ("glm-5.3-flashx", "glm-5.3-flashx-legal")
LEGACY_EFFORT = "low"
DEFAULT_EFFORT = "max"
REASONING_EFFORTS = ("low", "high", "max")
PROVIDER_DEFAULT_EFFORT = "default"


def model_efforts(model):
    if model in DASHSCOPE_EFFORTS:
        return tuple(DASHSCOPE_EFFORTS[model])
    if model in NOWCODING_MODEL_IDS_BY_EFFORT:
        return tuple(NOWCODING_MODEL_IDS_BY_EFFORT[model])
    if model in ("glm-5.4", "glm-5.3-flash", *FLASHX_MODELS):
        return REASONING_EFFORTS
    if model == "glm-5.2":
        # The API also accepts low and medium as aliases for high.
        return ("high", "max")
    return (PROVIDER_DEFAULT_EFFORT,)


def model_default_effort(model, dataset):
    if model in NOWCODING_MODEL_IDS_BY_EFFORT:
        return "low"
    efforts = model_efforts(model)
    return LEGACY_EFFORT if dataset == "fixtures" and LEGACY_EFFORT in efforts else efforts[-1]


def supports_recorded_effort(model, effort):
    # Runs saved before explicit levels were offered still use the original upstream default.
    return effort in model_efforts(model) or (effort == PROVIDER_DEFAULT_EFFORT and model in NOWCODING_MODEL_IDS_BY_EFFORT)


def model_provider(model, recorded=None):
    if recorded is None:
        if model in NOWCODING_KEY_NAMES:
            return "nowcoding"
        return "dashscope" if model in DASHSCOPE_EFFORTS else "zhipu"
    if ((recorded == "dashscope" and model in DASHSCOPE_EFFORTS) or (recorded == "zhipu" and model in GLM_MODELS)
            or (recorded == "nowcoding" and model in NOWCODING_KEY_NAMES)):
        return recorded
    raise ValueError("记录的模型与渠道不匹配")


def model_key_name(model, provider=None):
    channel = model_provider(model, provider)
    if channel == "nowcoding":
        return NOWCODING_KEY_NAMES[model]
    return "DASHSCOPE_API_KEY" if channel == "dashscope" else "GLM_API_KEY"


def nowcoding_credentials(settings):
    return {model: settings.get(name, "") for model, name in NOWCODING_KEY_NAMES.items()}


def local_setting(name, required=True):
    value = os.environ.get(name, "")
    path = Path(__file__).resolve().parents[1] / ".env"
    if not value and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            field, sep, raw = line.strip().partition("=")
            if sep and field.strip() == name:
                value = raw.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
    if (required and not value) or len(value) > 2047 or any(char.isspace() for char in value):
        raise ValueError(f"请在本仓库的 .env 或进程环境中设置 {name}。")
    return value


def provider_host(provider):
    name = {"zhipu": "GLM_API_HOST", "dashscope": "DASHSCOPE_API_HOST", "nowcoding": "NOWCODING_API_HOST"}[provider]
    host = local_setting(name)
    if len(host) > 253 or not all(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", part)
                                  for part in host.split(".")):
        raise ValueError(f"{name} 须为 HTTPS 服务的主机名，不含协议、端口或路径。")
    return host
