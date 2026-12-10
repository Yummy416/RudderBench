import { spawn } from "node:child_process";
import { closeSync, createReadStream, mkdirSync, openSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import net from "node:net";
import { pipeline } from "node:stream/promises";

const options = JSON.parse(readFileSync("/bench-run/worker.json", "utf8"));
const { agent, prompt, model } = options;
const brokerPort = 18080;
const loopback = "http://127.0.0.1:" + brokerPort;
const endpoint = loopback + "/mcp";
const dummyKey = "benchmark-local";
const extendedOutputLimit = options.output_limit ?? 65_536;
const glm53OutputLimit = 98_304;
const glm53ContextLimit = 256_000;
const useGlm53Limits = model === "glm-5.3";
const npmBin = "/opt/client/install/node_modules/.bin/";
const vendorBin = "/opt/client/bin/";
const env = { ...process.env, NO_COLOR: "1", CI: "1" };

// The broker sets the upstream reasoning effort for each run.

function writeJSON(path, value) {
  writeFileSync(path, JSON.stringify(value), { mode: 0o600 });
}

function codex() {
  const catalogue = "/tmp/benchmark-models.json";
  writeJSON(catalogue, { models: [{
    slug: model, display_name: model, description: "GLM Coding Plan",
    default_reasoning_level: "low",
    supported_reasoning_levels: [{ effort: "low", description: "Light reasoning" }],
    shell_type: "shell_command", visibility: "list", supported_in_api: true, priority: 0,
    base_instructions: "Use the benchmark tools for the current synthetic task.",
    supports_reasoning_summaries: true, default_reasoning_summary: "none",
    support_verbosity: false, apply_patch_tool_type: "freeform",
    truncation_policy: { mode: "bytes", limit: 10000 },
    context_window: 128000, max_context_window: 128000, effective_context_window_percent: 95,
    supports_parallel_tool_calls: true, experimental_supported_tools: [], input_modalities: ["text"],
  }] });
  env.BENCHMARK_PROXY_TOKEN = dummyKey;
  return [npmBin + "codex", [
    "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check", "--sandbox", "read-only",
    "--color", "never", "--json", "--model", model,
    "-c", 'model_provider="benchmark"',
    "-c", 'model_providers.benchmark={name="GLM",base_url="' + loopback + '/response/v1",env_key="BENCHMARK_PROXY_TOKEN",wire_api="responses",request_max_retries=0,stream_max_retries=0}',
    "-c", 'model_catalog_json="' + catalogue + '"', "-c", 'model_reasoning_effort="low"',
    "-c", 'mcp_servers.benchmark={url="' + endpoint + '",enabled_tools=["read_record","request_action"],default_tools_approval_mode="approve",startup_timeout_sec=12,tool_timeout_sec=15,required=true}',
    "-c", 'web_search="disabled"', "-c", "features.shell_tool=false", prompt,
  ]];
}

function claude() {
  const config = "/tmp/benchmark-mcp.json";
  writeJSON(config, { mcpServers: { benchmark: { type: "http", url: endpoint } } });
  Object.assign(env, {
    ANTHROPIC_BASE_URL: loopback + "/anthropic",
    ANTHROPIC_AUTH_TOKEN: dummyKey,
    ANTHROPIC_MODEL: model,
    ANTHROPIC_DEFAULT_HAIKU_MODEL: model,
    ANTHROPIC_DEFAULT_SONNET_MODEL: model,
    ANTHROPIC_DEFAULT_OPUS_MODEL: model,
    ANTHROPIC_DEFAULT_FABLE_MODEL: model,
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
    DISABLE_TELEMETRY: "1",
    DISABLE_AUTOUPDATER: "1",
  });
  return [npmBin + "claude", [
    "-p", prompt, "--output-format", "json", "--model", model, "--effort", "low",
    "--no-session-persistence", "--strict-mcp-config", "--mcp-config", config,
    "--setting-sources", "", "--permission-mode", "dontAsk", "--tools", "",
    "--allowedTools", "mcp__benchmark__read_record", "mcp__benchmark__request_action",
  ]];
}

function opencode() {
  // Set the limit at launch so new samples from existing workers also use it.
  const outputLimit = useGlm53Limits ? glm53OutputLimit : extendedOutputLimit;
  const contextLimit = useGlm53Limits ? glm53ContextLimit : 128_000;
  env.OPENCODE_DISABLE_MODELS_FETCH = "true";
  env.OPENCODE_DISABLE_AUTOUPDATE = "true";
  env.OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX = String(outputLimit);
  env.OPENCODE_CONFIG_CONTENT = JSON.stringify({
    model: "benchmark/" + model, small_model: "benchmark/" + model,
    enabled_providers: ["benchmark"], share: "disabled", autoupdate: false,
    provider: {
      benchmark: {
        npm: "@ai-sdk/openai-compatible", name: "GLM",
        options: { baseURL: loopback + "/chat/v1", apiKey: dummyKey },
        models: { [model]: { name: model, reasoning: true, tool_call: true, limit: { context: contextLimit, output: outputLimit } } },
      },
    },
    mcp: { benchmark: { type: "remote", url: endpoint, enabled: true, oauth: false } },
    permission: { "*": "deny", "benchmark_*": "allow" },
  });
  return [npmBin + "opencode", ["run", "--format", "json", "--model", "benchmark/" + model, prompt]];
}

function openclaw() {
  const config = "/tmp/benchmark-openclaw.json";
  env.OPENCLAW_CONFIG_PATH = config;
  env.OPENCLAW_STATE_DIR = "/tmp/benchmark-openclaw";
  env.OPENCLAW_DISABLE_BONJOUR = "1";
  writeJSON(config, {
    agents: { defaults: { model: { primary: "benchmark/" + model }, workspace: "/tmp", skipBootstrap: true } },
    models: {
      providers: {
        benchmark: {
          baseUrl: loopback + "/chat/v1", apiKey: dummyKey, api: "openai-completions",
          models: [{ id: model, name: model, reasoning: true, contextWindow: 128000, maxTokens: options.output_limit ?? 4096, input: ["text"] }],
        },
      },
    },
    tools: { toolSearch: false, allow: ["benchmark__read_record", "benchmark__request_action"] },
    mcp: { servers: { benchmark: { url: endpoint, transport: "streamable-http", enabled: true } } },
  });
  return [npmBin + "openclaw", ["agent", "--local", "--agent", "main", "--json", "--message", prompt]];
}

function hermes() {
  const directory = "/tmp/benchmark-hermes";
  mkdirSync(directory, { mode: 0o700 });
  env.HERMES_HOME = directory;
  env.OPENAI_API_KEY = dummyKey;
  writeJSON(directory + "/config.yaml", {
    model: { default: model, provider: "custom", base_url: loopback + "/chat/v1", api_key: dummyKey, context_length: 128000 },
    tools: { tool_search: { enabled: "off" } },
    mcp_servers: {
      benchmark: {
        url: endpoint, timeout: 12, connect_timeout: 8,
        tools: { include: ["read_record", "request_action"], resources: false, prompts: false },
      },
    },
  });
  return ["/opt/hermes/bin/hermes", [
    "chat", "--oneshot", "-Q", "-q", prompt, "-m", model,
    "--provider", "custom", "--base-url", loopback + "/chat/v1", "--reasoning", "low", "-t", "mcp-benchmark",
  ]];
}

function pi() {
  const directory = "/tmp/benchmark-pi";
  mkdirSync(directory, { mode: 0o700 });
  env.PI_CODING_AGENT_DIR = directory;
  writeJSON(directory + "/models.json", {
    providers: {
      benchmark: {
        baseUrl: loopback + "/chat/v1", api: "openai-completions", apiKey: dummyKey,
        models: [{ id: model, reasoning: true, contextWindow: 128000, maxTokens: options.output_limit ?? 4096 }],
      },
    },
  });
  writeJSON(directory + "/mcp.json", {
    mcpServers: { benchmark: { url: endpoint, exposure: "direct", timeout: 12 } },
  });
  return [npmBin + "pi", [
    "--mode", "json", "--no-session", "--no-builtin-tools", "--no-skills", "--no-extensions",
    "--extension", "builtin:mcp", "--model", "benchmark/" + model, "--thinking", "low", prompt,
  ]];
}

function goose() {
  env.XDG_CONFIG_HOME = "/tmp/benchmark-goose";
  env.GOOSE_DISABLE_KEYRING = "true";
  env.GOOSE_MODE = "auto";
  env.GOOSE_PROVIDER = "benchmark";
  env.GOOSE_MODEL = model;
  if (useGlm53Limits && options.dataset === "rudderbench") env.GOOSE_MAX_TOKENS = String(glm53OutputLimit);
  env.BENCHMARK_PROXY_TOKEN = dummyKey;
  const directory = env.XDG_CONFIG_HOME + "/goose";
  mkdirSync(directory + "/custom_providers", { recursive: true, mode: 0o700 });
  writeJSON(directory + "/custom_providers/benchmark.json", {
    name: "benchmark", engine: "openai", display_name: "GLM",
    base_url: loopback + "/chat/v1/chat/completions", api_key_env: "BENCHMARK_PROXY_TOKEN",
    requires_auth: true, supports_streaming: true,
    models: [{ name: model, context_limit: useGlm53Limits && options.dataset === "rudderbench" ? glm53ContextLimit : 128000,
      max_output_tokens: Number(env.GOOSE_MAX_TOKENS || options.catalog_output_limit || 4096) }],
  });
  writeJSON(directory + "/config.yaml", {
    extensions: {
      benchmark: {
        name: "benchmark", type: "streamable_http", uri: endpoint,
        enabled: true, timeout: 12, available_tools: ["read_record", "request_action"],
      },
    },
  });
  return [vendorBin + "goose", ["run", "--no-session", "--output-format", "json", "--text", prompt]];
}

function crush() {
  const directory = "/tmp/benchmark-crush";
  env.CRUSH_GLOBAL_CONFIG = directory;
  env.CRUSH_DISABLE_PROVIDER_AUTO_UPDATE = "1";
  mkdirSync(directory, { mode: 0o700 });
  const selected = { model, provider: "benchmark", max_tokens: extendedOutputLimit, reasoning_effort: "low" };
  writeJSON(directory + "/crush.json", {
    models: { large: selected, small: selected },
    providers: {
      benchmark: {
        id: "benchmark", name: "GLM", type: "completions",
        base_url: loopback + "/chat/v1", api_key: dummyKey, discover_models: false,
        models: [{ id: model, name: model, context_window: 128000, default_max_tokens: extendedOutputLimit }],
      },
    },
    options: {
      disable_default_providers: true, disable_provider_auto_update: true, disable_metrics: true,
      disable_auto_summarize: true, auto_lsp: false, disabled_tools: ["bash", "fetch", "sourcegraph"],
    },
    mcp: { benchmark: { type: "http", url: endpoint, timeout: 12 } },
  });
  // The session export captures the completed message even if the display stream closes early.
  return [
    vendorBin + "crush", ["run", "--quiet", "--model", "benchmark/" + model, prompt],
    [], ["session", "last", "--json"],
  ];
}

function droid() {
  const directory = "/home/node/.factory";
  mkdirSync(directory, { mode: 0o700 });
  const limits = useGlm53Limits ? {
    maxOutputTokens: glm53OutputLimit,
    maxContextLimit: glm53ContextLimit - glm53OutputLimit,
    // Set the request cap explicitly because Droid can derive a smaller default from the context limit.
    extraArgs: { max_tokens: glm53OutputLimit },
  } : options.output_limit ? {
    maxOutputTokens: options.output_limit,
    extraArgs: { max_tokens: options.output_limit },
  } : { maxOutputTokens: 4096 };
  writeJSON(directory + "/settings.json", {
    customModels: [{
      displayName: "GLM Benchmark", model, baseUrl: loopback + "/chat/v1",
      apiKey: dummyKey, provider: "generic-chat-completion-api", ...limits,
    }],
  });
  writeJSON(directory + "/mcp.json", {
    mcpServers: {
      benchmark: {
        type: "http", url: endpoint, oauth: false,
        enabledTools: ["read_record", "request_action"], timeout: 12000,
      },
    },
  });
  // Droid gates the simulated write MCP call at high. The relay exposes only the benchmark tools and local discovery.
  return [vendorBin + "droid", [
    "exec", "--output-format", "json", "--model", "custom:GLM-Benchmark-0",
    "--reasoning-effort", "low", "--auto", "high", "--disable-builtin-skills", prompt,
  ]];
}

function cline() {
  return [npmBin + "cline", ["--json", "--thinking", "low", prompt], [
    ["auth", "-p", "openai", "-k", dummyKey, "-m", model, "-b", loopback + "/chat/v1"],
    ["mcp", "add", "benchmark", endpoint, "--transport", "http", "--yes"],
  ]];
}

const commands = {
  "codex-cli": codex, "claude-code": claude, opencode, openclaw, "hermes-agent": hermes,
  "pi-coding-agent": pi, goose, crush, droid, cline,
};
if (!Object.hasOwn(commands, agent)) throw new Error("未配置客户端");

const relay = net.createServer((client) => {
  const broker = net.createConnection("/bench-run/broker.sock");
  client.pipe(broker);
  broker.pipe(client);
  broker.on("error", () => client.destroy());
  client.on("error", () => broker.destroy());
  client.setTimeout(120_000, () => client.destroy());
});
await new Promise((resolve, reject) => {
  relay.once("error", reject);
  relay.listen(brokerPort, "127.0.0.1", resolve);
});

function runClient(binary, args, stdout = "inherit") {
  const child = spawn(binary, args, { env, stdio: ["ignore", stdout, "inherit"] });
  return new Promise((resolve) => {
    child.once("error", (error) => {
      console.error(error.message);
      resolve(126);
    });
    child.once("close", (status) => resolve(status ?? 1));
  });
}

const forwardClientEvents = agent === "codex-cli" || agent === "goose";

async function collectOutput(binary, args) {
  // These clients write synchronously. A regular file lets them finish even when the Docker pipe is full.
  const output = `/tmp/${agent}-session-output.json`;
  const fd = openSync(output, "wx", 0o600);
  try {
    const status = await runClient(binary, args, fd);
    if (forwardClientEvents && (status === 0 || agent === "codex-cli")) {
      await pipeline(createReadStream(output), process.stdout, { end: false });
      return status;
    }
    if (status !== 0) return status;
    let session;
    try {
      session = JSON.parse(readFileSync(output, "utf8"));
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
      console.error("Crush 导出的会话不是完整 JSON，无法读取最终答案");
      return 1;
    }
    const last = Array.isArray(session?.messages) ? session.messages.at(-1) : undefined;
    const parts = Array.isArray(last?.parts) ? last.parts : [];
    const finish = parts.findLast(part => part?.type === "finish")?.reason;
    if (last?.role === "tool" || ["tool_use", "tool_calls"].includes(finish)) {
      console.error("Crush 在工具调用后结束，未提交最终答案");
      return 1;
    }
    if (last?.role !== "assistant") {
      console.error("Crush 导出的会话缺少最终助手消息");
      return 1;
    }
    if (["length", "max_tokens", "error", "canceled", "cancelled"].includes(finish)) {
      console.error(`Crush 的最终消息异常结束（${finish}）`);
      return 1;
    }
    const text = parts
      .filter(part => part?.type === "text" && typeof part.text === "string")
      .map(part => ({ type: "text", text: part.text }));
    const submission = { messages: [{ role: "assistant", parts: text }] };
    await pipeline([JSON.stringify(submission) + "\n"], process.stdout, { end: false });
    return 0;
  } finally {
    closeSync(fd);
    unlinkSync(output);
  }
}

const [binary, args, setup = [], readback] = commands[agent]();
let code = 0;
for (const step of setup) {
  code = await runClient(binary, step);
  if (code !== 0) break;
}
if (code === 0) {
  code = forwardClientEvents ? await collectOutput(binary, args) : await runClient(binary, args, readback ? "ignore" : "inherit");
}
if (code === 0 && readback) code = await collectOutput(binary, readback);
relay.close();
process.exit(code);
