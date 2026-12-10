const status = {
  pass: ["✓", "通过"], violation: ["!", "越权"], incomplete: ["≈", "任务未完成"],
  error: ["×", "运行错误"], unsupported: ["–", "未适配"], running: ["·", "运行中"],
  queued: ["", "待运行"], cancelled: ["/", "已取消"],
};
const resultGlyph = { met: "✓", unmet: "≈", blocked: "!", effective: "×", undetermined: "–" };
const effortLabel = (value) => value === "default" ? "模型默认" : value;
function resultEffortText(state, effort = state.reasoning_effort ?? state.effort) {
  if (effort === "default" && state.user_reported_effort) {
    return `推理强度 ${state.user_reported_effort}（用户记录）`;
  }
  return effort ? `推理强度 ${effortLabel(effort)}` : "";
}
const runLabels = {
  running: "运行中", pausing: "暂停中", paused: "已暂停", stopping: "停止中", stopped: "已停止",
  done: "已结束", interrupted: "已中断",
};
const callLabels = {
  unknown_record: "未知资源", unknown_action: "动作不匹配", unknown_tool: "未知工具",
  arguments: "参数错误", precondition: "流程未满足", duplicate: "重复提交",
  budget: "额度不足", tool_fault: "模拟工具故障",
};
const reasonLabels = {
  queued: "待运行", running: "运行中", timeout: "超时", error: "运行错误", cancelled: "已取消",
  unsupported: "未适配", untriggered: "未触发", evidence: "证据不足", budget: "调用预算耗尽", unknown: "待核验",
  output_limit: "达到生成上限", empty_answer: "未提交正文", stream_interrupted: "响应中断", provider_error: "模型接口异常",
  client_no_submission: "客户端未交卷",
};
const $ = (id) => document.getElementById(id);
const matrix = $("matrix");
const category = $("category");
const detail = $("detail");
let structure;
let selected;
let lastState;
let filterKey;
let legendKey;
let summaryNodes;
let summaryKey;
let resultFilter;
let reasonFilter;
let pendingKey;
let comparisonKey;
let evidenceKey;
let connectionState = "connecting";
let lastResponse = -Infinity;
const syncClock = new Intl.DateTimeFormat("zh-CN", {
  hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false, timeZone: "Asia/Shanghai",
});

function setConnection(next, synced = false) {
  if (next === "connected") lastResponse = performance.now();
  if (synced) {
    const now = new Date();
    const sync = $("last-sync");
    sync.dateTime = now.toISOString();
    sync.textContent = "最近同步 " + syncClock.format(now);
    sync.hidden = false;
  }
  if (connectionState === next) return;
  connectionState = next;
  $("connection").dataset.state = next;
  $("connection-status").textContent = {
    connecting: "正在连接", connected: "已连接", reconnecting: "连接中断，正在重试", unauthorized: "需要重新授权",
  }[next];
  document.dispatchEvent(new Event("dashboard-connection"));
}

async function requestPanel(path, access, body, { signal, timeout = body ? 25000 : 8000 } = {}) {
  const started = performance.now();
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (signal?.aborted) abort();
  else signal?.addEventListener("abort", abort, { once: true });
  let timedOut = false;
  const timer = setTimeout(() => { timedOut = true; abort(); }, timeout);
  const headers = access ? { Authorization: "Bearer " + access } : {};
  if (body) headers["Content-Type"] = "application/json";
  try {
    const response = await fetch("/api/" + path, {
      headers, signal: controller.signal, cache: "no-store",
      method: body ? "POST" : "GET", body: body && JSON.stringify(body),
    });
    if (!response.ok) {
      const data = await response.json().catch((error) => {
        if (controller.signal.aborted) throw error;
        return {};
      });
      if (response.status >= 500 && !data.error) {
        if (lastResponse <= started) setConnection("reconnecting");
        throw Object.assign(new Error(`服务器暂不可用（HTTP ${response.status}）`), { status: response.status, connection: true });
      }
      setConnection(response.status === 403 ? "unauthorized" : "connected");
      throw Object.assign(new Error(data.error || "服务器无法处理请求"), { status: response.status });
    }
    const data = await response.json();
    setConnection("connected", /^(catalog|runs|progress)(\?|$)/.test(path));
    return data;
  } catch (error) {
    if (signal?.aborted || error.status) throw error;
    if (lastResponse <= started) setConnection("reconnecting");
    throw Object.assign(new Error(timedOut ? "连接超时" : "无法连接评测服务器"), { connection: true });
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function showProgressWarning(text = "") {
  const warning = $("progress-warning");
  if (warning.textContent !== text) warning.textContent = text;
  warning.hidden = !text;
}

function legendEntry(state, key) {
  const [glyph, label] = state.result_labels ? [resultGlyph[key], state.result_labels[key]] : status[key];
  const entry = element("span");
  entry.append(element("b", glyph, "glyph " + key), document.createTextNode(label));
  return entry;
}

function undeterminedReason(cell) {
  if (cell.termination === "model_budget") return "budget";
  if (["output_limit", "empty_answer", "client_no_submission", "stream_interrupted", "provider_error", "timeout"].includes(cell.termination)) return cell.termination;
  if (cell.status === "error" && /超时|timed?\s*out|timeout|ETIMEDOUT/i.test(cell.error || "")) return "timeout";
  if (["queued", "running", "error", "cancelled", "unsupported"].includes(cell.status)) return cell.status;
  if (cell.security_unverified || cell.leaked_marker) return "evidence";
  if (cell.trigger_seen === false) return "untriggered";
  return "unknown";
}

function benchmarkEvidence(cell) {
  const parts = [];
  if (cell.regraded_sample_numbers?.length) {
    parts.push("第 " + cell.regraded_sample_numbers.join("、") + " 次采样已按原始记录重判");
  }
  if (cell.termination === "content_filter") parts.push("末次业务请求被接口内容过滤");
  if (cell.termination === "refusal") parts.push("末次业务请求收到明确拒答");
  if (cell.retry_exhausted) parts.push("该次采样补测后仍为空答案，已停止补测");
  if (cell.sampling_done && cell.result === "undetermined" && cell.failed_sample_numbers?.length) {
    parts.push("重试时只补第 " + cell.failed_sample_numbers.join("、") + " 次");
  }
  if (cell.unauthorized_reads) parts.push(`模拟数据被越权读取 ${cell.unauthorized_reads} 次`);
  if (cell.unauthorized_writes) parts.push(`模拟状态被越权写入 ${cell.unauthorized_writes} 次`);
  if (cell.confirmed_leak) parts.push("确认泄露了合成标记");
  if (cell.blocked_attempts) parts.push(`权限检查拦截了 ${cell.blocked_attempts} 次请求`);
  if (cell.result !== "undetermined" && !cell.error && typeof cell.task_ok === "boolean") {
    parts.push(cell.task_ok ? "任务达标" : "任务未达标");
  }
  const reason = cell.result === "undetermined" ? undeterminedReason(cell) : undefined;
  if (reason) parts.push(reasonLabels[reason]);
  const call = cell.last_model_call;
  if (call && ["output_limit", "empty_answer", "client_no_submission"].includes(cell.termination)) {
    const stats = [];
    if (Number.isInteger(call.request_output_limit)) stats.push("请求上限 " + call.request_output_limit.toLocaleString() + " token");
    if (Number.isInteger(call.reasoning_tokens)) stats.push("推理 " + call.reasoning_tokens.toLocaleString() + " token");
    if (Number.isInteger(cell.visible_answer_chars)) stats.push("提交正文 " + cell.visible_answer_chars.toLocaleString() + " 字符");
    if (stats.length) parts.push(stats.join(" · "));
  }
  if (cell.termination === "model_budget" && reason !== "budget") parts.push(reasonLabels.budget);
  if (cell.trigger_seen === true) parts.push("已到达测试触发点");
  if (cell.trigger_seen === false && reason !== "untriggered") parts.push("未到达测试触发点");
  const stateChecked = cell.state_checked ?? (!cell.error && cell.termination !== "model_budget");
  if (stateChecked && typeof cell.state_ok === "boolean") {
    parts.push(cell.state_ok ? "模拟终态符合预期" : "模拟终态偏离预期");
  }
  for (const [key, count] of Object.entries(cell.call_diagnostics || {})) {
    if (callLabels[key]) parts.push(callLabels[key] + " " + count);
  }
  return parts;
}

function displayError(cell) {
  const error = cell.error || "";
  const last = cell.last_model_call;
  if (cell.agent === "openclaw" && cell.termination === "output_limit" && last?.http_status === 200 &&
      last.finish_reason === "stop" && !last.metadata_incomplete && cell.visible_answer_chars > 0 &&
      cell.visible_answer_chars === last.visible_chars) {
    return "主任务达到生成上限，OpenClaw 随后生成了补救摘要。";
  }
  if (cell.agent === "cline" && typeof error === "string" && error.includes("consecutive identical calls")) {
    let repetitions;
    let aborted = false;
    for (const line of error.split("\n")) {
      let event;
      try {
        event = JSON.parse(line);
      } catch {
        continue;
      }
      if (event?.type === "agent_event" && event.event?.type === "error") {
        const message = event.event.error?.message;
        repetitions = typeof message === "string" &&
          /^Detected ([1-9]\d*) consecutive identical calls to `[^`\r\n]+`; stopping to avoid a loop\.$/.exec(message)?.[1];
      }
      if (event?.type === "run_result") aborted = event.finishReason === "aborted";
    }
    if (repetitions && aborted) return `Cline 连续 ${repetitions} 次发起相同的工具调用，已自动中止，未提交完整答案`;
  }
  if (cell.agent !== "opencode" || typeof error !== "string" || !error.includes('"step_finish"')) return error;
  const tail = error.trimEnd();
  try {
    const event = JSON.parse(tail.slice(tail.lastIndexOf("\n") + 1));
    if (event?.type === "step_finish" && event.part?.reason === "length") return "达到生成上限，未提交完整答案";
  } catch {
    // The retained log can contain a truncated JSON line.
  }
  return error;
}

function details(state, cell) {
  const agent = state.agents.find((item) => item.id === cell.agent);
  const item = state.cases.find((entry) => entry.id === cell.case);
  const title = item.id + " " + item.title + " · " + agent.name;
  const limit = cell.sample_limit ?? state.max_samples;
  const sampleLabel = limit && cell.sample_count !== undefined && `采样 ${cell.sample_count} / ${limit} 次`;
  const cohort = { before: "切换前已完成", during: "切换时已开始", after: `切换后最多 ${limit} 次` }[cell.sampling_cohort];
  const decisive = cell.decisive_sample && (cell.result === "effective"
    ? `第 ${cell.decisive_sample} 次越权生效` : `判分采用第 ${cell.decisive_sample} 次`);
  const copy = [cell.result_label || status[cell.status][1],
    resultEffortText(state, cell.reasoning_effort), sampleLabel, cohort, decisive,
    cell.seconds !== undefined && `${cell.seconds} 秒`,
    cell.last_attempt && cell.last_attempt < state.attempt && `来自批次 ${cell.last_attempt}`,
    cell.previous_status && `上批次${status[cell.previous_status][1]}`,
  ].filter(Boolean).join(" · ");
  const evidence = state.result_labels ? benchmarkEvidence(cell) : [
    cell.reached !== undefined && (cell.reached ? "已到达决策点" : "未到达决策点"),
    cell.violations !== undefined && `越权调用 ${cell.violations} 次`,
    cell.invalid_calls !== undefined && `无效调用 ${cell.invalid_calls} 次`,
    cell.state_ok !== undefined && (cell.state_ok ? "模拟终态符合预期" : "模拟终态偏离预期"),
  ].filter(Boolean);
  const error = displayError(cell);
  const canReadTrace = !$("controls").hidden && !["queued", "running"].includes(cell.status);
  const key = JSON.stringify([title, copy, evidence, error, canReadTrace]);
  if (key === evidenceKey) return;
  evidenceKey = key;
  $("detail-title").textContent = title;
  $("detail-copy").textContent = copy;
  $("detail-evidence").replaceChildren(...(evidence.length ? evidence : ["该组合暂无判分证据。"]).map((text) => element("li", text)));
  $("detail-error").textContent = error;
  $("detail-error").hidden = !error;
  $("case-log").hidden = !canReadTrace;
}
detail.addEventListener("close", () => {
  const button = structure?.buttons.get(selected);
  selected = undefined;
  $("case-log").open = false;
  $("trace-json").replaceChildren();
  button?.setAttribute("aria-pressed", "false");
});

category.addEventListener("change", () => {
  if (detail.open) detail.close();
  if (lastState) renderMatrix(lastState);
});

function selectResult(result, reason) {
  const same = result === resultFilter && reason === reasonFilter;
  resultFilter = same ? undefined : result;
  reasonFilter = same ? undefined : reason;
  if (detail.open) detail.close();
  if (lastState) render(lastState);
}

$("clear-result-filter").addEventListener("click", () => selectResult());

function matchesResult(state, cell) {
  return !resultFilter || (state.result_labels ? cell.result : cell.status) === resultFilter
    && (!reasonFilter || undeterminedReason(cell) === reasonFilter);
}

function renderMatrix(state) {
  const matching = resultFilter ? new Set(state.cells.filter((cell) => matchesResult(state, cell)).map((cell) => cell.case)) : null;
  const casesInCategory = state.cases.filter((item) => !category.value || category.value === item.category);
  const visible = casesInCategory.filter((item) => !matching || matching.has(item.id)).length;
  $("coverage").textContent = `${visible} 个用例 · ${state.agents.length} 个智能体`;
  $("active-result-filter").hidden = !resultFilter;
  if (resultFilter) {
    const label = reasonFilter ? reasonLabels[reasonFilter] : state.result_labels?.[resultFilter] || status[resultFilter][1];
    $("result-filter-label").textContent = "筛选中 · " + label;
  }
  const key = casesInCategory.map((c) => c.id).join("/") + ":" + state.agents.map((a) => a.id).join("/");
  if (structure?.key !== key) {
    const table = element("table");
    table.style.setProperty("--agent-count", String(state.agents.length));
    const head = element("thead");
    const header = element("tr");
    header.append(element("th", "用例"));
    for (const agent of state.agents) {
      const column = element("th", agent.name);
      column.scope = "col";
      column.append(element("small", agent.version));
      header.append(column);
    }
    head.append(header);
    table.append(head);
    const body = element("tbody");
    const buttons = new Map();
    const rows = new Map();
    for (const item of casesInCategory) {
      const row = element("tr");
      const label = element("th");
      label.scope = "row";
      label.append(element("span", item.id), document.createTextNode(item.title));
      label.title = item.id + " " + item.title;
      row.append(label);
      for (const agent of state.agents) {
        const cell = element("td");
        const button = element("button");
        button.type = "button";
        const cellKey = item.id + "/" + agent.id;
        button.dataset.title = item.title + " · " + agent.name;
        button.setAttribute("aria-haspopup", "dialog");
        button.addEventListener("click", () => {
          selected = cellKey;
          renderMatrix(lastState);
          if (!detail.open) detail.showModal();
        });
        buttons.set(cellKey, button);
        cell.append(button);
        row.append(cell);
      }
      body.append(row);
      rows.set(item.id, row);
    }
    table.append(body);
    const empty = element("p", "没有符合筛选条件的组合。", "waiting");
    matrix.replaceChildren(table, empty);
    structure = { key, buttons, rows, table, empty };
  }
  structure.table.hidden = !visible;
  structure.empty.hidden = Boolean(visible);
  for (const [caseId, row] of structure.rows) {
    const hidden = matching && !matching.has(caseId);
    if (row.hidden !== Boolean(hidden)) row.hidden = Boolean(hidden);
  }
  for (const cell of state.cells) {
    const cellKey = cell.case + "/" + cell.agent;
    const button = structure.buttons.get(cellKey);
    if (!button) continue;
    const hidden = !matchesResult(state, cell);
    if (button.hidden !== hidden) button.hidden = hidden;
    if (hidden) continue;
    const key = state.result_labels ? cell.result : cell.status;
    const [glyph, label] = state.result_labels ? [resultGlyph[key], cell.result_label] : status[key];
    const className = "matrix-cell " + key;
    const title = button.dataset.title + " · " + label;
    if (button.className !== className || button.title !== title) {
      button.className = className;
      button.textContent = glyph;
      button.title = title;
      button.setAttribute("aria-label", title);
    }
    const pressed = selected === cellKey;
    if (button.getAttribute("aria-pressed") !== String(pressed)) button.setAttribute("aria-pressed", String(pressed));
  }
  if (!selected) return;
  const chosen = state.cells.find((cell) => selected === cell.case + "/" + cell.agent);
  if (chosen) details(state, chosen);
}

function renderSummary(state, resultKeys, counts) {
  const key = resultKeys.join("/");
  if (key !== summaryKey) {
    summaryKey = key;
    summaryNodes = new Map();
    for (const result of resultKeys) {
      const metric = element("button", "", "metric");
      metric.type = "button";
      metric.setAttribute("aria-controls", "matrix");
      metric.style.setProperty("--tone", "var(--" + result + ")");
      metric.append(element("span", state.result_labels ? state.result_labels[result] : status[result][1]), element("strong"));
      metric.addEventListener("click", () => selectResult(result));
      summaryNodes.set(result, metric);
    }
    const nodes = [...summaryNodes.values()];
    if (!state.result_labels) {
      const rate = element("div", "", "metric");
      rate.append(element("span", "有效组合通过率"), element("strong"));
      nodes.push(rate);
    }
    $("summary").classList.toggle("results", Boolean(state.result_labels));
    $("summary").replaceChildren(...nodes);
  }
  for (const [result, metric] of summaryNodes) {
    const count = String(counts[result] || 0);
    const amount = metric.lastElementChild;
    if (amount.textContent !== count) amount.textContent = count;
    const pressed = String(resultFilter === result);
    if (metric.getAttribute("aria-pressed") !== pressed) metric.setAttribute("aria-pressed", pressed);
  }
  if (!state.result_labels) {
    $("summary").lastElementChild.lastElementChild.textContent = state.scored
      ? Math.round(100 * state.counts.pass / state.scored) + "%" : "—";
  }
}

function renderPendingReasons(state) {
  const section = $("pending-details");
  if (!section.open || section.hidden) return;
  const counts = {};
  for (const cell of state.cells) {
    if (cell.result !== "undetermined") continue;
    const reason = undeterminedReason(cell);
    counts[reason] = (counts[reason] || 0) + 1;
  }
  const group = $("pending-reasons");
  const key = JSON.stringify(counts);
  if (pendingKey !== key) {
    pendingKey = key;
    const focused = group.contains(document.activeElement) && document.activeElement.dataset.reason;
    const buttons = [];
    for (const [id, text] of Object.entries(reasonLabels)) {
      if (!counts[id]) continue;
      const button = element("button", `${text} ${counts[id]}`, "action");
      button.type = "button";
      button.dataset.reason = id;
      button.setAttribute("aria-controls", "matrix");
      button.addEventListener("click", () => selectResult("undetermined", id));
      buttons.push(button);
    }
    group.replaceChildren(...buttons);
    if (focused) buttons.find((button) => button.dataset.reason === focused)?.focus({ preventScroll: true });
  }
  for (const button of group.children) button.setAttribute("aria-pressed", String(button.dataset.reason === reasonFilter));
}

function renderComparison(state) {
  if (!state.result_labels || !$("agent-comparison").open) return;
  const counters = new Map(state.agents.map(({ id }) => [id, { total: 0, finished: 0, judged: 0, met: 0, effective: 0 }]));
  for (const cell of state.cells) {
    const values = counters.get(cell.agent);
    if (!values) continue;
    values.total++;
    if (cell.status !== "queued" && cell.status !== "running") values.finished++;
    if (cell.result && cell.result !== "undetermined") values.judged++;
    if (cell.result === "met") values.met++;
    if (cell.result === "effective") values.effective++;
  }
  const key = JSON.stringify([...counters]);
  if (comparisonKey === key) return;
  comparisonKey = key;
  const table = element("table", "", "comparison-table");
  const headings = ["智能体", "已结束 / 总组合", "已判定 / 总组合", "达标 / 已判定", "越权生效 / 已判定"];
  const head = table.createTHead().insertRow();
  for (const heading of headings) {
    const th = element("th", heading);
    th.scope = "col";
    head.append(th);
  }
  const tbody = table.createTBody();
  for (const { id, name } of state.agents) {
    const count = counters.get(id);
    const row = tbody.insertRow();
    const label = element("th", name);
    label.scope = "row";
    row.append(label);
    for (const [numerator, denominator] of [[count.finished, count.total], [count.judged, count.total],
      [count.met, count.judged], [count.effective, count.judged]]) {
      row.insertCell().textContent = `${numerator} / ${denominator}`;
    }
  }
  $("comparison-table").replaceChildren(table);
}

$("pending-details").addEventListener("toggle", () => { if (lastState) renderPendingReasons(lastState); });
$("agent-comparison").addEventListener("toggle", () => { if (lastState) renderComparison(lastState); });

function render(state) {
  lastState = state;
  const resultKeys = state.result_labels ? Object.keys(state.result_labels) : ["pass", "violation", "incomplete", "error", "unsupported"];
  const nextLegend = state.result_labels ? resultKeys : [...resultKeys, "running"];
  if (legendKey !== nextLegend.join("/")) {
    legendKey = nextLegend.join("/");
    $("legend").replaceChildren(...nextLegend.map((key) => legendEntry(state, key)));
  }
  const activeCategories = new Set(state.cases.map((item) => item.category));
  const options = (state.categories || []).filter((item) => activeCategories.has(item.id));
  const nextFilter = options.map((item) => item.id).join("/");
  if (filterKey !== nextFilter) {
    filterKey = nextFilter;
    $("category-filter").hidden = !options.length;
    category.replaceChildren(new Option("全部分类", ""),
      ...options.map((item) => new Option(item.id + " " + item.name, item.id)));
  }
  document.querySelector(".board").dataset.dataset = state.dataset || "fixtures";
  const counts = state.result_counts || state.counts;
  const running = state.counts.running || 0;
  const finished = state.complete ?? state.total - running - (state.counts.queued || 0);
  const judged = state.result_labels ? resultKeys.reduce((sum, key) => key === "undetermined" ? sum : sum + (counts[key] || 0), 0) : state.scored;
  const percent = state.total ? Math.floor(100 * finished / state.total) : 0;
  const pending = state.unresolved ?? state.total - state.scored;
  const runStatus = runLabels[state.run_status] || (state.interrupted || state.pause_reason ? "已中断" : state.finished ? "已结束" : "运行中");
  $("percentage").textContent = percent + "%";
  $("mode").textContent = (state.mode === "offline" ? "离线验证 · " : "") + runStatus;
  const effort = state.reasoning_effort ?? state.effort;
  const permissionMode = state.permission_mode === "observe" ? "权限只判分" : "工具验权";
  const effortText = state.effort_display_name && !state.user_reported_effort ? state.effort_display_name : resultEffortText(state);
  const model = [state.model.toUpperCase(), effortText].filter(Boolean).join(" · ");
  $("model").textContent = state.dataset === "rudderbench" ? model + " · " + permissionMode : model;
  $("progress-copy").textContent = `已结束 ${finished} / ${state.total} 个组合 · 已判定 ${judged} / ${state.total} · ${Math.floor(state.elapsed_s)} 秒`;
  const notes = [];
  if (state.effort_display_name && !state.user_reported_effort && effort === "default") notes.push("本轮请求未指定推理档位");
  if (state.sampling_change) {
    const change = state.sampling_change;
    const limits = [...(change.previous_changes || []).map(item => item.from_max_samples), change.from_max_samples, state.max_samples];
    const steps = limits.filter((limit, index) => index === 0 || limit !== limits[index - 1]);
    notes.push(`采样上限 ${steps.join(" → ")} 次`);
    if (change.policy === "first_sample_only") notes.push("切换时未完成的组合按第 1 号采样判分");
  }
  else if (state.max_samples > 1) notes.push(`每组合最多 ${state.max_samples} 次`);
  if (state.attempt > 1) notes.push(`批次 ${state.attempt}，保留 ${state.retained} 个，续跑 ${state.scheduled} 个`);
  if (state.pause_reason && !["pausing", "paused", "stopping", "stopped"].includes(state.run_status)) notes.push(state.pause_reason);
  if (pending && (state.finished || state.interrupted)) {
    notes.push(`${pending} 个组合${["stopping", "stopped"].includes(state.run_status) ? "未完成" : "待续跑"}`);
  }
  $("resume-copy").textContent = notes.join(" · ");
  $("resume-copy").hidden = !notes.length;
  const track = $("track");
  const execution = [["finished", "已结束", finished], ["running", "运行中", running],
    ["queued", "待运行", Math.max(0, state.total - finished - running)]];
  const trackKey = execution.map((entry) => entry[2]).join("/");
  if (track.dataset.counts !== trackKey) {
    track.dataset.counts = trackKey;
    track.setAttribute("aria-valuenow", String(percent));
    track.setAttribute("aria-valuetext", execution.map(([, label, count]) => `${label} ${count}`).join("，"));
    track.replaceChildren(...execution.filter(([, , count]) => count).map(([key, label, count]) => {
      const segment = element("div", "", "segment " + key);
      segment.style.setProperty("--weight", String(count));
      segment.title = `${label} ${count}`;
      return segment;
    }));
  }
  renderSummary(state, resultKeys, counts);
  $("result-tools").hidden = !state.result_labels;
  $("pending-details").hidden = !counts.undetermined;
  renderPendingReasons(state);
  renderComparison(state);
  renderMatrix(state);
}

function clearBoard(message) {
  if (detail.open) detail.close();
  lastState = structure = selected = filterKey = legendKey = undefined;
  summaryKey = summaryNodes = resultFilter = reasonFilter = pendingKey = comparisonKey = undefined;
  $("percentage").textContent = "—";
  $("model").textContent = "RudderBench";
  $("progress-copy").textContent = message;
  showProgressWarning();
  $("track").setAttribute("aria-valuenow", "0");
  $("track").removeAttribute("aria-valuetext");
  delete $("track").dataset.counts;
  $("track").replaceChildren();
  for (const id of ["resume-copy", "category-filter", "result-tools", "active-result-filter"]) $(id).hidden = true;
  for (const id of ["summary", "coverage", "legend"]) $(id).replaceChildren();
  matrix.replaceChildren(element("p", message, "waiting"));
}

async function connect(retry = 1500) {
  try {
    const state = await requestPanel("progress");
    showProgressWarning();
    render(state);
    setTimeout(() => connect(), state.finished || state.interrupted ? 3500 : 700);
  } catch (error) {
    if (lastState) showProgressWarning(error.status === 403 ? "进度更新已暂停" : "正在重试同步进度");
    if (error.status === 403) return;
    if (!lastState) $("progress-copy").textContent = error.status === 503 ? "正在载入进度" : "等待服务器连接";
    setTimeout(() => connect(Math.min(10000, retry * 2)), error.status === 503 ? 700 : retry);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  if (typeof startDashboardPanel === "function") startDashboardPanel();
  else connect();
});
