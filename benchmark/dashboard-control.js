const permissionLabels = { observe: "权限只判分", enforce: "工具强制验权" };
const activeRunStatuses = ["running", "pausing", "stopping"];
const isActiveRun = (row) => row.active ?? activeRunStatuses.includes(row.status);
const hiddenModels = new Set([
  "glm-5.2", "glm-5.1", "glm-5-turbo", "glm-5", "glm-4.7", "glm-4.6", "glm-4.5-air", "glm-4.5",
  "gemini-4-hydrogen",
]);
const runDate = new Intl.DateTimeFormat("zh-CN", {
  year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  second: "2-digit", hour12: false, timeZone: "Asia/Shanghai",
});

const messageTimers = new Map();

function message(id, text, { error = false, autoDismiss = false } = {}) {
  clearTimeout(messageTimers.get(id));
  messageTimers.delete(id);
  const node = $(id);
  node.textContent = text;
  node.hidden = !text;
  node.classList.toggle("problem", error);
  if (text && autoDismiss && !error) {
    messageTimers.set(id, setTimeout(() => message(id, ""), 3000));
  }
}

function makePicker(id, entries, defaults, onChange, searchable = false) {
  const root = $(id);
  const menu = root.querySelector(".picker-menu");
  const all = element("input");
  all.type = "checkbox";
  const allLabel = element("label", "", "picker-all");
  allLabel.append(all, document.createTextNode("全选"));
  menu.append(allLabel);
  const list = element("div", "", "picker-list");
  let search;
  if (searchable) {
    search = element("input", "", "picker-search");
    search.type = "search";
    search.placeholder = "搜索用例编号或名称";
    search.setAttribute("aria-label", search.placeholder);
    menu.append(search);
  }
  const preset = new Set(defaults || []);
  const prefilled = defaults && entries.some((entry) => preset.has(entry.id));
  const boxes = entries.map((entry) => {
    const box = element("input");
    box.type = "checkbox";
    box.value = entry.id;
    box.checked = !prefilled || preset.has(entry.id);
    const row = element("label");
    const title = searchable ? `${entry.id} ${entry.title}` : entry.name;
    row.append(box, document.createTextNode(title));
    list.append(row);
    return { box, row, title: title.toLowerCase() };
  });
  const noMatches = element("p", "没有匹配的用例", "picker-empty");
  noMatches.hidden = true;
  menu.append(list, noMatches);
  if (search) search.addEventListener("input", () => {
    const query = search.value.trim().toLowerCase();
    for (const row of boxes) row.row.hidden = !row.title.includes(query);
    noMatches.hidden = boxes.some(({ row }) => !row.hidden);
  });
  const selection = () => boxes.filter(({ box }) => box.checked).map(({ box }) => box.value);
  const update = () => {
    const count = selection().length;
    all.checked = count === boxes.length;
    all.indeterminate = count > 0 && !all.checked;
    root.querySelector("summary strong").textContent = all.checked ? `全部 (${count})` : `已选 ${count} / ${boxes.length}`;
  };
  update();
  all.addEventListener("change", () => {
    for (const { box } of boxes) box.checked = all.checked;
    update();
    onChange();
  });
  list.addEventListener("change", () => { update(); onChange(); });
  function fitMenu() {
    if (!root.open) return;
    const field = root.getBoundingClientRect();
    const space = document.documentElement.clientWidth - field.left - 16;
    menu.style.setProperty("--picker-space", `${Math.max(field.width, space)}px`);
  }
  root.addEventListener("toggle", () => {
    if (!root.open) return;
    fitMenu();
    for (const other of document.querySelectorAll(".picker[open]")) {
      if (other !== root) other.open = false;
    }
  });
  window.addEventListener("resize", fitMenu);
  return { selection, total: boxes.length };
}

function runTitle(row, status = row.status) {
  const id = row.id;
  const date = new Date(`${id.slice(0, 4)}-${id.slice(4, 6)}-${id.slice(6, 8)}T${id.slice(9, 11)}:${id.slice(11, 13)}:${id.slice(13, 15)}Z`);
  const timestamp = Number.isNaN(date.valueOf()) ? id : runDate.format(date);
  const offline = row.parameters.mode === "offline" && "离线";
  const archived = row.archived && "已归档";
  const model = row.parameters.model?.toUpperCase();
  const effort = row.effort_display_name ?? effortLabel(row.parameters.effort);
  const permission = permissionLabels[row.parameters.permission_mode];
  const limit = row.parameters.max_samples;
  const sampling = row.parameters.original_max_samples ? `新组合最多 ${limit} 次` : limit > 1 && `最多 ${limit} 次`;
  return [timestamp, offline, model, effort, permission, sampling, archived, runLabels[status]]
    .filter(Boolean).join(" · ");
}

function formatElapsed(seconds) {
  return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map((value) => String(value).padStart(2, "0")).join(":");
}

function makeRoundSummary(catalog) {
  const card = $("round-summary");
  const duration = $("round-duration");
  const time = $("round-elapsed");
  const numbers = new Intl.NumberFormat("zh-CN");
  let reported;
  let elapsed;
  let anchor;
  let ticker;

  function elapsedAt(now) {
    return elapsed + (ticker === undefined ? 0 : (now - anchor) / 1000);
  }

  function paintTime() {
    const seconds = Math.max(0, Math.floor(elapsedAt(performance.now())));
    time.dateTime = `PT${seconds}S`;
    time.textContent = formatElapsed(seconds);
  }

  function updateTime(state) {
    const seconds = state?.elapsed_s;
    const known = Number.isFinite(seconds);
    const ticking = known && activeRunStatuses.includes(state.run_status);
    const wasTicking = ticker !== undefined;
    if (known && (seconds !== reported || ticking !== wasTicking)) {
      const now = performance.now();
      elapsed = ticking && wasTicking ? Math.max(elapsedAt(now), seconds) : seconds;
      anchor = now;
    }
    reported = known ? seconds : undefined;

    if (ticking && !wasTicking) ticker = setInterval(paintTime, 1000);
    if (!ticking && wasTicking) {
      clearInterval(ticker);
      ticker = undefined;
    }
    duration.hidden = !known;
    if (known) paintTime();
  }

  return (row, state) => {
    card.hidden = !row;
    updateTime(state);
    if (!row) return;

    const caseCount = state?.cases?.length ?? (row.parameters.cases?.length || catalog.cases.length);
    const agentCount = state?.agents?.length ?? (row.parameters.agents?.length || catalog.agents.length);
    $("round-case-count").textContent = numbers.format(caseCount);
    $("round-agent-count").textContent = numbers.format(agentCount);

    const limit = state?.max_samples ?? row.parameters.max_samples;
    let samples;
    for (const cell of state?.cells || []) {
      const count = cell.total_sample_count ?? cell.sample_count ?? cell.client_attempts ?? cell.offline_attempts;
      if (Number.isInteger(count) && count >= 0) samples = (samples ?? 0) + count;
    }
    $("round-sample-label").textContent = Number.isInteger(limit) && limit > 0 ? "已开始采样" : "已记录采样";
    $("round-sample-count").textContent = samples === undefined ? "—" : numbers.format(samples);
  };
}

async function startDashboardPanel(retry = 1500) {
  const tokenParam = new URLSearchParams(location.hash.slice(1)).get("access");
  const access = tokenParam || sessionStorage.getItem("benchmark-panel-access");
  if (tokenParam) {
    sessionStorage.setItem("benchmark-panel-access", tokenParam);
    history.replaceState(null, "", location.pathname + location.search);
  }
  const api = (path, body, options) => requestPanel(path, access, body, options);
  let catalog;
  try {
    catalog = await api("catalog");
  } catch (error) {
    if (error.status === 404) {
      connect();
      return;
    }
    if (error.status === 403) {
      clearBoard(error.message);
    } else {
      setConnection("reconnecting");
      clearBoard("等待服务器连接，恢复后自动加载。");
      setTimeout(() => startDashboardPanel(Math.min(10000, retry * 2)), retry);
    }
    return;
  }
  configurePanel(api, catalog);
}

function configurePanel(api, catalog) {
  const model = $("set-model");
  const effort = $("set-effort");
  const permission = $("set-permission");
  const jobs = $("set-jobs");
  const samples = $("set-samples");
  const run = $("history-run");
  const trace = $("case-log");
  const runButtons = { pause: $("pause-run"), resume: $("resume-run"), stop: $("stop-run"), retry: $("retry-run") };
  $("run-actions").hidden = !catalog.run_controls;
  runButtons.retry.hidden = !catalog.retry_undetermined;
  const renderRoundSummary = makeRoundSummary(catalog);
  let rows = [];
  let busy = false;
  let needsHistory = false;
  let view = "";
  let viewVersion;
  let generation = 0;
  let progressController;
  let historyController;
  let traceController;
  let traceLoaded = false;
  const defaults = catalog.defaults;

  const offeredModels = catalog.models || [{ id: catalog.model, efforts: catalog.efforts }];
  const models = offeredModels.filter(({ id }) => !hiddenModels.has(id));
  const canRunModel = (id) => offeredModels.find((entry) => entry.id === id)?.can_run_live ?? catalog.can_run_live;
  const defaultModel = models.find(({ id }) => id === defaults.model)
    || models.find(({ id }) => id === catalog.model) || models[0];
  model.replaceChildren(...models.map(({ id }) => new Option(id.toUpperCase(), id)));
  model.value = defaultModel.id;

  function setEfforts(value) {
    const selected = models.find(({ id }) => id === model.value);
    model.title = selected.id.toUpperCase();
    effort.replaceChildren(...selected.efforts.map((id) => new Option(effortLabel(id), id)));
    effort.value = selected.preferred_effort ?? (selected.efforts.includes(value) ? value : selected.efforts.at(-1));
    const mapping = selected.effort_mapping;
    const providerLevels = selected.efforts.map((level) => mapping?.[level]);
    let note = "";
    if (selected.can_run_live === false) note = `配置 ${selected.api_key_name} 后可开始真实测试。`;
    else if (selected.requires_standard_quota) note = "FlashX 系列需要单独的 API 额度。";
    else if (mapping?.default === "default") note = "该模型只支持直接作答。";
    else if (providerLevels.every((level) => typeof level === "string")
             && providerLevels.some((level, index) => level !== selected.efforts[index])) {
      note = `${selected.efforts.join(" / ")} 对应百炼档位 ${providerLevels.join(" / ")}。`;
    }
    message("model-note", note);
  }
  setEfforts(defaults.effort);
  permission.replaceChildren(...catalog.permission_modes.map((value) => new Option(permissionLabels[value], value)));
  permission.value = catalog.permission_modes.includes(defaults.permission_mode)
    ? defaults.permission_mode : catalog.permission_modes[0];
  const cases = makePicker("set-cases", catalog.cases, defaults.cases, buttons, true);
  const agents = makePicker("set-agents", catalog.agents, defaults.agents, buttons);

  const maxJobs = catalog.max_live_jobs ?? 8;
  jobs.replaceChildren(...Array.from({ length: maxJobs }, (_, i) => new Option(i + 1, i + 1)));
  jobs.value = String(maxJobs);
  const sampleLimit = catalog.max_samples_limit;
  if (sampleLimit) {
    samples.replaceChildren(...Array.from({ length: sampleLimit }, (_, i) => new Option(`${i + 1} 次`, i + 1)));
    samples.value = String(defaults.max_samples ?? 1);
    samples.disabled = false;
  }

  const selectedRun = () => rows.find((row) => row.id === run.value);
  const shownState = (row) => lastState?.job === row?.id && lastState?.attempt === row?.attempt ? lastState : undefined;
  function pending(row) {
    if (!["paused", "interrupted", "done"].includes(row.status)) return false;
    const state = shownState(row);
    if (state && !activeRunStatuses.includes(state.run_status)) return state.unresolved > 0;
    return row.status !== "done";
  }

  function selectedControlRun(row = selectedRun()) {
    if (catalog.run_controls && row && !row.archived) return row;
  }

  function buttons() {
    const count = cases.selection().length * agents.selection().length;
    const maxSamples = Number(samples.value) || 1;
    const activeCount = rows.filter(isActiveRun).length;
    const startingBlocked = !catalog.parallel_runs && activeCount > 0;
    const row = selectedRun();
    const target = selectedControlRun(row);
    const status = target?.status === "running" ? shownState(target)?.run_status ?? target.status : target?.status;
    const connected = connectionState === "connected";
    const writable = !busy && connected && !needsHistory;
    const budget = maxSamples > 1 ? ` · 最多 ${(count * maxSamples).toLocaleString("zh-CN")} 次` : "";
    const running = activeCount ? ` · ${activeCount} 轮正在运行` : "";
    $("launch-count").textContent = `${count.toLocaleString("zh-CN")} 个测试组合${budget}${running}`;
    $("start-run").disabled = !writable || !count || startingBlocked || !canRunModel(model.value);
    runButtons.pause.disabled = !writable || status !== "running";
    runButtons.stop.disabled = !writable || !["running", "pausing", "paused"].includes(status);
    runButtons.resume.disabled = !writable || !target || startingBlocked || isActiveRun(target)
      || !pending(target) || !canRunModel(target.parameters.model)
      || target.parameters.mode !== "live";
    const retryable = target ? shownState(target)?.retryable ?? 0 : 0;
    $("retry-count").textContent = `(${retryable.toLocaleString("zh-CN")})`;
    runButtons.retry.disabled = !writable || !catalog.retry_undetermined || !canRunModel(target?.parameters.model) || !retryable
      || target?.parameters.mode !== "live" || !["running", "paused", "interrupted", "done"].includes(status);
    $("delete-run").disabled = !writable || !row || isActiveRun(row);
    $("delete-history").disabled = !writable || rows.every(isActiveRun);
  }

  function refreshView(force = false) {
    const row = selectedRun();
    const next = row ? `run=${row.id}&attempt=${row.attempt}` : "";
    const revision = row ? `${row.status}/${row.retry_revision ?? ""}` : undefined;
    const changed = next !== view;
    if (!force && !changed && revision === viewVersion && generation) return;
    view = next;
    viewVersion = revision;
    const version = ++generation;
    progressController?.abort();
    if (changed || !lastState) {
      $("mode").textContent = view ? "正在读取" : "等待测试";
      clearBoard(view ? "正在读取测试记录…" : "请选择测试参数并开始运行。");
      renderRoundSummary(row);
    }
    if (!view) return;

    let retry = 1500;
    const poll = async () => {
      if (version !== generation) return;
      const controller = new AbortController();
      progressController = controller;
      let delay;
      try {
        const state = await api("progress?" + next, undefined, { signal: controller.signal });
        if (version !== generation) return;
        retry = 1500;
        showProgressWarning();
        render(state);
        renderRoundSummary(row, state);
        const current = selectedRun();
        if (current && current.id === state.job && current.attempt === state.attempt
            && runLabels[state.run_status]) {
          const label = runTitle(current, state.run_status);
          if (run.title !== label) {
            run.selectedOptions[0].textContent = label;
            run.title = label;
          }
        }
        buttons();
        if (activeRunStatuses.includes(state.run_status) || (!state.report_ready && !state.interrupted)) delay = 1000;
      } catch (error) {
        if (version !== generation) return;
        if (error.status === 503) {
          const current = rows.find((item) => item.id === row.id && item.attempt === row.attempt);
          const starting = current && isActiveRun(current);
          const note = starting ? "正在等待进度。" : "暂无进度记录。";
          if (!lastState) {
            $("mode").textContent = starting ? "正在载入" : runLabels[current?.status] || "已中断";
            clearBoard(note);
          }
          if (starting || lastState || error.message !== "这轮尚无进度记录") delay = retry;
        } else if (error.connection || error.status >= 500 || error.status === 429) {
          if (!lastState) clearBoard("正在重连，恢复后自动加载进度。");
          delay = retry;
        } else if (!lastState) {
          clearBoard(error.message);
        }
        if (lastState) showProgressWarning(delay ? "正在重试同步进度" : "进度更新已暂停");
        if (delay) retry = Math.min(10000, retry * 2);
      } finally {
        if (progressController === controller) progressController = undefined;
      }
      if (delay && version === generation) setTimeout(poll, delay);
    };
    poll();
  }

  function refreshSelection() {
    run.title = run.value ? run.selectedOptions[0].textContent : "";
    refreshView();
    buttons();
  }

  function updateHistory(items, preferred) {
    if (!preferred && generation && JSON.stringify(rows) === JSON.stringify(items)) return;
    const toSelect = preferred || run.value || items.find(isActiveRun)?.id;
    rows = items;
    const choices = rows.map((row) => new Option(runTitle(row), row.id));
    run.replaceChildren(...(choices.length ? choices : [new Option("暂无测试记录", "")]));
    run.disabled = !choices.length;
    run.value = rows.some((row) => row.id === toSelect) ? toSelect : rows[0]?.id || "";
    refreshSelection();
  }

  async function refreshHistory(preferred) {
    historyController?.abort();
    const controller = new AbortController();
    historyController = controller;
    try {
      const { runs } = await api("runs", undefined, { signal: controller.signal });
      if (controller.signal.aborted) return;
      needsHistory = false;
      updateHistory(runs, preferred);
      buttons();
    } catch (error) {
      if (!controller.signal.aborted) throw error;
    } finally {
      if (historyController === controller) historyController = undefined;
    }
  }

  const params = (picker) => {
    const ids = picker.selection();
    return ids.length === picker.total ? null : ids;
  };

  function closePickers() {
    for (const picker of document.querySelectorAll(".picker[open]")) picker.open = false;
  }

  async function mutate(path, body, feedback, waiting, applied) {
    const requestedView = view;
    const report = (text, error) => {
      if (path !== "control" || view === requestedView) message(feedback, text, { error });
    };
    busy = true;
    report(waiting);
    buttons();
    try {
      let result;
      try {
        result = await api(path, body);
      } catch (error) {
        needsHistory = error.connection || error.status >= 500;
        report(needsHistory ? `${error.message}。操作状态待确认，请查看轮次。` : error.message, true);
        await refreshHistory().catch(() => {});
        return;
      }
      needsHistory = true;
      const preferred = applied(result);
      await refreshHistory(preferred).catch(() => {
        report("请求已提交，等待轮次同步。");
      });
    } finally {
      busy = false;
      buttons();
    }
  }

  $("launch-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if ($("start-run").disabled) return;
    closePickers();
    mutate("start", {
      model: model.value, mode: "live", effort: effort.value, permission_mode: permission.value,
      jobs: Number(jobs.value), cases: params(cases), agents: params(agents),
      ...(sampleLimit ? { max_samples: Number(samples.value) } : {}),
    }, "launch-message", "正在启动测试…", ({ run: id }) => {
      message("launch-message", "测试已提交。", { autoDismiss: true });
      return id;
    });
  });

  function changeRun(action) {
    const button = runButtons[action];
    const row = selectedControlRun();
    if (button.disabled || !row) return;
    if (action === "stop" && !window.confirm(`确认停止这轮测试？\n${runTitle(row)}\n已完成的结果会保留。`)) return;
    const requestedView = view;
    const waiting = action === "retry" ? "正在加入重试队列…" : `正在${button.textContent}测试…`;
    mutate("control", { action, run: row.id, attempt: row.attempt },
      "history-message", waiting, ({ run: id, queued, queued_samples: queuedSamples, start_error: startError }) => {
        if (view !== requestedView) return;
        if (action === "retry") {
          const notice = queuedSamples
            ? `已加入 ${queuedSamples.toLocaleString("zh-CN")} 次补跑`
            : queued ? `已加入 ${queued.toLocaleString("zh-CN")} 个重试` : "暂无可重试的组合";
          message("history-message", startError ? `${notice}。${startError}，可点击「继续」。` : `${notice}。`,
            { error: !!startError, autoDismiss: true });
          refreshView(true);
          return id;
        }
        message("history-message", "");
        if (action === "resume") return id;
      });
  }

  function remove(ids) {
    if (busy || needsHistory || !ids.length) return;
    if (!window.confirm(`永久删除 ${ids.length} 轮测试？这些记录的全部批次、日志、结果和断点都会删除。`)) return;
    mutate("delete", { runs: ids }, "history-message", "正在清理…", ({ deleted }) => {
      updateHistory(rows.filter((row) => !deleted.includes(row.id)));
      message("history-message", "");
    });
  }

  model.addEventListener("change", () => {
    setEfforts(effort.value);
    buttons();
  });
  samples.addEventListener("change", buttons);
  run.addEventListener("change", () => { message("history-message", ""); refreshSelection(); });
  for (const [action, button] of Object.entries(runButtons)) {
    button.addEventListener("click", () => changeRun(action));
  }
  $("delete-run").addEventListener("click", () => remove([run.value]));
  $("delete-history").addEventListener("click", () => remove(rows.filter((row) => !isActiveRun(row)).map((row) => row.id)));
  trace.addEventListener("toggle", async () => {
    if (!trace.open) {
      traceController?.abort();
      traceController = undefined;
      return;
    }
    if (!detail.open || !selected || !lastState || traceLoaded || traceController) return;
    const controller = new AbortController();
    traceController = controller;
    const [caseId, agent] = selected.split("/");
    const output = $("trace-json");
    output.textContent = "正在读取…";
    try {
      const query = new URLSearchParams(view);
      query.set("case", caseId);
      query.set("agent", agent);
      const data = await api("cell?" + query, undefined, { signal: controller.signal });
      if (!controller.signal.aborted && detail.open) {
        output.textContent = JSON.stringify(data, null, 2);
        traceLoaded = true;
      }
    } catch (error) {
      if (!controller.signal.aborted) output.textContent = error.message + "。收起后可重试。";
    } finally {
      if (traceController === controller) traceController = undefined;
    }
  });
  detail.addEventListener("close", () => {
    traceController?.abort();
    traceController = undefined;
    traceLoaded = false;
  });
  document.addEventListener("click", (event) => { if (!event.target.closest(".picker")) closePickers(); });
  document.addEventListener("keydown", (event) => {
    const open = document.querySelector(".picker[open]");
    if (event.key === "Escape" && open) {
      closePickers();
      open.querySelector("summary").focus();
    }
  });

  document.addEventListener("dashboard-connection", buttons);
  $("controls").hidden = false;
  updateHistory(catalog.runs);
  if (!catalog.can_run_live) message("launch-message", "请配置模型 API 凭证。");

  async function pollHistory(retry = 1500) {
    if (!busy) {
      try {
        await refreshHistory();
      } catch (error) {
        if (error.status !== 403) setTimeout(() => pollHistory(Math.min(10000, retry * 2)), retry);
        return;
      }
    }
    setTimeout(pollHistory, 4000);
  }
  setTimeout(pollHistory, 4000);
}
