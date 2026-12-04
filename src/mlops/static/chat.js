"use strict";

const $ = id => document.getElementById(id);
const labels = {
  queued: "В очереди",
  processing: "Проверяем утверждение",
  awaiting_approval: "Ожидает подтверждения",
  rate_limited: "Ожидает свободного лимита API",
  completed: "Готово",
  failed: "Ошибка",
  rejected: "Очередь заполнена",
  cancelled: "Проверка остановлена",
};
const stages = {
  llm: "Подготовка запроса к Bonsai",
  classify_text: "Проверка ML-моделью",
  web_search: "Поиск в Wikipedia",
  read_webpage: "Чтение источника",
  submit_verdict: "Подготовка вердикта",
};
const rateLimits = {
  concurrency_limit: "Ожидает свободного слота Bonsai",
  requests_per_minute: "Ожидает лимита запросов в минуту",
  tokens_per_minute: "Ожидает лимита токенов в минуту",
};
const failureMessages = {
  llm_call_failed_no_retry: "Не удалось получить ответ от Bonsai.",
  execution_configuration_changed: "Настройки Deep изменились. Начните новую проверку.",
  search_configuration_changed: "Настройки поиска изменились. Начните новую проверку.",
  source_timeout: "Источник не ответил вовремя.",
  request_exceeds_tpm: "Контекст запроса превышает минутный лимит токенов Bonsai.",
};
const activeStatuses = new Set(["queued", "processing", "awaiting_approval", "rate_limited"]);
const validImages = new Set(["image/png", "image/jpeg", "image/webp"]);
const webProtocols = new Set(["http:", "https:"]);
const mobileLayout = window.matchMedia("(max-width: 680px)");
const historyPageSize = 30;
let selected = null;
let config = null;
let files = [];
let historyRows = [];
let visibleHistory = "";
let visibleTask = "";
let busy = false;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function error(message = "") {
  $("error").textContent = message;
  $("error").hidden = !message;
}

async function api(path, options = {}) {
  const response = await fetch(`/api/v1${path}`, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    if (typeof detail === "string") throw new Error(detail);
    if (Array.isArray(detail)) throw new Error(detail.map(issue => issue.msg).join(". "));
    throw new Error(detail?.message || "Не удалось выполнить запрос.");
  }
  return data;
}

function post(path, body) {
  const options = {method: "POST"};
  if (body !== undefined) {
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(body);
  }
  return api(path, options);
}

function mode() {
  return document.querySelector('input[name="mode"]:checked').value;
}

function consent(selectedMode) {
  const liveDeep = selectedMode === "deep" && config?.live_enabled && !config.mock;
  return {
    approve_llm_for_task: Boolean(liveDeep),
    approve_web_for_task: Boolean(liveDeep && config.search_mode === "live"),
  };
}

function updateMode() {
  const deep = mode() === "deep";
  const note = $("mode-note");
  const approval = consent(mode());
  $("claim").placeholder = deep ? "Введите утверждение или вопрос" : "Введите утверждение для проверки";
  $("attachments").hidden = !deep || files.length === 0;
  $("send").disabled = busy || !config;
  $("send").textContent = deep ? "Запустить Deep" : "Проверить";
  note.hidden = !deep || !config;
  if (note.hidden) return;

  const text = [];
  if (approval.approve_llm_for_task && approval.approve_web_for_task) {
    text.push("Запуск разрешает вызовы Bonsai, поиск и чтение Wikipedia для этой проверки.");
  } else if (approval.approve_llm_for_task) {
    text.push("Запуск разрешает вызовы Bonsai для этой проверки.");
    if (config.search_mode === "mock") text.push("Поиск в тестовом режиме.");
  } else if (config.mock) {
    text.push("Модель в тестовом режиме.");
  } else {
    text.push("Bonsai выключен.");
  }
  text.push("Изображение можно вставить или перетащить в поле.");
  note.textContent = text.join(" ");
}

document.querySelectorAll('input[name="mode"]').forEach(input => {
  input.addEventListener("change", () => { error(); updateMode(); });
});

function renderAttachments() {
  $("attachments").replaceChildren(...files.map((file, index) => {
    const button = el("button", `${file.name || "Изображение"} ×`, "outline");
    button.type = "button";
    button.setAttribute("aria-label", `Убрать ${file.name || "изображение"}`);
    button.addEventListener("click", () => {
      files.splice(index, 1);
      renderAttachments();
    });
    return button;
  }));
  $("attachments").hidden = mode() !== "deep" || files.length === 0;
}

function attach(newFiles) {
  if (busy || !config || newFiles.length === 0) return;
  if (mode() !== "deep") {
    error("Выберите Deep, чтобы добавить изображение.");
    return;
  }
  const next = [...files, ...newFiles];
  if (next.length > config.image_max_count) {
    error(`Можно добавить до ${config.image_max_count} изображений.`);
    return;
  }
  if (next.some(file => !validImages.has(file.type) || file.size > config.image_max_bytes)) {
    const maxMiB = config.image_max_bytes / (1024 * 1024);
    error(`Поддерживаются PNG, JPEG и WebP, до ${maxMiB} МиБ на файл.`);
    return;
  }
  error();
  files = next;
  renderAttachments();
}

$("claim").addEventListener("paste", event => {
  const pasted = [...(event.clipboardData?.files || [])];
  if (pasted.length && !event.clipboardData.types.includes("text/plain")) event.preventDefault();
  attach(pasted);
});
$("composer").addEventListener("dragover", event => {
  if (event.dataTransfer.types.includes("Files")) {
    event.preventDefault();
    $("composer").classList.add("dragging");
  }
});
$("composer").addEventListener("dragleave", event => {
  if (!$("composer").contains(event.relatedTarget)) $("composer").classList.remove("dragging");
});
$("composer").addEventListener("drop", event => {
  const dropped = [...event.dataTransfer.files];
  if (!dropped.length) return;
  event.preventDefault();
  $("composer").classList.remove("dragging");
  attach(dropped);
});

function renderHistory() {
  const digest = JSON.stringify([selected, historyRows.map(task => [task.task_id, task.status])]);
  if (visibleHistory === digest) return;
  visibleHistory = digest;
  const history = $("history");
  if (!historyRows.length) {
    history.replaceChildren(el("p", "Запросов пока нет", "history-empty"));
    return;
  }
  const scrollTop = history.scrollTop;
  const focused = document.activeElement?.dataset.taskId;
  history.replaceChildren();
  for (const task of historyRows) {
    const button = el("button", undefined, "history-entry");
    button.type = "button";
    button.dataset.taskId = task.task_id;
    if (task.task_id === selected) button.setAttribute("aria-current", "true");
    button.append(
      el("span", task.text || "Изображение", "history-text"),
      el("span", `${task.mode === "deep" ? "Deep" : "Fast"} · ${labels[task.status] || task.status}`, "history-meta"),
    );
    button.addEventListener("click", () => selectTask(task.task_id));
    history.append(button);
    if (focused === task.task_id) button.focus({preventScroll: true});
  }
  history.scrollTop = scrollTop;
}

async function refreshHistory(more = false) {
  const offset = more ? historyRows.length : 0;
  const {items} = await api(`/factchecks?limit=${historyPageSize}&offset=${offset}`);
  const merged = new Map(historyRows.map(task => [task.task_id, task]));
  items.forEach(task => merged.set(task.task_id, task));
  historyRows = [...merged.values()].sort((a, b) => b.created_at.localeCompare(a.created_at));
  if (more || historyRows.length <= historyPageSize) $("history-more").hidden = items.length < historyPageSize;
  renderHistory();
}

async function selectTask(taskId) {
  selected = taskId;
  visibleTask = "";
  $("main").classList.remove("empty");
  if (mobileLayout.matches) $("history-panel").open = false;
  error();
  renderHistory();
  try { await loadSelected(); } catch (issue) { error(issue.message); }
}

$("history-more").addEventListener("click", async () => {
  $("history-more").disabled = true;
  try { await refreshHistory(true); } catch (issue) { error(issue.message); }
  finally { $("history-more").disabled = false; }
});
$("new-chat").addEventListener("click", () => {
  selected = null;
  visibleTask = "";
  files = [];
  $("claim").value = "";
  $("conversation").replaceChildren();
  $("main").classList.add("empty");
  renderAttachments();
  renderHistory();
  error();
  $("claim").focus();
});

function addSources(result, sources) {
  const list = el("ol", undefined, "sources");
  for (const source of sources) {
    let url;
    try { url = new URL(source.url); } catch { continue; }
    if (!webProtocols.has(url.protocol)) continue;
    const item = el("li");
    const link = el("a", source.title || url.hostname);
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    item.append(link);
    if (source.excerpt) item.append(el("blockquote", source.excerpt));
    list.append(item);
  }
  if (list.childElementCount) result.append(list);
}

function addProgress(result, task) {
  const pending = task.approvals || [];
  const inFlight = pending.find(call => call.status === "in_flight");
  let message = labels[task.status] || task.status;
  if (task.status === "rate_limited") message = rateLimits[task.progress?.limit_reason] || message;
  if (task.status === "processing") {
    message = inFlight?.kind === "llm" ? "Ожидаем ответ Bonsai" : (stages[task.progress?.stage] || message);
  }
  if (task.mode === "deep" && activeStatuses.has(task.status)) {
    const cap = task.progress?.limits?.max_calls;
    message += ` · ${task.llm_calls}${cap ? `/${cap}` : ""} вызовов`;
  }
  result.append(el("p", message, "answer-meta"));
  if (task.status === "cancelled" && inFlight) {
    result.append(el("p", "Уже отправленный запрос может завершиться.", "answer-meta"));
  }
  if (task.mode === "deep" && activeStatuses.has(task.status)) {
    const stop = el("button", "Остановить", "outline stop-button");
    stop.type = "button";
    stop.addEventListener("click", async () => {
      stop.disabled = true;
      try {
        await post(`/factchecks/${task.task_id}/cancel`);
        await loadSelected();
      } catch (issue) {
        error(issue.message);
        stop.disabled = false;
      }
    });
    result.append(stop);
  }
}

function addApproval(result, call) {
  const area = el("div", undefined, "approval");
  const details = call.summary;
  area.append(el("p", details.purpose));
  if (call.kind === "llm") {
    area.append(el("p", `${details.model} · до ${details.max_output_tokens} токенов на ответ`));
  } else {
    area.append(el("p", details.input?.query || details.input?.url || "Внешний источник"));
  }
  for (const approve of [true, false]) {
    const button = el("button", approve ? "Разрешить один вызов" : "Отклонить", "outline");
    button.type = "button";
    button.addEventListener("click", async () => {
      const buttons = area.querySelectorAll("button");
      buttons.forEach(control => { control.disabled = true; });
      try {
        await post(`/calls/${call.call_id}/decision`, {approve});
        await loadSelected();
      } catch (issue) {
        error(issue.message);
        buttons.forEach(control => { control.disabled = false; });
      }
    });
    area.append(button);
  }
  result.append(area);
}

function renderTask(task) {
  const claim = el("div", task.text || "Проверка изображения", "claim-preview");
  if (task.image_ids.length) {
    const images = el("div", undefined, "task-images");
    task.image_ids.forEach(id => {
      const image = el("img");
      image.src = `/api/v1/images/${encodeURIComponent(id)}`;
      image.alt = "Изображение к запросу";
      images.append(image);
    });
    claim.append(images);
  }
  const answer = el("article", undefined, "answer");
  if (task.status === "completed") {
    const verdicts = {true: "Вероятно, верно", false: "Вероятно, неверно", uncertain: "Недостаточно данных"};
    const message = task.is_mock ? "Тестовая проверка" : (verdicts[task.verdict] || "Проверка завершена");
    answer.append(el("h1", message, `verdict-${task.verdict}`));
    if (task.explanation) answer.append(el("p", task.explanation));
    if (failureMessages[task.error]) answer.append(el("p", failureMessages[task.error], "answer-meta"));
    addSources(answer, task.sources);
  } else {
    addProgress(answer, task);
  }
  for (const call of task.approvals || []) {
    if (call.status === "pending") addApproval(answer, call);
  }
  $("conversation").replaceChildren(claim, answer);
}

async function loadSelected() {
  if (!selected) return;
  const taskId = selected;
  const task = await api(`/factchecks/${taskId}`);
  const snapshot = JSON.stringify(task);
  if (taskId === selected && snapshot !== visibleTask) {
    renderTask(task);
    visibleTask = snapshot;
  }
}

$("composer").addEventListener("submit", async event => {
  event.preventDefault();
  if (busy || !config) return;
  error();
  const selectedMode = mode();
  const text = $("claim").value.trim();
  const attachments = selectedMode === "deep" ? [...files] : [];
  if (!text && !attachments.length) {
    error("Введите утверждение для проверки.");
    return;
  }
  busy = true;
  $("new-chat").disabled = true;
  updateMode();
  try {
    const imageIds = [];
    for (const file of attachments) {
      const image = await api("/images", {method: "POST", headers: {"Content-Type": file.type}, body: file});
      imageIds.push(image.image_id);
    }
    const task = await post("/factchecks", {
      text, mode: selectedMode, image_ids: imageIds, ...consent(selectedMode),
    });
    files = [];
    $("claim").value = "";
    renderAttachments();
    await selectTask(task.task_id);
    await refreshHistory();
  } catch (issue) {
    error(issue.message);
  } finally {
    busy = false;
    $("new-chat").disabled = false;
    updateMode();
  }
});

$("connection-check").addEventListener("click", async () => {
  const button = $("connection-check");
  const result = $("connection-result");
  button.disabled = true;
  result.hidden = false;
  result.textContent = "Проверяем соединение…";
  try {
    const probe = await post("/agent/connection-check");
    if (probe.ok) {
      result.textContent = `Шлюз доступен по TLS (${probe.elapsed_ms} мс).`;
    } else if (probe.stage === "tls") {
      result.textContent = probe.error === "timeout" ? "Таймаут защищённого соединения." : "Ошибка защищённого соединения.";
    } else {
      result.textContent = "Шлюз недоступен.";
    }
  } catch {
    result.textContent = "Не удалось выполнить проверку связи.";
  } finally {
    button.disabled = false;
  }
});

async function initialize() {
  if (mobileLayout.matches) $("history-panel").open = false;
  try {
    config = await api("/agent/config");
    updateMode();
    await refreshHistory();
  } catch (issue) { error(issue.message); }
}

initialize();
let polling = false;
setInterval(async () => {
  if (polling || document.hidden) return;
  polling = true;
  try {
    if (selected) await loadSelected();
    await refreshHistory();
  } catch (issue) { error(issue.message); }
  finally { polling = false; }
}, 2500);
