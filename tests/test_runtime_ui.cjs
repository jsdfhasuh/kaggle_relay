const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

const jsDir = path.join(__dirname, "../app/static/assets/js");
const importJs = (rel) => import(pathToFileURL(path.join(jsDir, rel)).href);

function createFakeDom() {
  const elements = new Map();
  const makeEl = (id = "") => ({
    id,
    value: "",
    textContent: "",
    innerHTML: "",
    hidden: false,
    className: "",
    dataset: {},
    children: [],
    classList: {
      toggle() {},
      add() {},
      remove() {},
    },
    setAttribute() {},
    focus() {},
    select() {},
    appendChild(child) {
      this.children.push(child);
      if (child.textContent) this.textContent += child.textContent;
      return child;
    },
  });

  const doc = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    },
    createElement(tag) {
      return makeEl(tag);
    },
    querySelectorAll() {
      return [];
    },
  };

  const prevDoc = global.document;
  global.document = doc;
  return {
    doc,
    qs: (id) => doc.getElementById(id),
    restore() {
      global.document = prevDoc;
    },
  };
}

test("Dataset background rechecks show a schedule or explicit manual action", async () => {
  const { datasetRecheckText } = await importJs("domain.js");
  const job = { status: "waiting_dataset", dataset_recheck_state: "scheduled", dataset_recheck_at: 1791336000 };
  assert.match(datasetRecheckText(job), /下次自动检查/);
  assert.match(datasetRecheckText({ ...job, dataset_recheck_state: "checking" }), /不重复上传/);
  assert.match(datasetRecheckText({ ...job, dataset_recheck_state: "exhausted" }), /24 小时.*手动恢复/);
  assert.match(datasetRecheckText({ ...job, dataset_recheck_state: "blocked" }), /已暂停.*检查/);
  assert.equal(datasetRecheckText({ ...job, status: "complete" }), "");
});

test("received input and accepted upload are not requests to upload again", async () => {
  const { cacheState, datasetRecheckText } = await importJs("domain.js");
  const job = {
    status: "waiting_dataset",
    relay_input_received: true,
    dataset_upload_state: "accepted",
    dataset_upload_required: true,
    dataset_recheck_state: "scheduled",
    dataset_recheck_at: 1791336000,
    dataset_verification: { version_number: 1, verified_files: 64, total_files: 1008 },
  };
  assert.match(cacheState(job).label, /已上传.*待核验/);
  assert.doesNotMatch(cacheState(job).label, /需上传/);
  assert.match(datasetRecheckText(job), /64\/1008/);
  assert.match(datasetRecheckText(job), /无需重传/);
  assert.match(cacheState({ ...job, dataset_upload_state: "", status: "queued" }).label, /已接收/);
});

test("only an exhausted original job offers an explicit restart; cancelling makes no request", async () => {
  const { canRestartDatasetRecheck } = await importJs("domain.js");
  const { createRuntimeView } = await importJs("views/runtime.js");
  const dom = createFakeDom();
  try {
    const job = { status: "waiting_dataset", dataset_recheck_state: "exhausted" };
    assert.equal(canRestartDatasetRecheck(job), true);
    for (const dataset_recheck_state of ["scheduled", "checking", "blocked", ""]) {
      assert.equal(canRestartDatasetRecheck({ ...job, dataset_recheck_state }), false);
    }
    assert.equal(canRestartDatasetRecheck({ ...job, cancel_requested_at: 1 }), false);
    assert.equal(canRestartDatasetRecheck({ ...job, status: "complete" }), false);

    const canceledView = createRuntimeView({
      confirm: async () => false,
      api: async () => assert.fail("cancelled restart must not send a request"),
      toast: () => {},
    });
    await canceledView.restartDatasetRecheck("original", { textContent: "恢复核验", disabled: false });

    let request;
    const confirmedView = createRuntimeView({
      confirm: async () => true,
      api: async (...args) => {
        if (String(args[0]).includes("restart_recheck=true")) {
          request = args;
          return job;
        }
        return String(args[0]).includes("summary")
          ? { total: 1, in_progress: 1, queued: 0, failed: 0, complete: 0, canceled: 0 }
          : [];
      },
      toast: () => {},
    });
    await confirmedView.restartDatasetRecheck("original", { textContent: "恢复核验", disabled: false });
    assert.equal(request[0], "/v1/jobs/original/complete?restart_recheck=true");
    assert.equal(request[1].method, "POST");
  } finally {
    dom.restore();
  }
});

test("Relay 60% is never presented as training progress without a valid report", async () => {
  const { jobProgress } = await importJs("domain.js");
  const { renderProgressHtml } = await importJs("views/runtime.js");
  for (const kernel_status of ["", "running", "KernelWorkerStatus.RUNNING", "{broken", "null", "[]", "{}"]) {
    const job = { status: "waiting_kernel", progress: 60, kernel_status };
    assert.equal(jobProgress(job).percent, null);
    assert.match(renderProgressHtml(job), /等待训练进度回报/);
    assert.doesNotMatch(renderProgressHtml(job), /60%|progressbar/);
  }
});

test("valid epochs drive the training bar independently of Relay progress", async () => {
  const { jobProgress } = await importJs("domain.js");
  const { renderProgressHtml } = await importJs("views/runtime.js");
  const job = { status: "waiting_kernel", progress: 62.4, kernel_status: JSON.stringify({ epoch: 12, epochs: 100 }) };
  assert.equal(jobProgress(job).stage, "训练中");
  assert.equal(jobProgress(job).percent, 12);
  assert.match(renderProgressHtml(job), /12 \/ 100 轮/);
  assert.match(renderProgressHtml(job), /aria-valuenow="12"/);
  assert.equal(jobProgress({ ...job, kernel_status: '{"epoch":100,"epochs":100}' }).stage, "等待收尾");
});

test("invalid numeric values never create fake training progress", async () => {
  const { trainingReport } = await importJs("domain.js");
  for (const data of [
    { epoch: null, epochs: 100 },
    { epoch: "", epochs: 100 },
    { epoch: 2, epochs: 0 },
    { epoch: 200, epochs: 100, remote_progress: 100 },
    { epoch: -1, epochs: 100 },
    { epoch: 1.5, epochs: 100 },
    { epoch: Infinity, epochs: 100 },
    { remote_progress: null },
    { remote_progress: false },
    { remote_progress: NaN },
    { remote_progress: 101 },
  ]) {
    assert.equal(trainingReport({ kernel_status: data }), null);
  }
});

test("PatchCore phase percentages are labeled as phase progress", async () => {
  const { jobProgress, trainingReport } = await importJs("domain.js");
  const { renderProgressHtml } = await importJs("views/runtime.js");
  const payload = {
    backend: "patchcore",
    phase: "coreset",
    phase_label: "Coreset",
    phase_index: 3,
    phase_count: 7,
    phase_current: 500,
    phase_total: 1000,
    phase_progress: 50,
    overall_progress: 80,
  };
  const job = { status: "waiting_kernel", progress: 76, kernel_status: JSON.stringify(payload) };
  assert.equal(jobProgress(job).percent, 50);
  assert.match(renderProgressHtml(job), /阶段 3\/7 · Coreset/);
  assert.match(renderProgressHtml(job), /当前阶段进度/);
  for (const broken of [{ phase_label: "" }, { phase_progress: Infinity }, { phase_index: 8 }, { phase_current: 1001 }]) {
    assert.equal(trainingReport({ kernel_status: { ...payload, ...broken } }), null);
  }
});

test("stale training reports cannot override terminal or download stages", async () => {
  const { jobProgress, statusLabel } = await importJs("domain.js");
  const { renderProgressHtml } = await importJs("views/runtime.js");
  for (const status of ["failed", "canceled", "complete", "cancel_requested", "downloading_output"]) {
    const job = { status, kernel_status: '{"epoch":12,"epochs":100}' };
    assert.equal(jobProgress(job).stage, statusLabel(status));
    assert.equal(jobProgress(job).percent, null);
    assert.match(renderProgressHtml(job), /上次回报/);
  }
  assert.doesNotMatch(renderProgressHtml({ status: "queued", kernel_status: '{"epoch":12,"epochs":100}' }), /12|progressbar/);
});

test("only explicit remote status distinguishes Kaggle startup from execution", async () => {
  const { jobProgress } = await importJs("domain.js");
  assert.equal(jobProgress({ status: "waiting_kernel", kernel_status: "queued" }).stage, "等待 Kaggle 启动");
  assert.equal(jobProgress({ status: "waiting_kernel", kernel_status: "running" }).stage, "Kaggle 执行中");
  assert.equal(jobProgress({ status: "waiting_kernel", kernel_status: "" }).stage, "等待 Kaggle");
});

test("error summaries are conservative and preserve unrecognized errors", async () => {
  const { failureSummary } = await importJs("domain.js");
  for (const [error, expected] of [
    ["torch.cuda.OutOfMemoryError: CUDA out of memory", "GPU 显存不足"],
    ["GPU quota exhausted", "GPU 额度不足"],
    ["Dataset upload failed: HTTP 500", "数据集上传失败"],
    ["No space left on device", "磁盘空间不足"],
    ["403 Client Error: Forbidden", "认证或权限失败"],
    ["Kernel wait timed out: running", "等待 Kaggle 状态超时"],
  ]) {
    assert.equal(failureSummary({ status: "failed", error }).title, expected);
  }
  for (const error of ["GPU quota authentication lookup timed out", "Dataset status failed", "training crashed: custom reason"]) {
    assert.equal(failureSummary({ status: "failed", error }).title, error);
    assert.equal(failureSummary({ status: "failed", error }).recognized, false);
  }
});

test("detail shows original error, escaped HTML, and explicitly labeled Relay progress", async () => {
  const { createRuntimeView } = await importJs("views/runtime.js");
  const dom = createFakeDom();
  try {
    const view = createRuntimeView();
    const error = "CUDA out of memory <img src=x onerror=alert(1)>";
    view.renderDetailDrawer({ job_id: "test", status: "failed", error, progress: 60, recent_logs: [] });
    const body = dom.qs("drawerBody").innerHTML;
    assert.match(body, /GPU 显存不足/);
    assert.match(body, /CUDA out of memory &lt;img/);
    assert.doesNotMatch(body, /<img/);
    assert.match(body, /Relay 流程进度：60%（非训练进度）/);
  } finally {
    dom.restore();
  }
});

test("in-progress filter excludes queued jobs, and search remains server-side", async () => {
  const { buildJobListParams } = await importJs("domain.js");
  const params = buildJobListParams({ limit: "20", status: "in_progress", search: "CUDA" });
  assert.equal(params.get("q"), "CUDA");
  assert.equal(params.get("limit"), "20");
  assert.ok(params.get("status").includes("waiting_kernel"));
  assert.ok(!params.get("status").includes("queued"));
  assert.equal(buildJobListParams({ status: "queued" }).get("status"), "queued");
});

test("stop details explain early stopping and preserve separate artifact errors", async () => {
  const { renderErrorSectionHtml, renderStopDetailsHtml } = await importJs("views/runtime.js");
  const job = {
    job_id: "early-stop",
    status: "failed",
    error: "artifact file is missing",
    stop_details: {
      reason: "relay_failed",
      training_reason: "early_stopping",
      source: "training_log",
      confidence: "confirmed",
      message: "No improvement for 200 epochs",
      provider_status: "COMPLETE",
      epoch: 473,
      epochs: 500,
      best_epoch: 273,
      patience: 200,
      elapsed_seconds: 42000,
    },
  };
  const stopHtml = renderStopDetailsHtml(job);
  const errHtml = renderErrorSectionHtml(job);
  for (const value of [
    "训练阶段：提前停止（正常早停）",
    "不影响最佳权重保存",
    "依据来源",
    "训练日志",
    "已确认",
    "COMPLETE",
    "473",
    "500",
    "273",
    "200",
    "No improvement for 200 epochs",
  ]) {
    assert.ok(stopHtml.includes(value), value);
  }
  assert.match(errHtml, /artifact file is missing/);
  assert.doesNotMatch(stopHtml, /artifact file is missing/);
});

test("all stop reasons have conservative Chinese labels in details and list", async () => {
  const { createRuntimeView, renderStopDetailsHtml } = await importJs("views/runtime.js");
  const dom = createFakeDom();
  try {
    const view = createRuntimeView();
    const reasons = {
      early_stopping: "提前停止（正常早停）",
      epochs_completed: "已跑完设定轮数",
      time_budget: "达到训练时长上限",
      completed_unknown: "已完成（具体原因未知）",
      provider_canceled: "Kaggle 已取消运行",
      user_canceled: "用户手动停止",
      training_failed: "训练失败",
      provider_failed: "Kaggle 执行失败",
      monitoring_timeout: "监控超时（结果未确认）",
      status_unavailable: "暂无法获取状态（未确认）",
      relay_failed: "Relay 处理失败，训练结果未确认",
    };
    for (const [reason, label] of Object.entries(reasons)) {
      const job = { job_id: reason, status: "complete", stop_details: { reason } };
      assert.ok(renderStopDetailsHtml(job).includes(`停止原因：${label}`));
      view.renderJobsTable([job]);
      assert.ok(dom.qs("jobsBody").innerHTML.includes(`停止记录：${label}`));
    }
  } finally {
    dom.restore();
  }
});

test("time limit is only a suspicion and cancellation alone supplies no cause", async () => {
  const { renderStopDetailsHtml } = await importJs("views/runtime.js");
  const job = {
    job_id: "canceled",
    status: "failed",
    stop_details: {
      reason: "provider_canceled",
      source: "provider_status",
      confidence: "inferred",
      provider_status: "CANCEL_ACKNOWLEDGED",
      suspected_reason: "time_limit",
    },
  };
  const withSuspected = renderStopDetailsHtml(job);
  assert.match(withSuspected, /疑似达到 Kaggle 运行时限（推测，未确认）/);
  assert.match(withSuspected, /推测（未确认）/);
  assert.match(withSuspected, /无法确定具体取消原因/);

  delete job.stop_details.suspected_reason;
  assert.doesNotMatch(renderStopDetailsHtml(job), /运行时限/);

  for (const reason of ["monitoring_timeout", "status_unavailable"]) {
    const html = renderStopDetailsHtml({ ...job, stop_details: { reason } });
    assert.match(html, /不能据此判定训练已停止或失败/);
    assert.match(html, /Relay 监控结果/);
  }
});

test("provider failure after training retains the training stop reason and export error", async () => {
  const { renderErrorSectionHtml, renderStopDetailsHtml } = await importJs("views/runtime.js");
  const job = {
    job_id: "export-failed",
    status: "failed",
    error: "ONNX export failed",
    stop_details: {
      reason: "provider_failed",
      training_reason: "epochs_completed",
      provider_status: "ERROR",
      confidence: "confirmed",
      source: "provider_status",
    },
  };
  const content = renderStopDetailsHtml(job);
  assert.match(content, /停止原因：Kaggle 执行失败/);
  assert.match(content, /训练阶段：已跑完设定轮数/);
  assert.match(content, /Kaggle 平台状态/);
  assert.match(content, /平台执行失败不代表训练本身失败/);
  assert.match(content, /ERROR/);
  assert.match(renderErrorSectionHtml(job), /ONNX export failed/);
  assert.doesNotMatch(content, /ONNX export failed|训练阶段：训练失败/);
});

test("missing or malformed stop details produce empty output without inventing reasons", async () => {
  const { renderStopDetailsHtml } = await importJs("views/runtime.js");
  for (const stop_details of [undefined, null, {}, [], "early_stopping", 1]) {
    assert.equal(renderStopDetailsHtml({ job_id: "older", status: "complete", stop_details }), "");
  }
  for (const reason of ["new_reason", "__proto__", "constructor", undefined]) {
    const content = renderStopDetailsHtml({
      job_id: "unknown",
      stop_details: {
        reason,
        confidence: "new_confidence",
        source: "constructor",
        epoch: null,
        epochs: "500",
        best_epoch: -1,
        patience: false,
        elapsed_seconds: Infinity,
      },
    });
    assert.match(content, /停止原因：停止原因未知/);
    assert.match(content, /确定程度.*未知/);
    assert.doesNotMatch(content, /正常早停|训练失败|运行时限|最佳轮次|已回报轮次|设定总轮数|早停等待轮数|已用时间/);
  }
});

test("stop details escape every supplied text field and preserve zero numeric values", async () => {
  const { renderStopDetailsHtml } = await importJs("views/runtime.js");
  const attack = '<img src=x onerror="alert(1)"><script>alert(1)</script>&';
  const stop_details = Object.fromEntries(
    ["reason", "training_reason", "source", "confidence", "message", "provider_status", "suspected_reason"].map(
      (key) => [key, attack]
    )
  );
  Object.assign(stop_details, { epoch: 0, best_epoch: 0, patience: 0, elapsed_seconds: 0 });
  const content = renderStopDetailsHtml({ job_id: "unsafe", status: "failed", stop_details });
  assert.doesNotMatch(content, /<img|<script/);
  assert.match(content, /&lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;/);
  assert.match(content, /已回报轮次.*0/);
  assert.match(content, /早停等待轮数.*0/);
  assert.match(content, /已用时间.*0 秒/);
});

test("overview loads uncapped counts and clears stale values on error", async () => {
  const { createRuntimeView } = await importJs("views/runtime.js");
  const dom = createFakeDom();
  try {
    let url;
    let shouldFail = false;
    const view = createRuntimeView({
      api: async (path) => {
        url = path;
        if (shouldFail) throw new Error("offline");
        return { total: 310, in_progress: 2, queued: 5, failed: 300, complete: 2, canceled: 1 };
      },
    });
    await view.loadOverview(0);
    assert.equal(url, "/v1/jobs/summary");
    assert.equal(dom.qs("failedCount").textContent, "300");
    assert.match(dom.qs("jobOverviewScope").textContent, /310/);

    shouldFail = true;
    await view.loadOverview(0);
    assert.equal(dom.qs("failedCount").textContent, "—");
    assert.match(dom.qs("jobOverviewScope").textContent, /暂不可用/);
  } finally {
    dom.restore();
  }
});

test("key permission prevents direct accounts page selection", async () => {
  const { normalizePage } = await importJs("domain.js");
  assert.equal(normalizePage("accounts", false), "runtime");
  assert.equal(normalizePage("users", false), "users");
  assert.equal(normalizePage("accounts", true), "accounts");
  assert.equal(normalizePage("invalid", true), "runtime");
});

test("receiving deadline errors have a clear failure summary", async () => {
  const { failureSummary } = await importJs("domain.js");
  assert.equal(
    failureSummary({
      status: "failed",
      error: "upload timed out: incomplete after 3 hours from job creation; submit a new job",
    }).title,
    "上传接收超时"
  );
});

test("reveal and copy are explicit and clear after 60 seconds", async () => {
  const { createUsersView } = await importJs("views/users.js");
  const dom = createFakeDom();
  const prevSetTimeout = global.setTimeout;
  const prevClearTimeout = global.clearTimeout;
  const timers = [];
  global.setTimeout = (fn, delay) => {
    timers.push({ fn, delay });
    return timers.length;
  };
  global.clearTimeout = () => {};

  try {
    let copied;
    let request;
    const view = createUsersView({
      api: async (url, options) => {
        request = { url, options };
        return { token: "fixture-secret" };
      },
      copyText: async (value) => {
        copied = value;
        return true;
      },
      toast: () => {},
    });
    await view.revealUserToken("user/a", true);
    assert.equal(request.url, "/v1/auth/relay-tokens/user%2Fa/reveal");
    assert.equal(request.options.method, "POST");
    assert.equal(request.options.cache, "no-store");
    assert.equal(copied, "fixture-secret");
    assert.equal(dom.qs("revealedTokenValue").value, "fixture-secret");
    assert.equal(dom.qs("revealedTokenBox").hidden, false);
    assert.equal(timers[0].delay, 60000);

    timers[0].fn();
    assert.equal(dom.qs("revealedTokenValue").value, "");
    assert.equal(dom.qs("revealedTokenBox").hidden, true);
  } finally {
    global.setTimeout = prevSetTimeout;
    global.clearTimeout = prevClearTimeout;
    dom.restore();
  }
});

test("failed clipboard offers manual selection; hiding clears the secret", async () => {
  const { createUsersView } = await importJs("views/users.js");
  const dom = createFakeDom();
  let selected = false;
  dom.qs("revealedTokenValue").select = () => {
    selected = true;
  };
  try {
    const view = createUsersView({
      api: async () => ({ token: "manual-secret" }),
      copyText: async () => false,
      toast: () => {},
    });
    await view.revealUserToken("user-a", true);
    assert.equal(selected, true);
    assert.match(dom.qs("userActionMessage").textContent, /手动复制/);
    view.clearRevealedToken();
    assert.equal(dom.qs("revealedTokenValue").value, "");
    assert.equal(dom.qs("revealedTokenBox").hidden, true);
  } finally {
    dom.restore();
  }
});

test("late reveal responses cannot repopulate after navigation, hide, or logout", async () => {
  const { createUsersView } = await importJs("views/users.js");
  const dom = createFakeDom();
  try {
    let finish;
    const view = createUsersView({
      api: () => new Promise((resolve) => { finish = resolve; }),
      toast: () => {},
    });
    const pending = view.revealUserToken("user-a");
    view.clearRevealedToken();
    finish({ token: "late-secret" });
    await pending;
    assert.equal(dom.qs("revealedTokenValue").value, "");
    assert.equal(dom.qs("revealedTokenBox").hidden, true);

    const mainSrc = fs.readFileSync(path.join(jsDir, "main.js"), "utf8");
    assert.match(mainSrc, /async function logout\(\) \{\s+usersView\.clearRevealedToken\(\)/);
    assert.match(mainSrc, /function setActivePage[^]*?usersView\.clearRevealedToken\(\)/);
    assert.match(mainSrc, /pagehide", \(\) => \{\s*usersView\.clearRevealedToken\(\);/);
  } finally {
    dom.restore();
  }
});

test("cancel deletion makes no request; conflict exposes exact owner task link", async () => {
  const { createUsersView } = await importJs("views/users.js");
  const { buildJobListParams } = await importJs("domain.js");
  const dom = createFakeDom();
  try {
    let calls = 0;
    const canceledView = createUsersView({
      confirm: async () => false,
      api: async () => { ++calls; },
      toast: () => {},
    });
    await canceledView.deleteRelayUser("user-a");
    assert.equal(calls, 0);

    const conflictView = createUsersView({
      confirm: async () => true,
      api: async () => {
        throw { detail: { code: "user_has_active_jobs", active_job_count: 3 } };
      },
      toast: () => {},
    });
    await conflictView.deleteRelayUser("user-a");
    const banner = dom.qs("userActionMessage");
    assert.match(banner.textContent, /3 个未结束任务/);
    const linkBtn = banner.children.find((child) => child.dataset?.userJobs);
    assert.equal(linkBtn.dataset.userJobs, "user-a");

    assert.equal(buildJobListParams({ owner: "user-a" }).get("owner"), "user-a");
    assert.equal(buildJobListParams({ owner: null }).has("owner"), false);
  } finally {
    dom.restore();
  }
});

test("successful deletion reloads users and rendering contains no raw token", async () => {
  const { createUsersView } = await importJs("views/users.js");
  const dom = createFakeDom();
  try {
    let reloaded = false;
    const view = createUsersView({
      confirm: async () => true,
      api: async (url, options) => {
        if (options?.method === "DELETE") return;
        reloaded = true;
        return { mode: "multi_key", can_manage_auth: true, can_view_keys: true, relay_tokens: [], kaggle_keys: [] };
      },
      toast: () => {},
    });
    await view.deleteRelayUser("user-a");
    assert.equal(reloaded, true);
    assert.match(dom.qs("userActionMessage").textContent, /已删除/);

    view.renderAuthConfig({
      mode: "multi_key",
      can_manage_auth: false,
      can_view_keys: false,
      relay_tokens: [{ id: "user-a", current: true, token: "never-render" }],
      kaggle_keys: [],
    });
    assert.match(dom.qs("usersList").innerHTML, /复制 Token/);
    assert.doesNotMatch(dom.qs("usersList").innerHTML, /never-render|data-delete-user/);
    assert.equal(dom.qs("revealedTokenValue").value, "");
  } finally {
    dom.restore();
  }
});

test("only the top dialog traps Tab and handles Escape, then restores the opener", async () => {
  const { activateLayer, deactivateLayer } = await importJs("ui.js");
  const listeners = new Map();
  const page = { inert: false };
  const doc = {
    activeElement: null,
    querySelectorAll: () => [page],
    addEventListener: (name, callback) => listeners.set(name, callback),
    removeEventListener: (name) => listeners.delete(name),
  };
  const element = (parent) => ({
    inert: false,
    tabIndex: 0,
    isConnected: true,
    matches: () => false,
    getClientRects: () => [{}],
    closest(selector) {
      return selector === "[hidden], [inert]" && (this.inert || parent?.inert) ? this : null;
    },
    focus() { doc.activeElement = this; },
    setAttribute() {},
  });
  const panel = () => {
    const node = element();
    const buttons = [element(node), element(node)];
    node.contains = (child) => buttons.includes(child);
    node.querySelectorAll = () => buttons;
    return { node, buttons };
  };
  const previousDocument = global.document;
  const previousComputedStyle = global.getComputedStyle;
  global.document = doc;
  global.getComputedStyle = () => ({ visibility: "visible" });
  const drawer = panel();
  const confirm = panel();
  const opener = element(page);
  const press = (key, shiftKey = false) => {
    let prevented = false;
    listeners.get("keydown")({
      key, shiftKey, stopPropagation() {}, preventDefault() { prevented = true; },
    });
    assert.equal(prevented, true);
  };

  try {
    opener.focus();
    activateLayer(drawer.node, { onEscape: () => deactivateLayer(drawer.node) });
    assert.equal(doc.activeElement, drawer.buttons[0]);
    assert.equal(page.inert, true);
    activateLayer(confirm.node, { onEscape: () => deactivateLayer(confirm.node) });
    assert.equal(drawer.node.inert, true);
    assert.equal(doc.activeElement, confirm.buttons[0]);
    press("Tab", true);
    assert.equal(doc.activeElement, confirm.buttons[1]);
    press("Tab");
    assert.equal(doc.activeElement, confirm.buttons[0]);
    press("Escape");
    assert.equal(drawer.node.inert, false);
    assert.equal(page.inert, true);
    assert.equal(doc.activeElement, drawer.buttons[0]);
    press("Escape");
    assert.equal(page.inert, false);
    assert.equal(doc.activeElement, opener);
    assert.equal(listeners.has("keydown"), false);
  } finally {
    deactivateLayer(confirm.node);
    deactivateLayer(drawer.node);
    global.document = previousDocument;
    global.getComputedStyle = previousComputedStyle;
  }
});

test("leaving the runtime page cancels pending deletion from the list or drawer", async () => {
  const { createRuntimeView } = await importJs("views/runtime.js");
  const dom = createFakeDom();
  const first = { job_id: "first-completed-run", status: "failed" };
  const second = { job_id: "second-completed-run", status: "failed" };
  const confirmations = [];
  const deletes = [];
  const view = createRuntimeView({
    api: async (url, options) => {
      if (options?.method === "DELETE") {
        deletes.push(url);
        return;
      }
      if (url === "/v1/jobs/summary") return { total: 1 };
      assert.match(url, /^\/v1\/jobs\?/);
      return [first];
    },
    confirm: ({ signal }) => new Promise((resolve) => {
      const entry = { result: undefined };
      entry.finish = (ok) => {
        entry.result = ok;
        resolve(ok);
      };
      signal.addEventListener("abort", () => entry.finish(false), { once: true });
      confirmations.push(entry);
    }),
    toast() {},
  });
  view.state.jobsCache = [first, second];

  try {
    for (const drawerOpen of [false, true]) {
      view.state.drawerOpen = drawerOpen;
      view.state.selectedJobId = drawerOpen ? first.job_id : "";
      view.state.lastDetailJob = drawerOpen ? first : null;
      const pending = view.deleteJob(first.job_id);
      const confirmation = confirmations.at(-1);
      assert.equal(confirmation.result, undefined);
      view.leave();
      await pending;
      assert.equal(confirmation.result, false);
      assert.equal(view.state.drawerOpen, false);
      assert.deepEqual(deletes, []);
    }

    const pending = view.deleteJob(second.job_id);
    await view.deleteJob(second.job_id);
    assert.equal(confirmations.length, 3);
    confirmations.at(-1).finish(true);
    await pending;
    assert.deepEqual(deletes, [`/v1/jobs/${second.job_id}`]);
  } finally {
    dom.restore();
  }
});

require("./runtime_ui_accounts_cases.cjs")({ importJs, createFakeDom });
require("./runtime_ui_runtime_cases.cjs")({ test, assert, importJs, createFakeDom });
require("./runtime_ui_users_cases.cjs")({ test, assert, importJs, createFakeDom });
