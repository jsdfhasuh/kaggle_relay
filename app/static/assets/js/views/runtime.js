import { api as defaultApi } from "../api.js";
import {
  artifactFilename,
  buildJobListParams,
  cacheState,
  canCancelJob,
  canDeleteJob,
  canRestartDatasetRecheck,
  datasetRecheckText,
  datasetUnavailableLabel,
  describeStopDetails,
  downloadReason,
  failureSummary,
  jobProgress,
  statusLabel,
  statusMeta,
  stopDetails,
  stopReasonLabel,
} from "../domain.js";
import { clampProgress, escapeHtml, fmtBytes, fmtShortTime, fmtTimestamp, shortId } from "../format.js";
import { activateLayer, confirmDialog, copyText, deactivateLayer, qs, renderStatusPill, toast } from "../ui.js";

export function renderProgressHtml(job) {
  const progress = jobProgress(job);
  const parts = [];
  if (progress.percent !== null) {
    const pct = Math.round(progress.percent);
    parts.push(`
      <div class="progress-block">
        <div class="progress-meta">
          <span>${escapeHtml(progress.text || progress.scope)}</span>
          <span class="num">${pct}%</span>
        </div>
        <div class="progress-track" role="progressbar" aria-label="${escapeHtml(progress.scope)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${progress.percent}">
          <div class="progress-fill" style="width:${progress.percent}%"></div>
        </div>
      </div>
    `);
  } else if (progress.text) {
    parts.push(`<div class="status-note">${escapeHtml(progress.text)}</div>`);
  }
  return parts.join("");
}

export function renderStopDetailsHtml(job) {
  const info = describeStopDetails(job);
  if (!info) return "";

  const notesHtml = info.notes
    .map((line) => `<div class="callout-text">${escapeHtml(line)}</div>`)
    .join("");
  const explainHtml = info.explanations
    .map((line) => `<p class="callout-text">${escapeHtml(line)}</p>`)
    .join("");
  const diagRows = info.diagnostics
    .map(
      ({ label, value }) =>
        `<div class="kv-row"><span class="kv-key">${escapeHtml(label)}：</span><span class="wrap">${escapeHtml(value)}</span></div>`
    )
    .join("");

  return `
    <div class="callout">
      <div class="callout-title">停止原因：${escapeHtml(info.headline)}</div>
      ${notesHtml}
      ${explainHtml}
      <details class="disclosure">
        <summary>诊断详情</summary>
        <div class="disclosure-body kv-list">${diagRows}</div>
      </details>
    </div>
  `;
}

export function renderErrorSectionHtml(job) {
  const cancelText = job.cancel_requested
    ? `已请求停止${job.cancel_requested_at ? `（${fmtTimestamp(job.cancel_requested_at)}）` : ""}${job.cancel_reason ? `：${job.cancel_reason}` : ""}`
    : "";
  if (!job.error && !cancelText) return "";

  const summary = failureSummary(job);
  const parts = [];
  if (cancelText) {
    parts.push(`
      <div class="callout warn">
        <div class="callout-title">停止请求</div>
        <p class="callout-text wrap">${escapeHtml(cancelText)}</p>
      </div>
    `);
  }
  if (job.error) {
    parts.push(`
      <div class="callout bad">
        <div class="callout-title">${escapeHtml(summary.recognized ? summary.title : "错误信息")}</div>
        ${summary.suggestion ? `<p class="callout-text">${escapeHtml(summary.suggestion)}</p>` : ""}
        <pre class="code-block">${escapeHtml(job.error)}</pre>
      </div>
    `);
  }
  return parts.join("");
}

export function renderArtifactCellHtml(job, downloadingJobs) {
  const jobId = escapeHtml(job.job_id);
  const lines = [];

  if (job.can_download) {
    const downloading = downloadingJobs.has(job.job_id);
    lines.push(`
      <button class="btn btn-soft btn-sm" type="button" data-job-download="${jobId}" ${downloading ? "disabled" : ""}>
        ${downloading ? "下载中…" : `下载结果${job.artifact_size != null ? ` (${escapeHtml(fmtBytes(job.artifact_size))})` : ""}`}
      </button>
    `);
  } else {
    lines.push(`<span class="artifact-muted">${escapeHtml(downloadReason(job))}</span>`);
  }

  if (job.can_download_dataset) {
    lines.push(
      `<a class="artifact-link" href="/v1/jobs/${encodeURIComponent(job.job_id)}/dataset.zip" download data-stop-row>提交包 · ${escapeHtml(fmtBytes(job.dataset_size))}</a>`
    );
  } else if (job.dataset_download_unavailable_code) {
    const unavailable = datasetUnavailableLabel(job.dataset_download_unavailable_code);
    lines.push(
      `<span class="artifact-muted" title="${escapeHtml(unavailable.detail)}">${escapeHtml(unavailable.short)}</span>`
    );
  }

  return `<div class="artifact-stack">${lines.join("")}</div>`;
}

export function createRuntimeView(deps = {}) {
  const api = deps.api || defaultApi;
  const confirmFn = deps.confirm || confirmDialog;
  const notify = deps.toast || toast;
  let detailRequestVersion = 0;
  let pendingDeleteConfirmation = null;

  const state = {
    jobsCache: [],
    selectedJobId: "",
    drawerOpen: false,
    ownerFilter: null,
    jobsRequestVersion: 0,
    searchTimer: null,
    downloadingJobs: new Set(),
    deletingJobs: new Set(),
    lastDetailJob: null,
  };

  function jobRows() {
    return Array.from(qs("jobsBody")?.querySelectorAll?.("[data-job-row]") || []);
  }

  function jobRow(jobId) {
    return jobRows().find((row) => row.dataset.jobRow === jobId);
  }

  function syncSelectedRow() {
    for (const row of jobRows()) {
      const selected = state.drawerOpen && row.dataset.jobRow === state.selectedJobId;
      row.classList.toggle("is-selected", selected);
      row.querySelector("[data-job-detail]")?.setAttribute("aria-expanded", String(selected));
    }
  }

  function getListParams() {
    return buildJobListParams({
      limit: qs("limitSelect")?.value || 50,
      status: qs("statusSelect")?.value || "all",
      search: qs("jobSearch")?.value || "",
      owner: state.ownerFilter,
    });
  }

  function syncFilterUI() {
    const currentStatus = qs("statusSelect")?.value || "all";
    document.querySelectorAll("[data-status-filter]").forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.dataset.statusFilter === currentStatus));
    });

    const chip = qs("ownerFilterChip");
    const label = qs("ownerFilterLabel");
    if (chip && label) {
      const hasOwner = state.ownerFilter !== null && state.ownerFilter !== "";
      chip.hidden = !hasOwner;
      label.textContent = hasOwner ? `用户：${state.ownerFilter}` : "";
    }
  }

  function renderJobsTable(jobs) {
    const tbody = qs("jobsBody");
    if (!tbody) return;
    const focused = document.activeElement;
    const focusedId = focused?.closest?.("[data-job-row]")?.dataset.jobRow;
    const focusSelector = [
      "[data-job-detail]", "[data-job-cancel]", "[data-job-delete]",
      "[data-job-download]", "[data-dataset-recheck]", "a[data-stop-row]",
    ].find((selector) => focused?.matches?.(selector));

    if (!jobs.length) {
      tbody.innerHTML = `
        <tr class="empty-row">
          <td colspan="6">
            <div class="empty-state">
              <div class="empty-state-title">没有符合条件的任务</div>
              <div class="empty-state-desc">尝试切换状态筛选或清空搜索关键词</div>
            </div>
          </td>
        </tr>
      `;
      if (focusedId) qs("refreshButton")?.focus({ preventScroll: true });
      return;
    }

    tbody.innerHTML = jobs
      .map((job, index) => {
        const jobId = escapeHtml(job.job_id);
        const meta = statusMeta(job.status);
        const progress = jobProgress(job);
        const cache = cacheState(job);
        const stop = stopDetails(job);
        const recheckOrQueue = datasetRecheckText(job) || job.queue_reason || "";
        const isSelected = state.drawerOpen && job.job_id === state.selectedJobId;
        const name = job.display_name || job.kernel_ref?.split("/").pop() || "未命名训练任务";
        const taskTitle = job.display_name ? [name, job.kernel_ref].filter(Boolean).join("\n") : job.kernel_ref;

        const secondaryNotes = [];
        if (stop) {
          secondaryNotes.push(
            `<div class="status-note">停止记录：${escapeHtml(stopReasonLabel(stop.reason))}</div>`
          );
        }
        if (job.error || job.status === "failed") {
          const err = failureSummary(job);
          secondaryNotes.push(
            `<div class="status-note is-error" title="${escapeHtml(job.error)}">${escapeHtml(err.title)}</div>`
          );
        }
        if (recheckOrQueue) {
          secondaryNotes.push(
            `<div class="status-note" title="${escapeHtml(recheckOrQueue)}">${escapeHtml(recheckOrQueue)}</div>`
          );
        }

        const actions = [];
        if (canRestartDatasetRecheck(job)) {
          actions.push(
            `<button class="btn btn-soft btn-sm" type="button" data-dataset-recheck="${jobId}">恢复核验</button>`
          );
        }
        if (canCancelJob(job)) {
          actions.push(
            `<button class="btn btn-secondary btn-sm" type="button" data-job-cancel="${jobId}">停止</button>`
          );
        }
        if (canDeleteJob(job)) {
          const deleting = state.deletingJobs.has(job.job_id);
          actions.push(
            `<button class="btn btn-danger btn-sm" type="button" data-job-delete="${jobId}" ${deleting ? "disabled" : ""}>${deleting ? "删除中" : "删除"}</button>`
          );
        }
        return `
          <tr class="${isSelected ? "is-selected" : ""}" data-job-row="${jobId}">
            <td class="col-task">
              <div class="task-title-row">
                <button class="task-name" type="button" data-job-detail="${jobId}" aria-haspopup="dialog"
                  aria-controls="jobDrawer" aria-expanded="${isSelected}" title="${escapeHtml(taskTitle)}">${escapeHtml(name)}</button>
                ${index === 0 ? '<span class="tag ok">最新</span>' : ""}
              </div>
              <div class="task-sub">
                <span class="task-dataset" title="${escapeHtml(job.dataset_ref)}">${escapeHtml(job.dataset_ref || "-")}</span>
                <span class="task-id mono" title="${jobId}">${escapeHtml(shortId(job.job_id))}</span>
              </div>
            </td>
            <td class="col-status">
              <div class="status-stack">
                ${renderStatusPill(meta.tone, progress.stage, meta.live)}
                ${renderProgressHtml(job)}
                ${secondaryNotes.join("")}
              </div>
            </td>
            <td class="col-account">
              <div class="account-cell-stack">
                <span class="account-key-name mono">${escapeHtml(job.kaggle_key_id || "legacy")}</span>
                <span class="tag ${cache.tone === "ok" ? "ok" : cache.tone === "warn" ? "warn" : ""}">${escapeHtml(cache.label)}</span>
              </div>
            </td>
            <td class="col-artifact">${renderArtifactCellHtml(job, state.downloadingJobs)}</td>
            <td class="col-time num" title="${escapeHtml(fmtTimestamp(job.created_at))}">${escapeHtml(fmtShortTime(job.created_at))}</td>
            <td class="col-actions"><div class="row-actions">${actions.join("")}</div></td>
          </tr>
        `;
      })
      .join("");

    if (focusedId) {
      const row = jobRow(focusedId);
      const action = focusSelector && row?.querySelector(focusSelector);
      const button = action && !action.disabled ? action : row?.querySelector("[data-job-detail]");
      (button || qs("refreshButton"))?.focus({ preventScroll: true });
    }
  }

  function renderDetailDrawer(job) {
    const preserveReading = state.drawerOpen && state.lastDetailJob?.job_id === job.job_id;
    state.lastDetailJob = job;

    const drawer = qs("jobDrawer");
    const bodyEl = qs("drawerBody");
    const disclosureSelectors = ["#detailStop details", "#detailRaw"];
    const openDisclosures = preserveReading
      ? disclosureSelectors.filter((selector) => bodyEl?.querySelector?.(selector)?.open)
      : [];
    const bodyScroll = preserveReading ? bodyEl?.scrollTop || 0 : 0;
    const innerScroll = preserveReading
      ? ["#detailLogs", "#jobDetail", "#detailError .code-block"].map((selector) => {
          const el = bodyEl?.querySelector?.(selector);
          return { selector, top: el?.scrollTop || 0, left: el?.scrollLeft || 0 };
        })
      : [];
    const focused = document.activeElement;
    const focusSelector = preserveReading && [
      "[data-copy-value]", "[data-job-download]", "a[download]", "[data-dataset-recheck]",
      "[data-job-cancel]", "[data-job-delete]", "#detailStop summary", "[data-copy-logs]",
      "#detailLogs", "#detailRaw summary", "[data-copy-json]", "#jobDetail", "#detailError .code-block",
    ].find((selector) => focused && focused === drawer?.querySelector?.(selector));

    const meta = statusMeta(job.status);
    const progress = jobProgress(job);
    const name = job.display_name || job.kernel_ref?.split("/").pop() || "训练任务详情";
    const jobId = escapeHtml(job.job_id);

    const titleEl = qs("drawerTitle");
    if (titleEl) titleEl.textContent = name;

    const subEl = qs("drawerSubtitle");
    if (subEl) {
      subEl.innerHTML = `
        ${renderStatusPill(meta.tone, progress.stage, meta.live)}
        <span class="mono">${jobId}</span>
        <button class="btn btn-ghost btn-sm" type="button" data-copy-value="${jobId}">复制 ID</button>
      `;
    }

    const actions = [];
    if (job.can_download) {
      const downloading = state.downloadingJobs.has(job.job_id);
      actions.push(
        `<button class="btn btn-accent btn-sm" type="button" data-job-download="${jobId}" ${downloading ? "disabled" : ""}>${downloading ? "下载中…" : `下载训练结果 (${escapeHtml(fmtBytes(job.artifact_size))})`}</button>`
      );
    }
    if (job.can_download_dataset) {
      actions.push(
        `<a class="btn btn-secondary btn-sm" href="/v1/jobs/${encodeURIComponent(job.job_id)}/dataset.zip" download>下载提交包 (${escapeHtml(fmtBytes(job.dataset_size))})</a>`
      );
    }
    if (canRestartDatasetRecheck(job)) {
      actions.push(
        `<button class="btn btn-soft btn-sm" type="button" data-dataset-recheck="${jobId}">重新开始核验</button>`
      );
    }
    if (canCancelJob(job)) {
      actions.push(
        `<button class="btn btn-secondary btn-sm" type="button" data-job-cancel="${jobId}">停止任务</button>`
      );
    }
    if (canDeleteJob(job)) {
      const deleting = state.deletingJobs.has(job.job_id);
      actions.push(
        `<button class="btn btn-danger btn-sm" type="button" data-job-delete="${jobId}" ${deleting ? "disabled" : ""}>${deleting ? "删除中…" : "删除记录"}</button>`
      );
    }

    const artifactText = job.can_download
      ? `${artifactFilename(job)} · ${fmtBytes(job.artifact_size)}`
      : downloadReason(job);
    const recheckText = datasetRecheckText(job);
    const logs = job.recent_logs || [];
    const rawJson = JSON.stringify(job, null, 2);

    const stopHtml = renderStopDetailsHtml(job);
    const errorHtml = renderErrorSectionHtml(job);

    if (bodyEl) {
      bodyEl.innerHTML = `
        ${actions.length ? `<div class="drawer-actions">${actions.join("")}</div>` : ""}

        <div class="info-grid">
          <div class="info-item">
            <div class="info-label">训练与阶段进度</div>
            <div class="info-value">
              ${renderProgressHtml(job) || escapeHtml(progress.stage)}
              ${recheckText ? `<div class="status-note">${escapeHtml(recheckText)}</div>` : ""}
              <div class="field-hint num" style="margin-top:4px">Relay 流程进度：${Math.round(clampProgress(job.progress))}%（非训练进度）</div>
            </div>
          </div>
          <div class="info-item">
            <div class="info-label">训练产物</div>
            <div class="info-value">${escapeHtml(artifactText)}</div>
          </div>
          <div class="info-item">
            <div class="info-label">Kaggle 账号</div>
            <div class="info-value mono">${escapeHtml(job.kaggle_key_id || "legacy")}</div>
          </div>
          <div class="info-item">
            <div class="info-label">数据集</div>
            <div class="info-value">${escapeHtml(job.dataset_ref || "-")}</div>
          </div>
          <div class="info-item">
            <div class="info-label">Kaggle Notebook</div>
            <div class="info-value">${escapeHtml(job.kernel_ref || "-")}</div>
          </div>
          <div class="info-item">
            <div class="info-label">创建时间</div>
            <div class="info-value num">${escapeHtml(fmtTimestamp(job.created_at))}</div>
          </div>
          <div class="info-item">
            <div class="info-label">最近更新</div>
            <div class="info-value num">${escapeHtml(fmtTimestamp(job.updated_at))}</div>
          </div>
        </div>

        <div id="detailStop" ${stopHtml ? "" : "hidden"}>${stopHtml}</div>
        <div id="detailError" ${errorHtml ? "" : "hidden"}>${errorHtml}</div>

        <div class="section-block">
          <div class="section-head">
            <h3 class="section-label">最近日志 (${logs.length})</h3>
            ${logs.length ? `<button class="btn btn-ghost btn-sm" type="button" data-copy-logs>复制日志</button>` : ""}
          </div>
          <ul id="detailLogs" class="log-box" tabindex="0" aria-label="最近日志">
            ${logs.length ? logs.map((line) => `<li>${escapeHtml(line)}</li>`).join("") : "<li>暂无日志</li>"}
          </ul>
        </div>

        <details id="detailRaw" class="disclosure">
          <summary>原始任务数据 (JSON)</summary>
          <div class="disclosure-body">
            <div style="display:flex;justify-content:flex-end;margin-bottom:8px">
              <button class="btn btn-secondary btn-sm" type="button" data-copy-json>复制 JSON</button>
            </div>
            <pre id="jobDetail" class="code-block" tabindex="0" aria-label="原始任务数据">${escapeHtml(rawJson)}</pre>
          </div>
        </details>
      `;

      for (const selector of openDisclosures) {
        const disclosure = bodyEl.querySelector(selector);
        if (disclosure) disclosure.open = true;
      }
      for (const { selector, top, left } of innerScroll) {
        const el = bodyEl.querySelector?.(selector);
        if (el) {
          el.scrollTop = top;
          el.scrollLeft = left;
        }
      }
      bodyEl.scrollTop = bodyScroll;
    }
    if (focusSelector) {
      const nextFocus = drawer.querySelector(focusSelector);
      (nextFocus && !nextFocus.disabled ? nextFocus : drawer.querySelector("[data-drawer-close]"))
        ?.focus({ preventScroll: true });
    }
  }

  function openDrawer(trigger) {
    if (state.drawerOpen) return;
    state.drawerOpen = true;
    qs("jobDrawerBackdrop")?.classList.add("is-open");
    const drawer = qs("jobDrawer");
    if (drawer) {
      const jobId = state.selectedJobId;
      drawer.inert = false;
      drawer.classList.add("is-open");
      drawer.setAttribute("aria-hidden", "false");
      activateLayer(drawer, {
        initialFocus: drawer.querySelector?.("[data-drawer-close]"),
        returnFocus: trigger || jobRow(jobId)?.querySelector("[data-job-detail]"),
        returnFocusFallback: () => jobRow(jobId)?.querySelector("[data-job-detail]") || qs("refreshButton"),
        onEscape: closeDrawer,
      });
    }
    syncSelectedRow();
  }

  function closeDrawer() {
    ++detailRequestVersion;
    state.selectedJobId = "";
    state.lastDetailJob = null;
    if (!state.drawerOpen) return;
    state.drawerOpen = false;
    qs("jobDrawerBackdrop")?.classList.remove("is-open");
    const drawer = qs("jobDrawer");
    if (drawer) {
      drawer.classList.remove("is-open");
      drawer.inert = true;
      deactivateLayer(drawer);
      drawer.setAttribute("aria-hidden", "true");
    }
    syncSelectedRow();
  }

  function leave() {
    ++state.jobsRequestVersion;
    clearTimeout(state.searchTimer);
    closeDrawer();
    pendingDeleteConfirmation?.abort();
    pendingDeleteConfirmation = null;
  }

  async function loadOverview(version) {
    const fields = {
      in_progress: "inProgressCount",
      queued: "queuedCount",
      failed: "failedCount",
      complete: "completeCount",
    };
    try {
      const counts = await api("/v1/jobs/summary");
      if (version !== state.jobsRequestVersion) return;
      for (const [key, id] of Object.entries(fields)) {
        const el = qs(id);
        if (el) el.textContent = String(counts[key]);
      }
      const scope = qs("jobOverviewScope");
      if (scope) {
        const canceledNote = counts.canceled ? `，含 ${counts.canceled} 条已取消` : "";
        scope.textContent = `全部任务共 ${counts.total} 条${canceledNote}`;
      }
    } catch (_) {
      if (version !== state.jobsRequestVersion) return;
      for (const id of Object.values(fields)) {
        const el = qs(id);
        if (el) el.textContent = "—";
      }
      const scope = qs("jobOverviewScope");
      if (scope) scope.textContent = "统计暂不可用";
    }
  }

  async function loadJobDetail(jobId, { open = true, trigger } = {}) {
    if (state.deletingJobs.has(jobId)) return;
    if (open && state.selectedJobId !== jobId) {
      state.selectedJobId = jobId;
      state.lastDetailJob = null;
      if (state.drawerOpen) {
        qs("drawerTitle").textContent = "正在加载任务详情…";
        qs("drawerSubtitle").textContent = jobId;
        qs("drawerBody").textContent = "";
        syncSelectedRow();
      }
    }
    const version = ++detailRequestVersion;
    const isCurrent = () =>
      version === detailRequestVersion && state.selectedJobId === jobId &&
      !state.deletingJobs.has(jobId) && (open || state.drawerOpen);
    let data;
    try {
      data = await api(`/v1/jobs/${encodeURIComponent(jobId)}`);
    } catch (error) {
      if (!isCurrent()) return;
      if (error.status === 404) {
        closeDrawer();
        notify("任务不存在或当前已不可访问", { error: true });
        return;
      }
      if (!open) throw error;
      if (!state.lastDetailJob) closeDrawer();
      notify(`加载任务详情失败：${error.message || String(error)}`, { error: true });
      return;
    }
    if (!isCurrent() || data.job_id !== jobId) return;
    renderDetailDrawer(data);
    if (open) openDrawer(trigger);
  }

  async function loadJobs() {
    const version = ++state.jobsRequestVersion;
    const params = getListParams();
    const selectedJobId = state.selectedJobId;
    syncFilterUI();

    await Promise.all([
      loadJobList(params, version),
      loadOverview(version),
      state.drawerOpen && state.lastDetailJob?.job_id === selectedJobId
        ? loadJobDetail(selectedJobId, { open: false })
        : undefined,
    ]);
  }

  async function loadJobList(params, version) {
    const jobs = await api(`/v1/jobs?${params}`);
    if (version !== state.jobsRequestVersion) return;

    state.jobsCache = jobs;
    const limit = Number(params.get("limit"));
    const summaryEl = qs("jobListSummary");
    if (summaryEl) {
      summaryEl.textContent =
        jobs.length === limit
          ? `显示最近 ${jobs.length} 条（已达上限，可调大条数或缩小筛选）`
          : `共显示 ${jobs.length} 条`;
    }
    const refreshEl = qs("lastRefreshText");
    if (refreshEl) refreshEl.textContent = new Date().toLocaleTimeString();

    renderJobsTable(jobs);
  }

  function setDownloading(jobId, active) {
    if (active) state.downloadingJobs.add(jobId);
    else state.downloadingJobs.delete(jobId);
    renderJobsTable(state.jobsCache);
    if (state.drawerOpen && state.lastDetailJob?.job_id === jobId) {
      renderDetailDrawer(state.lastDetailJob);
    }
  }

  async function downloadArtifacts(jobId) {
    const job = state.lastDetailJob?.job_id === jobId
      ? state.lastDetailJob
      : state.jobsCache.find((item) => item.job_id === jobId) || {};
    setDownloading(jobId, true);
    try {
      const response = await fetch(`/v1/jobs/${encodeURIComponent(jobId)}/artifacts.zip`, {
        credentials: "same-origin",
      });
      if (response.status === 401) {
        window.location.href = "/login";
        return;
      }
      if (!response.ok) {
        let detail = await response.text();
        try {
          const data = JSON.parse(detail);
          detail = data.detail || detail;
        } catch (_) {}
        notify(`下载失败：${detail}`, { error: true });
        await loadJobs();
        return;
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = artifactFilename({ ...job, job_id: jobId });
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (error) {
      notify(`下载失败：${error.message || String(error)}`, { error: true });
    } finally {
      setDownloading(jobId, false);
    }
  }

  async function cancelJob(jobId, button) {
    const previousText = button?.textContent || "停止";
    if (button) {
      button.disabled = true;
      button.textContent = "停止中…";
    }
    try {
      const data = await api(`/v1/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      if (state.drawerOpen && state.selectedJobId === jobId) renderDetailDrawer(data);
      notify("已发送停止请求");
      await loadJobs();
    } catch (error) {
      notify(`停止失败：${error.message || String(error)}`, { error: true });
      if (button) {
        button.disabled = false;
        button.textContent = previousText;
      }
    }
  }

  async function restartDatasetRecheck(jobId, button) {
    const ok = await confirmFn({
      title: "重新开始数据集核验？",
      description: "不会重新上传提交包；核验通过后将继续原有训练任务。",
      confirmText: "开始核验",
    });
    if (!ok) return;

    const previousText = button?.textContent || "恢复核验";
    if (button) {
      button.disabled = true;
      button.textContent = "恢复中…";
    }
    try {
      const data = await api(`/v1/jobs/${encodeURIComponent(jobId)}/complete?restart_recheck=true`, {
        method: "POST",
      });
      if (state.drawerOpen && state.selectedJobId === jobId) renderDetailDrawer(data);
      notify("已重新启动核验");
      await loadJobs();
    } catch (error) {
      notify(`恢复核验失败：${error.message || String(error)}`, { error: true });
      if (button) {
        button.disabled = false;
        button.textContent = previousText;
      }
    }
  }

  async function deleteJob(jobId) {
    const job = state.lastDetailJob?.job_id === jobId
      ? state.lastDetailJob
      : state.jobsCache.find((item) => item.job_id === jobId);
    if (!job || !canDeleteJob(job) || state.deletingJobs.has(jobId) || pendingDeleteConfirmation) return;

    const confirmation = new AbortController();
    pendingDeleteConfirmation = confirmation;
    try {
      const ok = await confirmFn({
        title: `删除${statusLabel(job.status)}任务？`,
        description: `将永久移除「${job.display_name || job.kernel_ref || "未命名训练任务"}」（任务 ID：${jobId}）在 Relay 中的记录、日志及本地产物，Kaggle 云端内容不受影响。`,
        confirmText: "确认删除",
        danger: true,
        signal: confirmation.signal,
      });
      if (!ok || confirmation.signal.aborted) return;
    } finally {
      if (pendingDeleteConfirmation === confirmation) pendingDeleteConfirmation = null;
    }

    state.deletingJobs.add(jobId);
    ++state.jobsRequestVersion;
    renderJobsTable(state.jobsCache);
    try {
      await api(`/v1/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
      ++state.jobsRequestVersion;
      state.jobsCache = state.jobsCache.filter((item) => item.job_id !== jobId);
      if (state.selectedJobId === jobId) closeDrawer();
      notify("任务已删除");
    } catch (error) {
      notify(`删除失败：${error.message || String(error)}`, { error: true });
    } finally {
      state.deletingJobs.delete(jobId);
      renderJobsTable(state.jobsCache);
    }
    await loadJobs();
  }

  function setOwnerFilter(owner) {
    state.ownerFilter = owner;
    const search = qs("jobSearch");
    const status = qs("statusSelect");
    if (search) search.value = "";
    if (status) status.value = "all";
    syncFilterUI();
  }

  function handleSearchInput() {
    ++state.jobsRequestVersion;
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => loadJobs().catch(console.error), 260);
  }

  function handleStatusCardClick(filterValue) {
    const select = qs("statusSelect");
    if (!select) return;
    select.value = select.value === filterValue ? "all" : filterValue;
    const search = qs("jobSearch");
    if (search) search.value = "";
    clearTimeout(state.searchTimer);
    loadJobs().catch(console.error);
  }

  async function handleCopyClick(target) {
    if (target.closest("[data-copy-logs]") && state.lastDetailJob) {
      const ok = await copyText((state.lastDetailJob.recent_logs || []).join("\n"));
      notify(ok ? "日志已复制" : "复制失败", { error: !ok });
      return true;
    }
    if (target.closest("[data-copy-json]") && state.lastDetailJob) {
      const ok = await copyText(JSON.stringify(state.lastDetailJob, null, 2));
      notify(ok ? "JSON 已复制" : "复制失败", { error: !ok });
      return true;
    }
    const copyVal = target.closest("[data-copy-value]");
    if (copyVal) {
      const ok = await copyText(copyVal.dataset.copyValue || "");
      notify(ok ? "已复制" : "复制失败", { error: !ok });
      return true;
    }
    return false;
  }

  return {
    state,
    getListParams,
    loadJobs,
    loadOverview,
    loadJobDetail,
    renderJobsTable,
    renderDetailDrawer,
    openDrawer,
    closeDrawer,
    leave,
    downloadArtifacts,
    cancelJob,
    restartDatasetRecheck,
    deleteJob,
    setOwnerFilter,
    handleSearchInput,
    handleStatusCardClick,
    handleCopyClick,
  };
}
