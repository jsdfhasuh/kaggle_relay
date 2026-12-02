import { api as defaultApi } from "../api.js";
import { escapeHtml, fmtHours } from "../format.js";
import { openModal, qs, renderStatusPill, toast } from "../ui.js";

function quotaFor(account, resource) {
  const items = account.quota?.accelerators || [];
  return items.find((item) => item.resource === resource) || null;
}

function renderQuotaBox(account, resource) {
  const quota = account.quota || {};
  const item = quotaFor(account, resource);

  if (!quota.available) {
    return `
      <div class="quota-box">
        <div class="quota-head"><span>${escapeHtml(resource)}</span></div>
        <div class="quota-remain" style="font-size:14px;color:var(--ink-muted)">不可用</div>
        <div class="quota-sub wrap">${escapeHtml(quota.error || "暂无法读取配额")}</div>
      </div>
    `;
  }

  if (!item) {
    return `
      <div class="quota-box">
        <div class="quota-head"><span>${escapeHtml(resource)}</span></div>
        <div class="quota-remain" style="font-size:14px;color:var(--ink-muted)">无数据</div>
        <div class="quota-sub">Kaggle 未返回该项配额</div>
      </div>
    `;
  }

  const used = Number(item.used_hours || 0);
  const total = Number(item.total_hours || 0);
  const percent = total > 0 ? Math.max(0, Math.min(100, (used / total) * 100)) : 0;
  const fillTone = percent >= 95 ? "bad" : percent >= 80 ? "warn" : "";

  return `
    <div class="quota-box">
      <div class="quota-head">
        <span>${escapeHtml(resource)}</span>
        <span class="num">${Math.round(percent)}%</span>
      </div>
      <div class="quota-remain num">${escapeHtml(fmtHours(item.remaining_hours))} <span style="font-size:12px;font-weight:400;color:var(--ink-muted)">剩余</span></div>
      <div class="progress-track">
        <div class="progress-fill ${fillTone}" style="width:${percent}%"></div>
      </div>
      <div class="quota-sub num">已用 ${escapeHtml(fmtHours(item.used_hours))} / 共 ${escapeHtml(fmtHours(item.total_hours))}</div>
    </div>
  `;
}

function renderAccountCard(account, canManageAuth, quotaLoaded, probing) {
  const keyId = account.kaggle_key_id || "legacy";
  const quota = account.quota || {};
  const refreshAt = quota.refresh_at ? new Date(quota.refresh_at).toLocaleString() : "-";
  const encodedId = escapeHtml(account.kaggle_key_id || "");

  return `
    <article class="account-card">
      <div class="account-head">
        <div>
          <div class="account-name mono">${escapeHtml(keyId)}</div>
          <div class="account-handle">${account.username ? `@${escapeHtml(account.username)}` : "未设置用户名"}</div>
        </div>
        ${quotaLoaded
          ? renderStatusPill(account.authenticated ? "ok" : "bad", account.authenticated ? "认证正常" : "认证异常")
          : renderStatusPill("neutral", "认证未检查")}
      </div>

      ${quotaLoaded ? `
        <div class="quota-pair">
          ${renderQuotaBox(account, "GPU")}
          ${renderQuotaBox(account, "TPU")}
        </div>
      ` : ""}

      ${
        !quotaLoaded || account.authenticated
          ? ""
          : `
          <details class="disclosure">
            <summary>查看认证异常输出</summary>
            <div class="disclosure-body">
              <pre class="code-block">${escapeHtml(account.auth_output || "authentication failed")}</pre>
            </div>
          </details>
        `
      }

      <div class="account-foot">
        ${quotaLoaded ? `<span class="account-meta">配额重置：${escapeHtml(refreshAt)}</span>` : ""}
        <div class="account-actions">
          <button class="btn btn-secondary btn-sm" type="button" data-account-check="${encodedId}">检查</button>
          <button class="btn btn-soft btn-sm" type="button" data-account-probe="${encodedId}"${probing ? " disabled" : ""}>${probing ? "校验中…" : "强校验"}</button>
          ${
            canManageAuth && account.kaggle_key_id
              ? `<button class="btn btn-ghost btn-sm" type="button" data-edit-kaggle-key="${escapeHtml(account.kaggle_key_id)}">编辑</button>`
              : ""
          }
        </div>
      </div>
    </article>
  `;
}

function configuredAccounts(config) {
  if (!config?.can_view_keys) return [];
  const allowedIds = new Set(config.allowed_kaggle_key_ids || []);
  return (config.kaggle_keys || [])
    .filter((key) => key.enabled !== false && allowedIds.has(key.id))
    .map((key) => ({ kaggle_key_id: key.id, username: key.username }));
}

function renderDiagnosticResult(data, probe) {
  const passed = data.ok ?? data.authenticated ?? false;
  let title = passed ? "校验通过" : "校验未通过";
  let tone = passed ? "info" : "bad";
  const summaryRows = [];
  if (data.kaggle_key_id) summaryRows.push(["Key ID", data.kaggle_key_id]);
  if (data.username) summaryRows.push(["Username", `@${data.username}`]);
  if (data.version) summaryRows.push(["Kaggle CLI", data.version]);

  if (probe) {
    title = "写入校验结果";
    tone = data.cleanup_ok ? "info" : data.created ? "warn" : "bad";
    summaryRows.push(["数据集写入", data.created ? "已创建" : "写入失败"]);
    summaryRows.push(["临时数据清理", data.cleanup_ok ? "已清理" : data.created ? "清理失败" : "未执行"]);
    if (data.dataset_ref) {
      const label = data.created && !data.cleanup_ok ? "待清理数据集" : "临时数据集";
      summaryRows.push([label, data.dataset_ref]);
    }
    if (data.error) summaryRows.push(["校验错误", data.error]);
    if (data.cleanup_error) summaryRows.push(["清理失败原因", data.cleanup_error]);
  }

  return `
    <div class="callout ${tone}">
      <div class="callout-title">${title}</div>
      <div class="kv-list">
        ${summaryRows.map(([key, value]) =>
          `<div class="kv-row"><span class="kv-key">${escapeHtml(key)}：</span><span class="mono wrap">${escapeHtml(value)}</span></div>`
        ).join("")}
      </div>
    </div>
    <details class="disclosure">
      <summary>查看完整返回数据 (JSON)</summary>
      <div class="disclosure-body">
        <pre class="code-block" tabindex="0" aria-label="完整返回数据">${escapeHtml(JSON.stringify(data, null, 2))}</pre>
      </div>
    </details>
  `;
}

export function createAccountsView(deps = {}) {
  const api = deps.api || defaultApi;
  const getCanManage = deps.getCanManage || (() => false);
  const getAuthConfig = deps.getAuthConfig || (() => null);
  const showModal = deps.openModal || openModal;
  const notify = deps.toast || toast;
  const probingAccounts = new Set();
  let pageGeneration = 0;
  let quotaRequest = 0;

  function currentProbeButton(keyId) {
    const buttons = globalThis.document?.querySelectorAll("#accountsStatus [data-account-probe]") || [];
    return [...buttons].find((button) => button.dataset.accountProbe === keyId);
  }

  function renderAccounts(accounts, quotaLoaded) {
    const container = qs("accountsStatus");
    if (!container) return;

    if (accounts.length) {
      const canManage = getCanManage();
      container.innerHTML = accounts.map((item) =>
        renderAccountCard(item, canManage, quotaLoaded, probingAccounts.has(item.kaggle_key_id || ""))
      ).join("");
    } else {
      container.innerHTML = quotaLoaded ? `
        <div class="card">
          <div class="empty-state">
            <div class="empty-state-title">暂无可用的 Kaggle 账号</div>
            <div class="empty-state-desc">当前用户没有可查看的 Kaggle Key</div>
          </div>
        </div>
      ` : "";
    }
  }

  async function loadAccounts() {
    const request = ++quotaRequest;
    const refreshEl = qs("accountRefreshText");
    if (refreshEl) {
      refreshEl.setAttribute("role", "status");
      refreshEl.textContent = "正在读取账号额度…";
    }
    renderAccounts(configuredAccounts(getAuthConfig()), false);
    try {
      const data = await api("/v1/kaggle/accounts");
      if (request === quotaRequest) {
        renderAccounts(data.accounts || [], true);
        if (refreshEl) refreshEl.textContent = `更新于 ${new Date().toLocaleTimeString()}`;
      }
      return data;
    } catch (error) {
      if (error.message === "unauthorized") throw error;
      if (request === quotaRequest && refreshEl) {
        refreshEl.textContent = "读取账号额度失败。请点击「刷新额度」重试。";
      }
    }
  }

  async function runDiagnostic(keyId, button, probe) {
    if (probe) {
      if (probingAccounts.has(keyId)) return;
      probingAccounts.add(keyId);
      button ||= currentProbeButton(keyId);
    }
    const generation = pageGeneration;
    const prev = button?.textContent;
    if (button) {
      button.disabled = true;
      button.textContent = probe ? "校验中…" : "检查中…";
    }
    const route = probe ? "/v1/kaggle/account/probe" : "/v1/kaggle/account";
    const path = keyId ? `${route}?kaggle_key_id=${encodeURIComponent(keyId)}` : route;
    let bodyHtml;
    try {
      if (probe) notify("正在创建并清理临时私有数据集以验证写入权限…");
      const data = await api(path, probe ? { method: "POST" } : undefined);
      bodyHtml = renderDiagnosticResult(data, probe);
    } catch (error) {
      if (error.message === "unauthorized") return;
      bodyHtml = `
        <div class="callout bad">
          <div class="callout-title">${probe ? "强校验失败" : "检查未通过"}</div>
          <pre class="code-block">${escapeHtml(error.message || String(error))}</pre>
        </div>
      `;
    } finally {
      if (button) {
        button.disabled = false;
        button.textContent = prev;
      }
      if (probe) {
        probingAccounts.delete(keyId);
        const current = currentProbeButton(keyId);
        if (current && current !== button) {
          current.disabled = false;
          current.textContent = "强校验";
        }
      }
    }
    if (generation !== pageGeneration) return;
    showModal({
      title: `${probe ? "写入强校验" : "账号检查"} · ${keyId || "legacy"}`,
      wide: true,
      bodyHtml,
      footerHtml: `<button type="button" class="btn btn-secondary" data-modal-close>关闭</button>`,
      returnFocus: button,
      returnFocusFallback: () => (probe && currentProbeButton(keyId)) || qs("refreshAccountsButton"),
    });
  }

  function leavePage() {
    ++pageGeneration;
    ++quotaRequest;
  }

  return {
    loadAccounts,
    leavePage,
    checkAccount: (keyId, button) => runDiagnostic(keyId, button, false),
    probeAccount: (keyId, button) => runDiagnostic(keyId, button, true),
  };
}
