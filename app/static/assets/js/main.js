import { api, setUnauthorizedHandler } from "./api.js";
import { normalizePage } from "./domain.js";
import { escapeHtml, fmtBytes } from "./format.js";
import { copyText, qs, toast } from "./ui.js";
import { createAccountsView } from "./views/accounts.js";
import { createRuntimeView } from "./views/runtime.js";
import { createUsersView } from "./views/users.js";

let activePage = "runtime";
let pageVersion = 0;
let autoRefresh = true;
let keyViewAllowed = null;
let canManageAuth = false;

const runtimeView = createRuntimeView();

const usersView = createUsersView({
  getActivePage: () => activePage,
  onFilterUserJobs: (ownerId) => filterUserJobs(ownerId),
  onAuthConfigChanged: () => {
    if (activePage === "accounts") accountsView.loadAccounts().catch(console.error);
  },
});

const accountsView = createAccountsView({
  getCanManage: () => canManageAuth,
  getAuthConfig: () => usersView.state.authConfigCache,
});

setUnauthorizedHandler(() => usersView.clearRevealedToken());

function pageFromHash() {
  const value = window.location.hash.replace(/^#/, "");
  return normalizePage(value, keyViewAllowed);
}

function setActivePage(page, options = {}) {
  usersView.clearRevealedToken();
  const previousPage = activePage;
  activePage = normalizePage(page, keyViewAllowed);
  if (activePage !== previousPage) pageVersion += 1;

  document.querySelectorAll(".page").forEach((el) => {
    el.hidden = el.dataset.page !== activePage;
  });
  document.querySelectorAll("[data-page-nav]").forEach((btn) => {
    const selected = btn.dataset.pageNav === activePage;
    btn.classList.toggle("active", selected);
    btn.setAttribute("aria-current", selected ? "page" : "false");
  });

  if (previousPage === "runtime" && activePage !== "runtime") runtimeView.leave();
  if (previousPage === "accounts" && activePage !== "accounts") accountsView.leavePage();

  if (options.updateHash !== false) {
    const nextHash = `#${activePage}`;
    if (window.location.hash !== nextHash) {
      history.replaceState(null, "", nextHash);
    }
  }
}

function applySessionPermissions(session) {
  keyViewAllowed = !!session.can_view_keys;
  canManageAuth = !!session.can_manage_auth;

  document.querySelectorAll("[data-page-nav]").forEach((btn) => {
    if (btn.dataset.pageNav === "accounts") btn.hidden = !keyViewAllowed;
    if (btn.dataset.pageNav === "users") {
      btn.textContent = canManageAuth ? "用户与密钥" : "我的 Token";
    }
  });

  const usersHeading = qs("usersPageHeading");
  if (usersHeading) usersHeading.textContent = canManageAuth ? "用户与密钥" : "我的 Token";

  if (!keyViewAllowed && activePage === "accounts") {
    setActivePage("runtime");
  }
}

async function loadSession() {
  const session = await api("/v1/ui/session");
  if (!session.authenticated) {
    window.location.href = "/login";
    throw new Error("unauthenticated");
  }
  const info = qs("sessionInfo");
  if (info) info.textContent = session.principal_id || "-";
  applySessionPermissions(session);
  return session;
}

async function loadHealth() {
  const chip = qs("healthChip");
  try {
    const data = await api("/v1/health");
    if (!chip) return;
    chip.className = "health-chip";
    chip.title = `服务状态：${data.status} · 版本 ${data.version}`;
    chip.innerHTML = `<span class="dot ok"></span><span class="num">${escapeHtml(fmtBytes(data.free_bytes))} 可用</span>`;
  } catch (error) {
    if (!chip) return;
    chip.className = "health-chip is-error";
    chip.innerHTML = `<span class="dot bad"></span><span>连接异常</span>`;
    chip.title = error.message || String(error);
  }
}

async function loadRuntimeData() {
  await Promise.all([loadHealth(), runtimeView.loadJobs()]);
}

async function loadAccountsData() {
  const version = pageVersion;
  await usersView.loadAuthConfig();
  if (activePage === "accounts" && version === pageVersion) await accountsView.loadAccounts();
}

async function loadAll() {
  try {
    await loadSession();
    const healthPromise = loadHealth();
    if (activePage === "accounts") {
      await Promise.all([healthPromise, loadAccountsData()]);
    } else if (activePage === "users") {
      await Promise.all([healthPromise, usersView.loadAuthConfig()]);
    } else {
      await Promise.all([healthPromise, runtimeView.loadJobs()]);
    }
  } catch (error) {
    if (!["unauthorized", "unauthenticated"].includes(error.message)) {
      toast(error.message || "加载数据失败", { error: true });
    }
  }
}

async function filterUserJobs(ownerId) {
  runtimeView.setOwnerFilter(ownerId);
  setActivePage("runtime");
  await loadRuntimeData();
}

async function logout() {
  usersView.clearRevealedToken();
  await fetch("/v1/ui/logout", {
    method: "POST",
    credentials: "same-origin",
  });
  window.location.href = "/login";
}

function toggleAutoRefresh() {
  autoRefresh = !autoRefresh;
  const btn = qs("autoRefreshButton");
  if (!btn) return;
  btn.classList.toggle("is-on", autoRefresh);
  btn.innerHTML = `<span class="dot ${autoRefresh ? "ok pulse" : "neutral"}"></span><span>${autoRefresh ? "自动刷新" : "已暂停刷新"}</span>`;
}

// Global delegated click handlers
document.addEventListener("click", (event) => {
  const target = event.target;

  // Navigation tabs
  const navBtn = target.closest("[data-page-nav]");
  if (navBtn) {
    setActivePage(navBtn.dataset.pageNav);
    loadAll().catch(console.error);
    return;
  }

  // Drawer close
  if (target.closest("[data-drawer-close]") || target === qs("jobDrawerBackdrop")) {
    runtimeView.closeDrawer();
    return;
  }

  // Runtime copy buttons
  if (target.closest("[data-copy-logs], [data-copy-json], [data-copy-value]")) {
    runtimeView.handleCopyClick(target).catch(console.error);
    return;
  }

  // Status filter cards
  const statusCard = target.closest("[data-status-filter]");
  if (statusCard) {
    runtimeView.handleStatusCardClick(statusCard.dataset.statusFilter);
    return;
  }

  // Owner filter clear
  if (target.closest("#clearOwnerFilter")) {
    filterUserJobs(null).catch(console.error);
    return;
  }

  // User jobs jump (from 409 deletion conflict)
  const userJobsBtn = target.closest("[data-user-jobs]");
  if (userJobsBtn) {
    filterUserJobs(userJobsBtn.dataset.userJobs).catch(console.error);
    return;
  }

  // Job actions (stop row click propagation via early return)
  const downloadBtn = target.closest("[data-job-download]");
  if (downloadBtn) {
    runtimeView.downloadArtifacts(downloadBtn.dataset.jobDownload);
    return;
  }
  const cancelBtn = target.closest("[data-job-cancel]");
  if (cancelBtn && !cancelBtn.disabled) {
    runtimeView.cancelJob(cancelBtn.dataset.jobCancel, cancelBtn).catch(console.error);
    return;
  }
  const recheckBtn = target.closest("[data-dataset-recheck]");
  if (recheckBtn && !recheckBtn.disabled) {
    runtimeView.restartDatasetRecheck(recheckBtn.dataset.datasetRecheck, recheckBtn).catch(console.error);
    return;
  }
  const deleteJobBtn = target.closest("[data-job-delete]");
  if (deleteJobBtn && !deleteJobBtn.disabled) {
    runtimeView.deleteJob(deleteJobBtn.dataset.jobDelete).catch(console.error);
    return;
  }
  const detailBtn = target.closest("[data-job-detail]");
  if (detailBtn) {
    runtimeView.loadJobDetail(detailBtn.dataset.jobDetail, { trigger: detailBtn }).catch(console.error);
    return;
  }

  // Row click opens drawer (ignore direct links/buttons inside row)
  if (!target.closest("a, button, [data-stop-row]")) {
    const jobRow = target.closest("[data-job-row]");
    if (jobRow) {
      runtimeView.loadJobDetail(jobRow.dataset.jobRow).catch(console.error);
      return;
    }
  }

  // Accounts actions
  const checkBtn = target.closest("[data-account-check]");
  if (checkBtn && !checkBtn.disabled) {
    accountsView.checkAccount(checkBtn.dataset.accountCheck || "", checkBtn).catch(console.error);
    return;
  }
  const probeBtn = target.closest("[data-account-probe]");
  if (probeBtn && !probeBtn.disabled) {
    accountsView.probeAccount(probeBtn.dataset.accountProbe || "", probeBtn).catch(console.error);
    return;
  }

  // Users & Token actions
  const revealBtn = target.closest("[data-reveal-token], [data-copy-token]");
  if (revealBtn) {
    const id = revealBtn.dataset.revealToken ?? revealBtn.dataset.copyToken;
    usersView.revealUserToken(id, revealBtn.dataset.copyToken !== undefined).catch(console.error);
    return;
  }
  if (target.closest("[data-hide-token]")) {
    usersView.clearRevealedToken();
    return;
  }
  if (target.closest("[data-copy-revealed]")) {
    const val = qs("revealedTokenValue")?.value || "";
    copyText(val).then((ok) => toast(ok ? "Token 已复制" : "自动复制失败，请手动复制", { error: !ok }));
    return;
  }
  const delUserBtn = target.closest("[data-delete-user]");
  if (delUserBtn && !delUserBtn.disabled) {
    delUserBtn.disabled = true;
    usersView.deleteRelayUser(delUserBtn.dataset.deleteUser).finally(() => {
      delUserBtn.disabled = false;
    });
    return;
  }
  const keyViewBtn = target.closest("[data-toggle-key-view]");
  if (keyViewBtn && !keyViewBtn.disabled) {
    usersView
      .toggleKeyView(keyViewBtn.dataset.toggleKeyView, keyViewBtn.dataset.keyView === "true", keyViewBtn)
      .catch(console.error);
    return;
  }

  // Kaggle Key actions (works from both Users & Accounts pages)
  const editKeyBtn = target.closest("[data-edit-kaggle-key]");
  if (editKeyBtn) {
    usersView.openKaggleKeyModal(editKeyBtn.dataset.editKaggleKey || "");
    return;
  }
  const toggleKeyBtn = target.closest("[data-toggle-kaggle-key]");
  if (toggleKeyBtn && !toggleKeyBtn.disabled) {
    usersView.toggleKaggleKey(toggleKeyBtn.dataset.toggleKaggleKey, toggleKeyBtn).catch(console.error);
  }
});

// Direct control bindings
qs("logoutButton")?.addEventListener("click", () => logout().catch(console.error));
qs("refreshButton")?.addEventListener("click", () => loadRuntimeData().catch(console.error));
qs("refreshAccountsButton")?.addEventListener("click", () => loadAccountsData().catch(console.error));
qs("autoRefreshButton")?.addEventListener("click", toggleAutoRefresh);
qs("limitSelect")?.addEventListener("change", () => runtimeView.loadJobs().catch(console.error));
qs("statusSelect")?.addEventListener("change", () => runtimeView.loadJobs().catch(console.error));
qs("jobSearch")?.addEventListener("input", () => runtimeView.handleSearchInput());
qs("openAddUserButton")?.addEventListener("click", () => usersView.openAddUserModal());
qs("openAddKaggleKeyButton")?.addEventListener("click", () => usersView.openKaggleKeyModal(""));

window.addEventListener("pagehide", () => {
  usersView.clearRevealedToken();
  if (activePage === "runtime") runtimeView.leave();
});
window.addEventListener("hashchange", () => {
  setActivePage(pageFromHash(), { updateHash: false });
  loadAll().catch(console.error);
});

setActivePage(pageFromHash(), { updateHash: false });
loadAll().catch(console.error);
setInterval(() => {
  if (autoRefresh && activePage === "runtime") loadRuntimeData().catch(console.error);
}, 5000);
