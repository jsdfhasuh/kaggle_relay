import { api as defaultApi } from "../api.js";
import { credentialSourceLabel, generateRandomToken, KAGGLE_USERNAME_PATTERN } from "../domain.js";
import { escapeHtml } from "../format.js";
import { confirmDialog, copyText, openModal, qs, renderStatusPill, toast } from "../ui.js";

export function createUsersView(deps = {}) {
  const api = deps.api || defaultApi;
  const confirmFn = deps.confirm || confirmDialog;
  const showModal = deps.openModal || openModal;
  const notify = deps.toast || toast;
  const getActivePage = deps.getActivePage || (() => "users");
  const onFilterUserJobs = deps.onFilterUserJobs || (() => {});
  const onAuthConfigChanged = deps.onAuthConfigChanged || (() => {});
  const copyFn = deps.copyText || copyText;

  const state = {
    authConfigCache: null,
    tokenDisplayVersion: 0,
    tokenHideTimer: null,
  };

  function setActionMessage(text, { error = false, actionButton = null } = {}) {
    const box = qs("userActionMessage");
    if (!box) return;
    if (!text) {
      box.hidden = true;
      box.textContent = "";
      box.className = "action-banner";
      return;
    }
    box.hidden = false;
    box.className = error ? "action-banner is-error" : "action-banner";
    box.textContent = "";
    const span = document.createElement("span");
    span.textContent = text;
    box.appendChild(span);
    if (actionButton) box.appendChild(actionButton);
  }

  function clearRevealedToken() {
    ++state.tokenDisplayVersion;
    clearTimeout(state.tokenHideTimer);
    state.tokenHideTimer = null;
    const input = qs("revealedTokenValue");
    const box = qs("revealedTokenBox");
    if (input) input.value = "";
    if (box) box.hidden = true;
  }

  async function revealUserToken(id, copy = false) {
    clearRevealedToken();
    const version = state.tokenDisplayVersion;
    setActionMessage("");
    try {
      const data = await api(`/v1/auth/relay-tokens/${encodeURIComponent(id)}/reveal`, {
        method: "POST",
        cache: "no-store",
      });
      if (version !== state.tokenDisplayVersion || getActivePage() !== "users") return;
      const input = qs("revealedTokenValue");
      const box = qs("revealedTokenBox");
      const targetLabel = qs("revealedTokenOwner");
      if (targetLabel) targetLabel.textContent = id;
      if (input) input.value = data.token;
      data.token = "";
      if (box) box.hidden = false;
      state.tokenHideTimer = setTimeout(clearRevealedToken, 60000);

      if (copy && input) {
        const copied = await copyFn(input.value);
        if (version !== state.tokenDisplayVersion) return;
        if (copied) {
          setActionMessage("Token 已复制到剪贴板");
          notify("Token 已复制");
        } else {
          input.focus();
          input.select();
          setActionMessage("自动复制失败，请在下方手动复制 Token", { error: true });
        }
      }
    } catch (_) {
      if (version === state.tokenDisplayVersion) {
        setActionMessage("无法读取 Token，请刷新页面后重试", { error: true });
      }
    }
  }

  function renderKeyBadges(allowed) {
    if (allowed === "*") return '<span class="tag info">全部账号</span>';
    if (Array.isArray(allowed) && allowed.length) {
      return allowed.map((item) => `<span class="tag mono">${escapeHtml(item)}</span>`).join("");
    }
    return '<span class="tag">无授权</span>';
  }

  function renderAuthConfig(data) {
    clearRevealedToken();
    state.authConfigCache = data;
    const relayTokens = data.relay_tokens || [];
    const kaggleKeys = data.kaggle_keys || [];

    const layout = qs("usersLayout");
    if (layout) layout.classList.toggle("is-single", !data.can_view_keys);

    const keysPanel = qs("kaggleKeysPanel");
    if (keysPanel) keysPanel.hidden = !data.can_view_keys;

    const addUserBtn = qs("openAddUserButton");
    const addKeyBtn = qs("openAddKaggleKeyButton");
    if (addUserBtn) addUserBtn.hidden = !data.can_manage_auth;
    if (addKeyBtn) addKeyBtn.hidden = !data.can_manage_auth;

    const usersTitle = qs("usersListHeading");
    if (usersTitle) usersTitle.textContent = data.can_manage_auth ? "用户列表" : "我的 Token";

    const usersCount = qs("usersCountBadge");
    if (usersCount) usersCount.textContent = String(relayTokens.length);

    const keysCount = qs("keysCountBadge");
    if (keysCount) keysCount.textContent = String(kaggleKeys.length);

    const usersList = qs("usersList");
    if (usersList) {
      usersList.innerHTML = relayTokens.length
        ? relayTokens
            .map((token) => {
              const id = escapeHtml(token.id);
              const canReveal = !token.management && data.mode !== "legacy";
              return `
                <div class="entity-row">
                  <div class="entity-main">
                    <div class="entity-title">
                      <span class="mono">${id}</span>
                      ${token.current ? '<span class="tag ok">当前</span>' : ""}
                      ${token.management ? '<span class="tag warn">管理员</span>' : ""}
                    </div>
                    ${
                      data.can_view_keys
                        ? `
                        <div class="entity-meta">
                          <span>授权账号：</span>${renderKeyBadges(token.allowed_kaggle_key_ids)}
                        </div>
                      `
                        : ""
                    }
                    ${
                      data.can_manage_auth && !token.management
                        ? `<div class="entity-meta"><span>账号视图权限：${token.can_view_keys ? "已开启" : "未开启"}</span></div>`
                        : ""
                    }
                  </div>
                  <div class="entity-actions">
                    ${
                      canReveal
                        ? `
                        <button class="btn btn-secondary btn-sm" type="button" data-reveal-token="${id}">查看</button>
                        <button class="btn btn-soft btn-sm" type="button" data-copy-token="${id}">复制 Token</button>
                      `
                        : ""
                    }
                    ${
                      data.can_manage_auth && !token.management
                        ? `
                        <button class="btn btn-ghost btn-sm" type="button" data-toggle-key-view="${id}" data-key-view="${token.can_view_keys ? "false" : "true"}">
                          ${token.can_view_keys ? "关闭账号视图" : "允许查看账号"}
                        </button>
                      `
                        : ""
                    }
                    ${
                      canReveal && data.can_manage_auth
                        ? `<button class="btn btn-danger btn-sm" type="button" data-delete-user="${id}">删除</button>`
                        : ""
                    }
                  </div>
                </div>
              `;
            })
            .join("")
        : `<div class="empty-state">暂无用户</div>`;
    }

    const keysList = qs("kaggleKeysList");
    if (keysList && data.can_view_keys) {
      keysList.innerHTML = kaggleKeys.length
        ? kaggleKeys
            .map((key) => {
              const id = escapeHtml(key.id || "legacy");
              const enabled = key.enabled !== false;
              return `
                <div class="entity-row">
                  <div class="entity-main">
                    <div class="entity-title">
                      <span class="mono">${id}</span>
                      ${renderStatusPill(enabled ? "ok" : "neutral", enabled ? "可调度" : "已禁用")}
                    </div>
                    <div class="entity-meta">
                      <span>${key.username ? `@${escapeHtml(key.username)}` : "未设置用户名"}</span>
                      <span>·</span>
                      <span>${escapeHtml(credentialSourceLabel(key.credential_source))}</span>
                    </div>
                    ${
                      key.disabled_reason
                        ? `<div class="status-note is-error">${escapeHtml(key.disabled_reason)}</div>`
                        : ""
                    }
                  </div>
                  ${
                    data.can_manage_auth && key.id
                      ? `
                      <div class="entity-actions">
                        <button class="btn btn-secondary btn-sm" type="button" data-edit-kaggle-key="${escapeHtml(key.id)}">编辑</button>
                        <button class="btn btn-ghost btn-sm" type="button" data-toggle-kaggle-key="${escapeHtml(key.id)}">${enabled ? "禁用" : "启用"}</button>
                      </div>
                    `
                      : ""
                  }
                </div>
              `;
            })
            .join("")
        : `<div class="empty-state">暂未配置 Kaggle 账号</div>`;
    }
  }

  async function loadAuthConfig() {
    const data = await api("/v1/auth/config");
    renderAuthConfig(data);
    return data;
  }

  async function toggleKeyView(tokenId, nextValue, button) {
    if (button) button.disabled = true;
    try {
      const data = await api(`/v1/auth/relay-tokens/${encodeURIComponent(tokenId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ can_view_keys: nextValue }),
      });
      renderAuthConfig(data);
      notify(nextValue ? "已开启账号查看权限" : "已关闭账号查看权限");
    } catch (error) {
      if (button) button.disabled = false;
      notify(error.message || "更新失败", { error: true });
    }
  }

  async function deleteRelayUser(id) {
    clearRevealedToken();
    const ok = await confirmFn({
      title: `删除用户「${id}」？`,
      description: "删除后该用户的 Token 和登录态立即失效，历史任务保留，且该用户 ID 不可再次使用。",
      confirmText: "确认删除",
      danger: true,
    });
    if (!ok) return;

    try {
      await api(`/v1/auth/relay-tokens/${encodeURIComponent(id)}`, { method: "DELETE" });
      await loadAuthConfig();
      setActionMessage(`用户「${id}」已删除`);
      notify(`已删除用户 ${id}`);
    } catch (error) {
      if (error.detail?.code === "user_has_active_jobs") {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "btn btn-secondary btn-sm";
        button.textContent = "查看该用户任务";
        button.dataset.userJobs = id;
        setActionMessage(`用户还有 ${error.detail.active_job_count} 个未结束任务，暂时不能删除。`, {
          error: true,
          actionButton: button,
        });
      } else {
        setActionMessage(error.message || "删除失败", { error: true });
      }
    }
  }

  async function toggleKaggleKey(keyId, button) {
    const key = (state.authConfigCache?.kaggle_keys || []).find((item) => item.id === keyId);
    if (!key) return;
    if (button) button.disabled = true;
    try {
      const data = await api(`/v1/auth/kaggle-keys/${encodeURIComponent(keyId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: key.enabled === false }),
      });
      renderAuthConfig(data);
      notify(key.enabled === false ? `已启用 ${keyId}` : `已禁用 ${keyId}`);
    } catch (error) {
      notify(error.message || "操作失败", { error: true });
    } finally {
      if (button) button.disabled = false;
    }
  }

  function openKaggleKeyModal(editKeyId = "") {
    const existing = editKeyId
      ? (state.authConfigCache?.kaggle_keys || []).find((item) => item.id === editKeyId)
      : null;
    if (editKeyId && !existing) {
      notify("未找到该 Kaggle 账号，请刷新重试", { error: true });
      return;
    }
    const isEditing = Boolean(existing);

    const modal = showModal({
      title: isEditing ? `编辑 Kaggle 账号 · ${existing.id}` : "添加 Kaggle 账号",
      returnFocusFallback: () => {
        if (isEditing) {
          const editButtons = qs("kaggleKeysList")?.querySelectorAll("[data-edit-kaggle-key]") || [];
          const editButton = Array.from(editButtons).find((button) => button.dataset.editKaggleKey === editKeyId);
          if (editButton) return editButton;
        }
        return qs("openAddKaggleKeyButton");
      },
      bodyHtml: `
        <form id="modalKaggleForm" class="login-form">
          <div class="field">
            <label for="mKeyId">账号标识 (Key ID)</label>
            <input id="mKeyId" type="text" autocomplete="off" placeholder="例如 team-a" value="${escapeHtml(existing?.id || "")}" ${isEditing ? "disabled" : "required"} />
          </div>
          <div class="field">
            <label for="mUsername">Kaggle 用户名 (URL Slug)</label>
            <input id="mUsername" type="text" autocomplete="off" placeholder="主页链接中的用户名，例如 alice_ml" value="${escapeHtml(existing?.username || "")}" required />
          </div>
          <div class="field">
            <label id="mCredentialLabel">凭据方式</label>
            <div class="segment-control" role="group" aria-labelledby="mCredentialLabel">
              <button type="button" class="segment-btn active" data-cred-tab="api_token" aria-pressed="true">API Token</button>
              <button type="button" class="segment-btn" data-cred-tab="key" aria-pressed="false">旧版密钥</button>
              <button type="button" class="segment-btn" data-cred-tab="config_dir" aria-pressed="false">本地路径</button>
            </div>
          </div>
          <div class="field" data-cred-panel="api_token">
            <label for="mApiToken">API Token (KGAT_...)</label>
            <textarea id="mApiToken" autocomplete="off" placeholder="粘贴 Kaggle 生成的 KGAT_ token"></textarea>
          </div>
          <div class="field" data-cred-panel="key" hidden>
            <label for="mLegacyKey">旧版 Key</label>
            <input id="mLegacyKey" type="password" autocomplete="new-password" placeholder="仅用于旧版 username/key 凭据" />
          </div>
          <div class="field" data-cred-panel="config_dir" hidden>
            <label for="mConfigDir">Config Dir</label>
            <input id="mConfigDir" type="text" autocomplete="off" placeholder="/root/.kaggle" />
          </div>
          <div class="field-hint">${isEditing ? "留空凭据字段将保持原值不变。" : "推荐使用 Kaggle 新版 API Token（KGAT_ 开头）。"}</div>
          <div id="mKaggleError" class="form-error" hidden></div>
        </form>
      `,
      footerHtml: `
        <button type="button" class="btn btn-secondary" data-modal-close>取消</button>
        <button type="submit" form="modalKaggleForm" class="btn btn-primary" id="mKaggleSubmit">${isEditing ? "保存修改" : "添加账号"}</button>
      `,
    });
    if (!modal) return;

    const el = modal.element;
    const tabs = el.querySelectorAll("[data-cred-tab]");
    const panels = el.querySelectorAll("[data-cred-panel]");
    const inputs = {
      api_token: el.querySelector("#mApiToken"),
      key: el.querySelector("#mLegacyKey"),
      config_dir: el.querySelector("#mConfigDir"),
    };
    let credentialType = "api_token";
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        credentialType = tab.dataset.credTab;
        tabs.forEach((button) => {
          const active = button === tab;
          button.classList.toggle("active", active);
          button.setAttribute("aria-pressed", String(active));
        });
        panels.forEach((panel) => {
          panel.hidden = panel.dataset.credPanel !== credentialType;
        });
      });
    });

    const form = el.querySelector("#modalKaggleForm");
    const errBox = el.querySelector("#mKaggleError");
    const submitBtn = el.querySelector("#mKaggleSubmit");
    const showErr = (msg) => {
      errBox.textContent = msg;
      errBox.hidden = !msg;
    };

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      showErr("");
      const id = (isEditing ? existing.id : el.querySelector("#mKeyId").value).trim();
      const payload = {
        username: el.querySelector("#mUsername").value.trim(),
      };
      const credential = inputs[credentialType].value.trim();

      if (!id) return showErr("请填写账号标识");
      if (!payload.username) return showErr("请填写 Kaggle 用户名");
      if (!KAGGLE_USERNAME_PATTERN.test(payload.username)) {
        return showErr("用户名必须是 Kaggle 主页 URL 里的 slug（仅含字母、数字、下划线或连字符）");
      }
      if (credentialType === "key" && credential.toUpperCase().startsWith("KGAT_")) {
        return showErr("KGAT_ 开头的新版凭据请填写在「API Token」一栏");
      }
      if (!isEditing && !credential) {
        return showErr("请填写当前所选方式的凭据");
      }
      if (!isEditing) payload.id = id;
      if (credential) payload[credentialType] = credential;

      submitBtn.disabled = true;
      try {
        const path = isEditing
          ? `/v1/auth/kaggle-keys/${encodeURIComponent(id)}`
          : "/v1/auth/kaggle-keys";
        const data = await api(path, {
          method: isEditing ? "PATCH" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        renderAuthConfig(data);
        modal.close();
        notify(isEditing ? "Kaggle 账号已更新" : "Kaggle 账号已添加");
        onAuthConfigChanged();
      } catch (error) {
        showErr(error.message || "保存失败");
      } finally {
        submitBtn.disabled = false;
      }
    });
  }

  function openAddUserModal() {
    const config = state.authConfigCache;
    const keys = (config?.kaggle_keys || []).filter((item) => item.id);
    const selectedKeys = new Set();
    const managementHint = config?.management_token_configured === false
      ? "此授权还会授予管理员权限，可管理用户和账号。"
      : "配置管理权限仅由独立管理密钥授予。";

    const modal = showModal({
      title: "添加用户",
      bodyHtml: `
        <form id="modalUserForm" class="login-form">
          <div class="field">
            <label for="mUserId">用户 ID</label>
            <input id="mUserId" type="text" autocomplete="off" placeholder="例如 alice" required />
          </div>
          <div class="field">
            <label for="mUserToken">访问 Token</label>
            <div class="input-row">
              <input id="mUserToken" type="password" autocomplete="new-password" placeholder="至少 16 位字符" required />
              <button type="button" class="btn btn-secondary" id="mGenToken">随机生成</button>
            </div>
          </div>
          <label class="toggle-row">
            <input id="mAllowAll" type="checkbox" aria-describedby="mAccountAccessHint" />
            <span>允许使用所有 Kaggle 账号</span>
          </label>
          <p id="mAccountAccessHint" class="field-hint">
            勾选「允许使用所有 Kaggle 账号」会授予通配权限，可使用今后新增的账号，也可访问其他用户的任务。${managementHint}
            逐项选中所有现有账号时，用户只能访问自己的任务，新增账号需另行授权。
          </p>
          <div class="field">
            <label>授权 Kaggle 账号（点击选择）</label>
            <div id="mKeyChips" class="chip-picker">
              ${
                keys.length
                  ? keys
                      .map(
                        (item) =>
                          `<button type="button" class="key-chip mono" data-pick-key="${escapeHtml(item.id)}">${escapeHtml(item.id)}</button>`
                      )
                      .join("")
                  : '<span class="field-hint">暂无可分配的 Kaggle 账号，请先添加账号</span>'
              }
            </div>
          </div>
          <label class="toggle-row">
            <input id="mCanViewKeys" type="checkbox" />
            <span>允许该用户查看账号列表与配额</span>
          </label>
          <div id="mUserError" class="form-error" hidden></div>
        </form>
      `,
      footerHtml: `
        <button type="button" class="btn btn-secondary" data-modal-close>取消</button>
        <button type="submit" form="modalUserForm" class="btn btn-primary" id="mUserSubmit">保存用户</button>
      `,
    });
    if (!modal) return;

    const el = modal.element;
    const tokenInput = el.querySelector("#mUserToken");
    const allowAllBox = el.querySelector("#mAllowAll");
    const chipsBox = el.querySelector("#mKeyChips");
    const errBox = el.querySelector("#mUserError");
    const submitBtn = el.querySelector("#mUserSubmit");
    const showErr = (msg) => {
      errBox.textContent = msg;
      errBox.hidden = !msg;
    };

    el.querySelector("#mGenToken").addEventListener("click", () => {
      tokenInput.type = "text";
      tokenInput.value = generateRandomToken();
      tokenInput.select();
    });

    allowAllBox.addEventListener("change", () => {
      chipsBox.classList.toggle("is-disabled", allowAllBox.checked);
    });

    chipsBox.addEventListener("click", (event) => {
      const chip = event.target.closest("[data-pick-key]");
      if (!chip || allowAllBox.checked) return;
      const key = chip.dataset.pickKey;
      if (selectedKeys.has(key)) {
        selectedKeys.delete(key);
        chip.classList.remove("is-selected");
      } else {
        selectedKeys.add(key);
        chip.classList.add("is-selected");
      }
    });

    el.querySelector("#modalUserForm").addEventListener("submit", async (event) => {
      event.preventDefault();
      showErr("");
      const allowAll = allowAllBox.checked;
      const payload = {
        id: el.querySelector("#mUserId").value.trim(),
        token: tokenInput.value.trim(),
        allow_all_kaggle_keys: allowAll,
        can_view_keys: el.querySelector("#mCanViewKeys").checked,
        allowed_kaggle_key_ids: allowAll ? [] : Array.from(selectedKeys),
      };

      if (!payload.id || !payload.token) return showErr("请填写用户 ID 和访问 Token");
      if (payload.token.length < 16) return showErr("访问 Token 至少需要 16 位字符");
      if (!allowAll && !payload.allowed_kaggle_key_ids.length) {
        return showErr("请至少选择一个授权 Kaggle 账号");
      }

      submitBtn.disabled = true;
      try {
        const data = await api("/v1/auth/relay-tokens", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        renderAuthConfig(data);
        modal.close();
        notify(`已添加用户 ${payload.id}`);
      } catch (error) {
        showErr(error.message || "保存失败");
      } finally {
        submitBtn.disabled = false;
      }
    });
  }

  return {
    state,
    clearRevealedToken,
    revealUserToken,
    renderAuthConfig,
    loadAuthConfig,
    toggleKeyView,
    deleteRelayUser,
    toggleKaggleKey,
    openKaggleKeyModal,
    openAddUserModal,
    onFilterUserJobs,
  };
}
