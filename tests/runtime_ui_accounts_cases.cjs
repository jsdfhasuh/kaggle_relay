const assert = require("node:assert/strict");
const { test } = require("node:test");

module.exports = function registerAccountCases({ importJs, createFakeDom }) {
  test("Account probe summarizes write and cleanup independently of the raw JSON", async () => {
    const { createAccountsView } = await importJs("views/accounts.js");
    const result = {
      ok: true,
      kaggle_key_id: "test-key",
      username: "fake-owner",
      dataset_ref: "fake-owner/relay-probe-abc123",
      created: true,
      cleanup_ok: false,
      error: "probe dataset was created but cleanup failed",
      cleanup_error: "delete denied <403>",
    };
    let body;
    const view = createAccountsView({
      api: async () => result,
      openModal: (modal) => { body = modal.bodyHtml; },
      toast: () => {},
    });

    await view.probeAccount("test-key");
    const summary = body.split("<details")[0];
    assert.match(summary, /数据集写入：<\/span><span[^>]+>已创建/);
    assert.match(summary, /临时数据清理：<\/span><span[^>]+>清理失败/);
    assert.match(summary, /待清理数据集：<\/span><span[^>]+>fake-owner\/relay-probe-abc123/);
    assert.match(summary, /清理失败原因：<\/span><span[^>]+>delete denied &lt;403&gt;/);
    assert.match(summary, /probe dataset was created but cleanup failed/);
    assert.match(body, /<details class="disclosure">[\s\S]*查看完整返回数据/);

    Object.assign(result, { ok: false, created: false, error: "create denied", cleanup_error: "" });
    await view.probeAccount("test-key");
    assert.match(body, /数据集写入：<\/span><span[^>]+>写入失败/);
    assert.match(body, /临时数据清理：<\/span><span[^>]+>未执行/);
    assert.match(body.split("<details")[0], /create denied/);
    assert.doesNotMatch(body, /待清理数据集/);

    Object.assign(result, { ok: true, created: true, cleanup_ok: true, error: "" });
    await view.probeAccount("test-key");
    assert.match(body, /临时数据清理：<\/span><span[^>]+>已清理/);
    assert.doesNotMatch(body, /待清理数据集/);
  });

  test("Leaving accounts invalidates callbacks from pending checks and write probes", async () => {
    const { createAccountsView } = await importJs("views/accounts.js");
    const requests = [];
    const opened = [];
    const view = createAccountsView({
      api: (path) => new Promise((resolve, reject) => requests.push({ path, resolve, reject })),
      openModal: (modal) => opened.push(modal.title),
      toast: () => {},
    });
    const checkButton = { disabled: false, textContent: "检查" };
    const probeButton = { disabled: false, textContent: "强校验" };
    const check = view.checkAccount("old", checkButton);
    const probe = view.probeAccount("old", probeButton);

    view.leavePage();
    const current = view.checkAccount("current");
    requests[2].resolve({ authenticated: true });
    requests[0].resolve({ authenticated: true });
    requests[1].reject(new Error("503 probe timed out"));
    await Promise.all([check, probe, current]);

    assert.deepEqual(opened, ["账号检查 · current"]);
    assert.equal(checkButton.disabled, false);
    assert.equal(checkButton.textContent, "检查");
    assert.equal(probeButton.disabled, false);
    assert.equal(probeButton.textContent, "强校验");
  });

  test("Quota request failure allows independent checks for enabled, authorized keys and retry", async () => {
    const { createAccountsView } = await importJs("views/accounts.js");
    const { qs, restore } = createFakeDom();
    try {
      const authConfig = {
        can_view_keys: true,
        allowed_kaggle_key_ids: ["test key", "disabled"],
        kaggle_keys: [
          { id: "test key", username: "fake-owner", enabled: true },
          { id: "disabled", enabled: false },
          { id: "unauthorized", enabled: true },
        ],
      };
      const requests = [];
      const opened = [];
      let quotaFails = true;
      const view = createAccountsView({
        getAuthConfig: () => authConfig,
        api: async (path, options) => {
          requests.push([path, options?.method || "GET"]);
          if (path === "/v1/kaggle/accounts") {
            if (quotaFails) throw new Error("500 Internal Server Error");
            return { accounts: [{ kaggle_key_id: "test key", authenticated: true }] };
          }
          return { authenticated: true, created: true, cleanup_ok: true };
        },
        openModal: (modal) => opened.push(modal.title),
        toast: () => {},
      });

      await view.loadAccounts();
      assert.match(qs("accountRefreshText").textContent, /读取账号额度失败.*刷新额度.*重试/);
      const fallback = qs("accountsStatus").innerHTML;
      assert.match(fallback, /data-account-check="test key"/);
      assert.match(fallback, /data-account-probe="test key"/);
      assert.doesNotMatch(fallback, /disabled|unauthorized|认证异常/);

      await view.checkAccount("test key");
      await view.probeAccount("test key");
      assert.deepEqual(opened, ["账号检查 · test key", "写入强校验 · test key"]);
      assert.deepEqual(requests.slice(1), [
        ["/v1/kaggle/account?kaggle_key_id=test%20key", "GET"],
        ["/v1/kaggle/account/probe?kaggle_key_id=test%20key", "POST"],
      ]);

      quotaFails = false;
      await view.loadAccounts();
      assert.match(qs("accountRefreshText").textContent, /^更新于 /);
      assert.match(qs("accountsStatus").innerHTML, /认证正常/);

      quotaFails = true;
      authConfig.can_view_keys = false;
      await view.loadAccounts();
      assert.doesNotMatch(qs("accountsStatus").innerHTML, /data-account-(check|probe)/);

      Object.assign(authConfig, {
        can_view_keys: true,
        allowed_kaggle_key_ids: [""],
        kaggle_keys: [{ id: "", credential_source: "environment" }],
      });
      await view.loadAccounts();
      assert.match(qs("accountsStatus").innerHTML, /data-account-check=""/);
      await view.checkAccount("");
      assert.deepEqual(requests.at(-1), ["/v1/kaggle/account", "GET"]);
    } finally {
      restore();
    }
  });

  test("A pending strong probe stays exclusive across quota redraws and permits a failed retry", async () => {
    const { createAccountsView } = await importJs("views/accounts.js");
    const { doc, qs, restore } = createFakeDom();
    try {
      const makeButton = (id, disabled = false) => ({
        dataset: { accountProbe: id },
        disabled,
        textContent: disabled ? "校验中…" : "强校验",
      });
      const originalA = makeButton("account-a");
      let buttons = [originalA, makeButton("account-b")];
      doc.querySelectorAll = () => buttons;
      const probes = [];
      const modals = [];
      let resolveQuota;
      const view = createAccountsView({
        getAuthConfig: () => ({
          can_view_keys: true,
          allowed_kaggle_key_ids: ["account-a", "account-b"],
          kaggle_keys: [{ id: "account-a" }, { id: "account-b" }],
        }),
        api: (path, options) => {
          if (path === "/v1/kaggle/accounts") {
            return new Promise((resolve) => { resolveQuota = resolve; });
          }
          assert.equal(options?.method, "POST");
          const id = new URL(path, "http://localhost").searchParams.get("kaggle_key_id");
          return new Promise((resolve, reject) => probes.push({ id, resolve, reject }));
        },
        openModal: (modal) => modals.push(modal),
        toast: () => {},
      });

      const firstA = view.probeAccount("account-a", originalA);
      assert.equal(originalA.disabled, true);
      const quota = view.loadAccounts();
      const verifyRedraw = () => {
        const html = qs("accountsStatus").innerHTML;
        assert.match(html, /data-account-probe="account-a" disabled>校验中…<\/button>/);
        assert.match(html, /data-account-probe="account-b">强校验<\/button>/);
      };
      verifyRedraw();
      resolveQuota({ accounts: [
        { kaggle_key_id: "account-a", authenticated: true },
        { kaggle_key_id: "account-b", authenticated: true },
      ] });
      await quota;
      verifyRedraw();

      const replacementA = makeButton("account-a", true);
      const buttonB = makeButton("account-b");
      buttons = [replacementA, buttonB];
      const duplicateA = view.probeAccount("account-a", replacementA);
      const firstB = view.probeAccount("account-b", buttonB);
      assert.deepEqual(probes.map(({ id }) => id), ["account-a", "account-b"]);
      assert.equal(buttonB.disabled, true);

      probes[0].reject(new Error("500 simulated probe failure"));
      await Promise.all([firstA, duplicateA]);
      assert.equal(replacementA.disabled, false);
      assert.equal(replacementA.textContent, "强校验");
      assert.equal(buttonB.disabled, true);
      assert.equal(modals.length, 1);
      assert.match(modals[0].bodyHtml, /simulated probe failure/);
      assert.equal(modals[0].returnFocusFallback(), replacementA);

      const retryA = view.probeAccount("account-a");
      assert.equal(replacementA.disabled, true);
      assert.deepEqual(probes.map(({ id }) => id), ["account-a", "account-b", "account-a"]);
      for (const probe of probes.slice(1)) probe.resolve({ ok: true, created: true, cleanup_ok: true });
      await Promise.all([firstB, retryA]);
      assert.equal(replacementA.disabled, false);
      assert.equal(buttonB.disabled, false);
    } finally {
      restore();
    }
  });
};
