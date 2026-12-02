const { readFileSync } = require("node:fs");
const path = require("node:path");

function createModalFixture() {
  const fields = new Map();
  const credentialTypes = ["api_token", "key", "config_dir"];
  const field = (id) => {
    if (!fields.has(id)) {
      const listeners = new Map();
      fields.set(id, {
        value: "",
        dataset: {},
        classList: { add() {}, remove() {}, toggle() {} },
        setAttribute() {},
        addEventListener(type, listener) { listeners.set(type, listener); },
        emit(type, event = { preventDefault() {} }) { return listeners.get(type)(event); },
      });
    }
    return fields.get(id);
  };
  const tabs = credentialTypes.map((type) => {
    const tab = field(type);
    tab.dataset.credTab = type;
    return tab;
  });
  const panels = credentialTypes.map((type) => {
    const panel = field(`panel-${type}`);
    panel.dataset.credPanel = type;
    return panel;
  });
  const fixture = {
    field,
    select(type) { return field(type).emit("click"); },
    openModal(options) {
      fixture.options = options;
      return {
        element: {
          querySelector: field,
          querySelectorAll(selector) {
            return selector === "[data-cred-tab]" ? tabs : panels;
          },
        },
        close() {},
      };
    },
  };
  return fixture;
}

module.exports = ({ test, assert, importJs, createFakeDom }) => {
  test("creating a Kaggle account validates and sends only the selected credential", async () => {
    const { createUsersView } = await importJs("views/users.js");
    const dom = createFakeDom();
    const modal = createModalFixture();
    const requests = [];
    const view = createUsersView({
      openModal: modal.openModal,
      api: async (url, options) => {
        requests.push({ url, method: options.method, body: JSON.parse(options.body) });
        return {};
      },
      toast: () => {},
    });
    try {
      view.openKaggleKeyModal();
      modal.field("#mKeyId").value = "test-account";
      modal.field("#mUsername").value = "fixture_user";
      modal.field("#mApiToken").value = "KGAT_fixture";
      modal.select("key");
      const form = modal.field("#modalKaggleForm");

      await form.emit("submit");
      assert.equal(requests.length, 0);
      assert.match(modal.field("#mKaggleError").textContent, /当前所选方式/);
      modal.field("#mLegacyKey").value = "KGAT_wrong_form";
      await form.emit("submit");
      assert.equal(requests.length, 0);
      assert.match(modal.field("#mKaggleError").textContent, /请填写在「API Token」一栏/);

      modal.field("#mLegacyKey").value = "  fixture-legacy  ";
      await form.emit("submit");
      assert.deepEqual(requests, [{
        url: "/v1/auth/kaggle-keys",
        method: "POST",
        body: { id: "test-account", username: "fixture_user", key: "fixture-legacy" },
      }]);
    } finally {
      dom.restore();
    }
  });

  test("editing with a blank selected credential preserves the stored value", async () => {
    const { createUsersView } = await importJs("views/users.js");
    const dom = createFakeDom();
    const modal = createModalFixture();
    const requests = [];
    const authConfig = { kaggle_keys: [{ id: "test-account", username: "original_user" }] };
    const view = createUsersView({
      openModal: modal.openModal,
      api: async (url, options) => {
        requests.push({ url, method: options.method, body: JSON.parse(options.body) });
        return authConfig;
      },
      toast: () => {},
    });
    try {
      view.renderAuthConfig(authConfig);
      view.openKaggleKeyModal("test-account");
      modal.field("#mUsername").value = "updated_user";
      modal.field("#mApiToken").value = "KGAT_hidden";
      modal.field("#mLegacyKey").value = "KGAT_hidden_and_invalid";
      modal.select("config_dir");
      const form = modal.field("#modalKaggleForm");
      await form.emit("submit");

      view.openKaggleKeyModal("test-account");
      modal.select("config_dir");
      modal.field("#mConfigDir").value = "  /fixture/.kaggle  ";
      await form.emit("submit");
      assert.deepEqual(requests, [
        {
          url: "/v1/auth/kaggle-keys/test-account",
          method: "PATCH",
          body: { username: "updated_user" },
        },
        {
          url: "/v1/auth/kaggle-keys/test-account",
          method: "PATCH",
          body: { username: "updated_user", config_dir: "/fixture/.kaggle" },
        },
      ]);
    } finally {
      dom.restore();
    }
  });

  test("account grants explain task and management access in both admin configurations", async () => {
    const { createUsersView } = await importJs("views/users.js");
    const dom = createFakeDom();
    const modal = createModalFixture();
    const view = createUsersView({ openModal: modal.openModal });
    try {
      for (const configured of [false, true]) {
        view.renderAuthConfig({ management_token_configured: configured, can_manage_auth: true, can_view_keys: true });
        view.openAddUserModal();
        const { bodyHtml } = modal.options;
        assert.match(bodyHtml, /aria-describedby="mAccountAccessHint"/);
        const hint = bodyHtml.match(/<p id="mAccountAccessHint"[^>]*>(.*?)<\/p>/s)?.[1];
        assert.match(hint, /通配权限.*其他用户的任务/);
        assert.match(hint, /逐项选中所有现有账号.*只能访问自己的任务.*新增账号需另行授权/);
        if (configured) {
          assert.match(hint, /配置管理权限仅由独立管理密钥授予/);
          assert.doesNotMatch(hint, /此授权还会授予管理员权限/);
        } else {
          assert.match(hint, /此授权还会授予管理员权限，可管理用户和账号/);
          assert.doesNotMatch(hint, /配置管理权限仅由独立管理密钥授予/);
        }
      }
    } finally {
      dom.restore();
    }
    const login = readFileSync(path.join(__dirname, "../app/static/login.html"), "utf8");
    assert.match(login, /任务访问范围取决于授权/);
    assert.match(login, /通配授权.*其他用户的任务/);
  });
};
