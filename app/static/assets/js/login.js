const form = document.getElementById("loginForm");
const tokenInput = document.getElementById("token");
const toggleBtn = document.getElementById("toggleToken");
const button = document.getElementById("loginButton");
const errorBox = document.getElementById("error");

toggleBtn?.addEventListener("click", () => {
  const show = tokenInput.type === "password";
  tokenInput.type = show ? "text" : "password";
  toggleBtn.textContent = show ? "隐藏" : "显示";
});

form?.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  errorBox.textContent = "";

  const token = tokenInput.value.trim();
  if (!token) {
    errorBox.textContent = "请输入访问 Token 或管理密钥";
    errorBox.hidden = false;
    tokenInput.focus();
    return;
  }

  button.disabled = true;
  button.textContent = "登录中…";
  try {
    const response = await fetch("/v1/ui/login", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
    });
    if (!response.ok) {
      let message =
        response.status === 429
          ? "登录失败次数过多，请稍后再试"
          : "登录失败，请检查 Token 是否正确";
      try {
        const data = await response.json();
        if (data.detail && response.status !== 401) message = data.detail;
      } catch (_) {}
      throw new Error(message);
    }
    window.location.href = "/ui";
  } catch (error) {
    errorBox.textContent = error.message || String(error);
    errorBox.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "登录";
  }
});
