let unauthorizedHandler = null;

export function setUnauthorizedHandler(fn) {
  unauthorizedHandler = fn;
}

export async function api(path, options = {}) {
  const response = await fetch(path, {
    credentials: "same-origin",
    ...options,
    headers: {
      ...(options.headers || {}),
    },
  });

  if (response.status === 401) {
    if (typeof unauthorizedHandler === "function") unauthorizedHandler();
    window.location.href = "/login";
    throw new Error("unauthorized");
  }

  if (!response.ok) {
    let detail = await response.text();
    try {
      const data = JSON.parse(detail);
      detail = data.detail || detail;
    } catch (_) {}
    const message = typeof detail === "object" && detail !== null ? detail.message || JSON.stringify(detail) : detail;
    const error = new Error(`${response.status} ${message}`);
    error.status = response.status;
    error.detail = detail;
    throw error;
  }

  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) return response.json();
  return response;
}
