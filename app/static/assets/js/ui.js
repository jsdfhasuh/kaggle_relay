import { escapeHtml } from "./format.js";

const layers = [];
const tabStops = "a[href], button, input, select, textarea, summary, [tabindex]";
let dialogSequence = 0;

export function qs(id) {
  return document.getElementById(id);
}

function canFocus(element) {
  return element?.isConnected
    && !element.matches(":disabled")
    && !element.closest("[hidden], [inert]")
    && element.getClientRects().length > 0
    && getComputedStyle(element).visibility === "visible";
}

function tabTargets(panel) {
  return [...panel.querySelectorAll(tabStops)].filter((element) => {
    if (element.tabIndex < 0 || !canFocus(element)) return false;
    const closedDisclosure = element.closest("details:not([open])");
    return !closedDisclosure || element === closedDisclosure.querySelector("summary");
  });
}

function focusFirst(layer) {
  const element = canFocus(layer.initialFocus) ? layer.initialFocus : tabTargets(layer.panel)[0] || layer.panel;
  element.focus({ preventScroll: true });
}

function handleLayerKey(event) {
  const layer = layers.at(-1);
  if (!layer || event.isComposing) return;
  if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation();
    if (!event.repeat) layer.onEscape();
  } else if (event.key === "Tab") {
    event.preventDefault();
    const targets = tabTargets(layer.panel);
    const last = targets.length - 1;
    const current = targets.indexOf(document.activeElement);
    const next = event.shiftKey
      ? (current <= 0 ? last : current - 1)
      : (current === last ? 0 : current + 1);
    (targets[next] || layer.panel).focus();
  }
}

function syncLayers() {
  const top = layers.at(-1);
  document.querySelectorAll(".topbar, .shell").forEach((element) => {
    element.inert = !!top;
  });
  layers.forEach(({ panel }) => {
    panel.inert = panel !== top.panel;
  });
}

export function activateLayer(panel, {
  initialFocus,
  returnFocus = document.activeElement,
  returnFocusFallback,
  onEscape,
}) {
  if (layers.some((layer) => layer.panel === panel)) return;
  if (!layers.length) document.addEventListener("keydown", handleLayerKey);
  panel.setAttribute("tabindex", "-1");
  const layer = { panel, initialFocus, returnFocus, returnFocusFallback, onEscape };
  layers.push(layer);
  syncLayers();
  focusFirst(layer);
}

export function deactivateLayer(panel) {
  const index = layers.findIndex((layer) => layer.panel === panel);
  if (index === -1) return;
  const [closed] = layers.splice(index, 1);
  syncLayers();
  const top = layers.at(-1);
  if (!top) document.removeEventListener("keydown", handleLayerKey);
  if (index < layers.length) return;

  const candidates = [closed.returnFocus, closed.returnFocusFallback?.()];
  const target = candidates.find((element) => canFocus(element) && (!top || top.panel.contains(element)));
  if (target) {
    target.focus({ preventScroll: true });
  } else if (top) {
    focusFirst(top);
  } else {
    document.querySelector('[data-page-nav][aria-current="page"]')?.focus({ preventScroll: true });
  }
}

export function toast(message, { error = false, duration = 3200 } = {}) {
  const stack = qs("toastStack");
  if (!stack) return;
  const item = document.createElement("div");
  item.className = error ? "toast is-error" : "toast";
  item.setAttribute("role", "status");
  item.textContent = message;
  stack.appendChild(item);
  setTimeout(() => item.remove(), duration);
}

export function confirmDialog({
  title,
  description = "",
  confirmText = "确认",
  cancelText = "取消",
  danger = false,
  signal,
}) {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve(false);
      return;
    }

    const root = qs("modalRoot");
    if (!root) {
      resolve(window.confirm(`${title}\n${description}`));
      return;
    }

    const opener = document.activeElement;
    const titleId = `modalTitle${++dialogSequence}`;
    const backdrop = document.createElement("div");
    backdrop.className = "modal-backdrop";
    backdrop.innerHTML = `
      <div class="modal" role="alertdialog" aria-modal="true" aria-labelledby="${titleId}">
        <div class="modal-header">
          <h3 id="${titleId}" class="modal-title">${escapeHtml(title)}</h3>
          <button type="button" class="btn btn-ghost btn-icon" data-modal-cancel aria-label="关闭">✕</button>
        </div>
        <div class="modal-body">
          ${description ? `<p class="callout-text wrap">${escapeHtml(description)}</p>` : ""}
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" data-modal-cancel>${escapeHtml(cancelText)}</button>
          <button type="button" class="btn ${danger ? "btn-danger-solid" : "btn-accent"}" data-modal-ok>${escapeHtml(confirmText)}</button>
        </div>
      </div>
    `;

    const panel = backdrop.querySelector(".modal");
    let settled = false;
    const cancel = () => cleanup(false);
    const cleanup = (result) => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener("abort", cancel);
      backdrop.remove();
      deactivateLayer(panel);
      resolve(result);
    };

    backdrop.addEventListener("click", (event) => {
      if (event.target === backdrop || event.target.closest("[data-modal-cancel]")) {
        cancel();
      } else if (event.target.closest("[data-modal-ok]")) {
        cleanup(true);
      }
    });

    signal?.addEventListener("abort", cancel, { once: true });
    root.appendChild(backdrop);
    activateLayer(panel, {
      initialFocus: backdrop.querySelector(danger ? ".modal-footer [data-modal-cancel]" : "[data-modal-ok]"),
      returnFocus: opener,
      onEscape: cancel,
    });
  });
}

export function openModal({
  title, bodyHtml, footerHtml = "", wide = false, onClose = null, returnFocus, returnFocusFallback,
}) {
  const root = qs("modalRoot");
  if (!root) return null;

  const titleId = `modalTitle${++dialogSequence}`;
  const backdrop = document.createElement("div");
  backdrop.className = "modal-backdrop";
  backdrop.innerHTML = `
    <div class="modal ${wide ? "modal-wide" : ""}" role="dialog" aria-modal="true" aria-labelledby="${titleId}">
      <div class="modal-header">
        <h3 id="${titleId}" class="modal-title">${escapeHtml(title)}</h3>
        <button type="button" class="btn btn-ghost btn-icon" data-modal-close aria-label="关闭">✕</button>
      </div>
      <div class="modal-body">${bodyHtml}</div>
      ${footerHtml ? `<div class="modal-footer">${footerHtml}</div>` : ""}
    </div>
  `;

  const panel = backdrop.querySelector(".modal");
  const close = () => {
    if (!backdrop.isConnected) return;
    backdrop.remove();
    deactivateLayer(panel);
    if (typeof onClose === "function") onClose();
  };

  backdrop.addEventListener("click", (event) => {
    if (event.target === backdrop || event.target.closest("[data-modal-close]")) {
      close();
    }
  });

  root.appendChild(backdrop);
  activateLayer(panel, {
    initialFocus: [...panel.querySelectorAll(".modal-body input, .modal-body select, .modal-body textarea")].find(canFocus),
    returnFocus,
    returnFocusFallback,
    onEscape: close,
  });
  return { element: backdrop, close };
}

export async function copyText(text) {
  if (!navigator?.clipboard?.writeText) return false;
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (_) {
    return false;
  }
}

export function renderStatusPill(tone, label, live = false) {
  const dotClass = live ? `dot ${tone} pulse` : `dot ${tone}`;
  return `<span class="pill ${escapeHtml(tone)}"><span class="${dotClass}"></span>${escapeHtml(label)}</span>`;
}
