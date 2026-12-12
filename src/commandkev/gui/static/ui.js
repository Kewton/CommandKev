// Shared DOM, formatting and transport helpers (no build step, no external dependencies).
// Dynamic text is inserted via textContent / DOM nodes only.

import { t, getLang } from "./i18n.js";

export const API = "/ui/api";

// ---------------------------------------------------------------------------
// DOM helpers
// ---------------------------------------------------------------------------

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = Boolean(v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c === undefined || c === null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function replace(el, ...children) {
  el.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
}

export function toast(message, kind = "ok") {
  const box = document.getElementById("toast");
  if (!box) return;
  const item = h("div", { class: `toast-item ${kind}` }, message);
  box.append(item);
  setTimeout(() => item.remove(), kind === "err" ? 8000 : 4000);
}

export async function copyText(text, message) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (_) {
    const area = h("textarea", { style: "position:fixed;left:-9999px;top:0" });
    area.value = text;
    document.body.append(area);
    area.select();
    try { document.execCommand("copy"); } catch (__) { /* ignore */ }
    area.remove();
  }
  toast(message ?? t("コピーしました"));
}

// ---------------------------------------------------------------------------
// Overlays (drawer / modal / confirm)
// ---------------------------------------------------------------------------

function overlayKeydown(e) {
  if (e.key === "Escape") {
    e.preventDefault();
    closeTopOverlay();
  }
}

let activeConfirm = null;

export function closeTopOverlay() {
  if (activeConfirm) {
    activeConfirm(false);
    return;
  }
  const modal = document.getElementById("modal-root");
  if (modal && modal.firstChild) {
    replace(modal);
    return;
  }
  closeDrawer();
}

let activeDrawerClose = null;

export function closeDrawer() {
  const cb = activeDrawerClose;
  activeDrawerClose = null;
  const root = document.getElementById("drawer-root");
  if (root) replace(root);
  if (cb) cb();
}

export function openDrawer({ title, badges = [], body = [], footer = [], onClose = null }) {
  const root = document.getElementById("drawer-root");
  if (!root) return;
  const close = () => closeDrawer();
  const backdrop = h("div", {
    class: "drawer-backdrop",
    onclick: (e) => { if (e.target === backdrop) close(); },
  },
  h("div", { class: "drawer", role: "dialog", "aria-modal": "true" },
    h("div", { class: "drawer-head" },
      h("h2", {}, title, ...badges),
      h("button", { class: "ghost small", type: "button", onclick: close }, t("閉じる")),
    ),
    h("div", { class: "drawer-body" }, ...body),
    footer.length ? h("div", { class: "drawer-foot" }, ...footer) : null,
  ));
  replace(root, backdrop);
  activeDrawerClose = onClose;
}

export function closeModal() {
  if (activeConfirm) {
    activeConfirm(false);
    return;
  }
  const root = document.getElementById("modal-root");
  if (root) replace(root);
}

export function openModal({ title, body = [], actions = [], wide = false }) {
  const root = document.getElementById("modal-root");
  if (!root) return { close: closeModal };
  const close = () => closeModal();
  const buttons = actions.length
    ? actions
    : [{ label: t("閉じる") }];
  const actionButtons = buttons.map((a) => {
    const btn = h("button", {
      type: "button",
      class: a.danger ? "danger" : a.primary ? "primary" : "",
      disabled: a.disabled,
    }, a.label);
    btn.addEventListener("click", async () => {
      if (!a.run) { close(); return; }
      btn.disabled = true;
      try {
        const keep = await a.run();
        if (keep !== false) close();
      } finally {
        if (btn.isConnected) btn.disabled = Boolean(a.disabled);
      }
    });
    return btn;
  });
  const backdrop = h("div", {
    class: "modal-backdrop",
    onclick: (e) => { if (e.target === backdrop) close(); },
  },
  h("div", { class: `modal ${wide ? "wide" : ""}`, role: "dialog", "aria-modal": "true" },
    h("h2", {}, title),
    ...body,
    h("div", { class: "modal-actions" }, ...actionButtons),
  ));
  replace(root, backdrop);
  return { close };
}

// In-page confirmation dialog (replaces window.confirm, which blocks automation and looks
// inconsistent across browsers). Resolves to true when confirmed.
export function confirmDialog(message, { okLabel, danger = false } = {}) {
  return new Promise((resolve) => {
    if (activeConfirm) activeConfirm(false);
    const root = document.getElementById("modal-root") ?? document.body;
    const prev = document.activeElement;
    let settled = false;
    const close = (result) => {
      if (settled) return;
      settled = true;
      if (activeConfirm === close) activeConfirm = null;
      document.removeEventListener("keydown", onKey, true);
      backdrop.remove();
      if (prev && prev.focus) prev.focus();
      resolve(result);
    };
    const onKey = (e) => {
      if (e.key === "Escape") { e.preventDefault(); close(false); }
    };
    const ok = h("button", { type: "button", class: danger ? "danger-solid" : "primary", onclick: () => close(true) }, okLabel ?? t("実行"));
    const dialog = h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": t("確認") },
      h("p", { class: "modal-message" }, message),
      h("div", { class: "modal-actions" },
        h("button", { type: "button", onclick: () => close(false) }, t("キャンセル")),
        ok));
    const backdrop = h("div", { class: "modal-backdrop", onclick: (e) => { if (e.target === backdrop) close(false); } }, dialog);
    root.append(backdrop);
    activeConfirm = close;
    document.addEventListener("keydown", onKey, true);
    ok.focus();
  });
}

document.addEventListener("keydown", overlayKeydown, true);

// ---------------------------------------------------------------------------
// Small presentational helpers
// ---------------------------------------------------------------------------

export const STATE_BADGE = {
  succeeded: "ok", ready: "ok", running: "info", training: "info", queued: "warn",
  pending: "warn", failed: "err", cancelled: "", skipped: "", empty: "", incomplete: "warn",
};

export function badge(text, kind) {
  return h("span", { class: `badge ${kind ?? STATE_BADGE[text] ?? ""}` }, text);
}

export function probBar(p, colorVar = "var(--accent)") {
  const pct = Math.max(0, Math.min(1, Number(p) || 0)) * 100;
  return h("div", { class: "prob-bar" },
    h("div", { class: "prob-track" },
      h("div", { class: "prob-fill", style: `width:${pct.toFixed(1)}%;background:${colorVar}` })),
    h("code", {}, fmtNum(Number(p))));
}

export function codeBox(title, code, { copyLabel } = {}) {
  return h("div", { class: "code-box" },
    h("div", { class: "code-box-head" },
      h("span", {}, title),
      h("button", {
        type: "button",
        class: "small",
        onclick: () => copyText(code, copyLabel ?? t("コピーしました")),
      }, t("コピー")),
    ),
    h("pre", {}, code),
  );
}

export function kvList(obj, keys) {
  const dl = h("dl", { class: "kv" });
  for (const k of keys || Object.keys(obj)) {
    const v = obj[k];
    if (v === undefined) continue;
    dl.append(h("dt", {}, t(k)), h("dd", {}, typeof v === "object" && v !== null ? JSON.stringify(v) : fmtNum(v)));
  }
  return dl;
}

export function metricsTable(obj, skip = []) {
  const rows = Object.entries(obj || {}).filter(
    ([k, v]) => !skip.includes(k) && (typeof v === "number" || typeof v === "string"),
  );
  if (!rows.length) return h("div", { class: "empty" }, t("なし"));
  return h("table", {}, h("tbody", {}, rows.map(([k, v]) => h("tr", {}, h("td", {}, k), h("td", { class: "num" }, fmtNum(v))))));
}

// Minimal SVG line chart for train / val loss.
export function lossChart(trainLog) {
  const series = [
    { key: "train_loss", kind: "train", color: "var(--accent)", label: "train_loss" },
    { key: "val_loss", kind: "eval", color: "var(--warn)", label: "val_loss" },
  ].map((s) => ({
    ...s,
    points: (trainLog || [])
      .filter((e) => e.kind === s.kind && typeof e[s.key] === "number")
      .map((e) => [e.step ?? e.epoch ?? 0, e[s.key]]),
  }));
  const all = series.flatMap((s) => s.points);
  const wrap = h("div", { class: "chart" });
  if (!all.length) {
    wrap.append(h("div", { class: "empty" }, t("学習ログはまだありません")));
    return wrap;
  }
  const W = 640, H = 240, P = { l: 48, r: 12, t: 10, b: 24 };
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs) || 1;
  const y0 = Math.min(0, ...ys), y1 = Math.max(...ys) || 1;
  const sx = (x) => P.l + ((x - x0) / (x1 - x0 || 1)) * (W - P.l - P.r);
  const sy = (y) => H - P.b - ((y - y0) / (y1 - y0 || 1)) * (H - P.t - P.b);
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("preserveAspectRatio", "none");
  const mk = (tag, attrs, text) => {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text !== undefined) el.textContent = text;
    svg.append(el);
    return el;
  };
  for (let i = 0; i <= 4; i++) {
    const y = y0 + ((y1 - y0) * i) / 4;
    mk("line", { x1: P.l, x2: W - P.r, y1: sy(y), y2: sy(y), stroke: "var(--border)", "stroke-width": 1 });
    mk("text", { x: P.l - 6, y: sy(y) + 4, "text-anchor": "end", "font-size": 10, fill: "var(--muted)" }, fmtNum(y));
  }
  mk("text", { x: W - P.r, y: H - 6, "text-anchor": "end", "font-size": 10, fill: "var(--muted)" }, `step ${x1}`);
  for (const s of series) {
    if (!s.points.length) continue;
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
    mk("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "vector-effect": "non-scaling-stroke" });
    for (const p of s.points) mk("circle", { cx: sx(p[0]), cy: sy(p[1]), r: 2.5, fill: s.color });
  }
  wrap.append(
    svg,
    h("div", { class: "legend" }, series.filter((s) => s.points.length).map((s) => {
      const last = s.points[s.points.length - 1][1];
      return h("span", { style: `--c:${s.color}` }, t("{label} (最新 {value})", { label: s.label, value: fmtNum(last) }));
    })),
  );
  return wrap;
}

export function stepsView(job) {
  return h("div", { class: "steps" }, (job.steps || []).map((s) => badge(`${s.name}: ${s.state}`, STATE_BADGE[s.state])));
}

// Localized wrapper around a native file input (the browser's own button text follows the OS
// locale, not the GUI language). Must be placed inside a <label> so clicks open the picker.
export function fileField(input) {
  input.classList.add("visually-hidden");
  const name = h("span", { class: "note" }, t("未選択"));
  input.addEventListener("change", () => replace(name, input.files[0]?.name ?? t("未選択")));
  return h("span", { class: "file-field" }, h("span", { class: "button" }, t("ファイルを選択")), name, input);
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

export function fmtTime(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString(getLang() === "en" ? "en-US" : "ja-JP");
}

export function fmtDuration(startIso, endIso) {
  if (!startIso) return "-";
  const end = endIso ? new Date(endIso) : new Date();
  const s = Math.max(0, Math.round((end - new Date(startIso)) / 1000));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m${s % 60}s`;
  return `${Math.floor(s / 3600)}h${Math.floor((s % 3600) / 60)}m`;
}

export function fmtNum(v) {
  if (typeof v !== "number") return v === undefined || v === null ? "-" : String(v);
  if (Number.isInteger(v)) return String(v);
  return Math.abs(v) >= 100 ? v.toFixed(1) : v.toPrecision(4);
}

export function baseName(path) {
  return String(path || "").split(/[\\/]/).filter(Boolean).pop() || String(path || "");
}

export function splitLabel(split) {
  return split === "." ? "(flat)" : split;
}

export function countsText(counts) {
  const parts = [];
  for (const kind of ["span", "guard"]) {
    const vals = ["train", "val", "test"]
      .filter((s) => counts[`${kind}_${s}`] !== undefined)
      .map((s) => `${s}:${counts[`${kind}_${s}`]}`);
    if (vals.length) parts.push(`${kind} ${vals.join(" / ")}`);
  }
  return parts.join("  ·  ") || "-";
}

export function csv(v) {
  return (v || "").split(",").map((s) => s.trim()).filter(Boolean);
}

export function shellQuote(s) {
  return `'${String(s).replace(/'/g, `'\\''`)}'`;
}

export function curlFor(method, url, body) {
  const parts = [`curl -sS -X ${method} ${shellQuote(url)}`];
  if (body !== undefined) {
    parts.push(`-H 'content-type: application/json'`, `-d ${shellQuote(JSON.stringify(body))}`);
  }
  return parts.join(" \\\n  ");
}

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

export async function api(method, path, body, { raw = false, headers = {} } = {}) {
  const opts = { method, headers: { ...headers } };
  if (body !== undefined) {
    if (body instanceof Blob || typeof body === "string") {
      opts.body = body;
    } else {
      opts.body = JSON.stringify(body);
      opts.headers["content-type"] = "application/json";
    }
  }
  const res = await fetch(API + path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch (_) { /* ignore */ }
    const err = new Error(`${res.status}: ${detail}`);
    err.status = res.status;
    throw err;
  }
  return raw ? res.text() : res.json();
}

export async function guarded(fn, okMessage) {
  try {
    const out = await fn();
    if (okMessage) toast(okMessage);
    return out;
  } catch (e) {
    toast(e.message || String(e), "err");
    return undefined;
  }
}

export async function kev(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.body = JSON.stringify(body);
    opts.headers["content-type"] = "application/json";
  }
  const t0 = performance.now();
  const res = await fetch(path, opts);
  const rtt = performance.now() - t0;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(`${res.status}: ${JSON.stringify(data.detail ?? data)}`);
  return { data, rtt };
}

export function responseMeta(data, rtt) {
  return h("div", { class: "row", style: "align-items:center;margin:8px 0" },
    badge(t("backend: {backend}", { backend: data.backend_used }), "info"),
    data.fallback_used
      ? badge(t("Fail-Open: {reason}", { reason: data.fallback_reason ?? "fallback" }), "warn")
      : badge(t("no fallback"), "ok"),
    badge(t("mode: {mode}", { mode: data.mode }), data.mode === "shadow" ? "warn" : ""),
    h("span", { class: "note" }, t("engine {ms} ms / round-trip {rtt} ms", { ms: fmtNum(data.latency_ms), rtt: fmtNum(rtt) })),
  );
}

export function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
