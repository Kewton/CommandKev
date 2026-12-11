// CommandKev GUI (no build step, no external dependencies).
// All dynamic text is inserted via textContent / DOM nodes (no raw HTML string assignment) to avoid injection.

import { t, getLang, setLang } from "./i18n.js";

const API = "/ui/api";
const POLL_MS = 2500;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c === undefined || c === null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

function replace(el, ...children) {
  el.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
}

function toast(message, kind = "ok") {
  const box = document.getElementById("toast");
  const item = h("div", { class: kind }, message);
  box.append(item);
  setTimeout(() => item.remove(), kind === "err" ? 8000 : 4000);
}

// In-page confirmation dialog (replaces window.confirm, which blocks automation and looks
// inconsistent across browsers). Resolves to true when confirmed.
function confirmDialog(message, { okLabel, danger = false } = {}) {
  return new Promise((resolve) => {
    const prev = document.activeElement;
    const close = (result) => {
      document.removeEventListener("keydown", onKey, true);
      backdrop.remove();
      if (prev && prev.focus) prev.focus();
      resolve(result);
    };
    const onKey = (e) => {
      if (e.key === "Escape") { e.preventDefault(); close(false); }
    };
    const ok = h("button", { class: danger ? "danger-solid" : "primary", onclick: () => close(true) }, okLabel ?? t("実行"));
    const dialog = h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": t("確認") },
      h("p", { class: "modal-message" }, message),
      h("div", { class: "modal-actions" },
        h("button", { onclick: () => close(false) }, t("キャンセル")),
        ok));
    const backdrop = h("div", { class: "modal-backdrop", onclick: (e) => { if (e.target === backdrop) close(false); } }, dialog);
    document.body.append(backdrop);
    document.addEventListener("keydown", onKey, true);
    ok.focus();
  });
}

async function api(method, path, body, { raw = false, headers = {} } = {}) {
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

async function guarded(fn, okMessage) {
  try {
    const out = await fn();
    if (okMessage) toast(okMessage);
    return out;
  } catch (e) {
    toast(e.message || String(e), "err");
    return undefined;
  }
}

// Localized wrapper around a native file input (the browser's own button text follows the OS
// locale, not the GUI language). Must be placed inside a <label> so clicks open the picker.
function fileField(input) {
  input.classList.add("visually-hidden");
  const name = h("span", { class: "note" }, t("未選択"));
  input.addEventListener("change", () => replace(name, input.files[0]?.name ?? t("未選択")));
  return h("span", { class: "file-field" }, h("span", { class: "button" }, t("ファイルを選択")), name, input);
}

function baseName(path) {
  return String(path || "").split(/[\\/]/).filter(Boolean).pop() || String(path || "");
}

function modelPath(id) {
  return "/models/" + id.split("/").map(encodeURIComponent).join("/");
}

function fmtTime(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString(getLang() === "en" ? "en-US" : "ja-JP");
}

function fmtDuration(startIso, endIso) {
  if (!startIso) return "-";
  const end = endIso ? new Date(endIso) : new Date();
  const s = Math.max(0, Math.round((end - new Date(startIso)) / 1000));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m${s % 60}s`;
  return `${Math.floor(s / 3600)}h${Math.floor((s % 3600) / 60)}m`;
}

function fmtNum(v) {
  if (typeof v !== "number") return v === undefined || v === null ? "-" : String(v);
  if (Number.isInteger(v)) return String(v);
  return Math.abs(v) >= 100 ? v.toFixed(1) : v.toPrecision(4);
}

const STATE_BADGE = {
  succeeded: "ok", ready: "ok", running: "info", training: "info", queued: "warn",
  pending: "warn", failed: "err", cancelled: "", skipped: "", empty: "", incomplete: "warn",
};

function badge(text, kind) {
  return h("span", { class: `badge ${kind ?? STATE_BADGE[text] ?? ""}` }, text);
}

function splitLabel(split) {
  return split === "." ? "(flat)" : split;
}

function countsText(counts) {
  const parts = [];
  for (const kind of ["span", "guard"]) {
    const vals = ["train", "val", "test"]
      .filter((s) => counts[`${kind}_${s}`] !== undefined)
      .map((s) => `${s}:${counts[`${kind}_${s}`]}`);
    if (vals.length) parts.push(`${kind} ${vals.join(" / ")}`);
  }
  return parts.join("  ·  ") || "-";
}

function kvList(obj, keys) {
  const dl = h("dl", { class: "kv" });
  for (const k of keys || Object.keys(obj)) {
    const v = obj[k];
    if (v === undefined) continue;
    dl.append(h("dt", {}, t(k)), h("dd", {}, typeof v === "object" && v !== null ? JSON.stringify(v) : fmtNum(v)));
  }
  return dl;
}

function metricsTable(obj, skip = []) {
  const rows = Object.entries(obj || {}).filter(
    ([k, v]) => !skip.includes(k) && (typeof v === "number" || typeof v === "string"),
  );
  if (!rows.length) return h("div", { class: "empty" }, t("なし"));
  return h("table", {}, h("tbody", {}, rows.map(([k, v]) => h("tr", {}, h("td", {}, k), h("td", { class: "num" }, fmtNum(v))))));
}

// Minimal SVG line chart for train / val loss.
function lossChart(trainLog) {
  const series = [
    { key: "train_loss", kind: "train", color: "var(--accent)", label: "train_loss" },
    { key: "val_loss", kind: "eval", color: "var(--warn)", label: "val_loss" },
  ].map((s) => ({
    ...s,
    points: trainLog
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

function stepsView(job) {
  return h("div", { class: "steps" }, (job.steps || []).map((s) => badge(`${s.name}: ${s.state}`, STATE_BADGE[s.state])));
}

// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

const store = {
  info: null,
  datasets: [],
  models: [],
  presets: [],
  officialPresets: [],
  jobs: [],
  serving: null,
};

async function loadAll() {
  const [datasets, models, presets, officialPresets, jobs, serving] = await Promise.all([
    api("GET", "/datasets"),
    api("GET", "/models"),
    api("GET", "/presets"),
    api("GET", "/official-presets"),
    api("GET", "/jobs"),
    api("GET", "/serving"),
  ]);
  Object.assign(store, { datasets, models, presets, officialPresets, jobs, serving });
}

function activeJobs() {
  return store.jobs.filter((j) => j.state === "queued" || j.state === "running");
}

function renderStatus() {
  const el = document.getElementById("status");
  const active = activeJobs();
  replace(
    el,
    store.serving ? badge(t("推論: {model}", { model: store.serving.model_id ?? "heuristic" }), "info") : null,
    store.serving?.switching ? [" ", badge(t("切替中"), "warn")] : null,
    " ",
    active.length ? badge(t("実行中ジョブ {n}", { n: active.length }), "warn") : null,
    " ",
    store.info ? `v${store.info.version} · ${t("ワークスペース: {name}", { name: baseName(store.info.workspace) })}` : "",
  );
}

// ---------------------------------------------------------------------------
// Data view
// ---------------------------------------------------------------------------

const DataView = {
  selected: null,

  mount(root) {
    this.list = h("div");
    this.detail = h("div");
    const synth = h("form", { onsubmit: (e) => this.submitSynthetic(e) },
      h("div", { class: "row" },
        h("label", {}, t("データセット名"), h("input", { name: "name", required: true, placeholder: "syn-001" })),
        h("label", {}, t("タスク数"), h("input", { name: "num_tasks", type: "number", min: 1, value: 24 })),
        h("label", {}, "seed", h("input", { name: "seed", type: "number", value: 42 })),
      ),
      h("div", { class: "row" },
        h("label", {}, t("検証比率"), h("input", { name: "val_ratio", type: "number", step: "0.05", min: 0.05, max: 0.95, value: 0.25 })),
        h("label", {}, t("分割キー"), h("select", { name: "group_key" }, h("option", {}, "task_id"), h("option", {}, "repo"))),
      ),
      h("label", {}, t("除外タスクID（カンマ区切り・任意）"), h("input", { name: "exclude", placeholder: "task-0001,task-0002" })),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("合成データを生成"))),
    );
    const upload = h("form", { onsubmit: (e) => this.submitTraces(e) },
      h("div", { class: "row" },
        h("label", {}, t("データセット名"), h("input", { name: "name", required: true, placeholder: "traces-001" })),
        h("label", {}, t("検証比率"), h("input", { name: "val_ratio", type: "number", step: "0.05", min: 0.05, max: 0.95, value: 0.25 })),
        h("label", {}, t("分割キー"), h("select", { name: "group_key" }, h("option", {}, "task_id"), h("option", {}, "repo"))),
      ),
      h("label", {}, t("トレース JSONL（AgentTraceRecord）"), fileField(h("input", { name: "file", type: "file", accept: ".jsonl,.ndjson,application/x-ndjson", required: true }))),
      h("label", {}, t("除外タスクID（カンマ区切り・任意）"), h("input", { name: "exclude" })),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("アップロードして抽出"))),
    );
    const corpus = h("form", { onsubmit: (e) => this.submitCorpus(e) },
      h("div", { class: "row" },
        h("label", {}, t("データセット名"), h("input", { name: "name", required: true, placeholder: "swe-001" })),
        h("label", {}, t("HF データセット ID"), h("input", { name: "dataset_id", value: "SWE-bench/SWE-smith-trajectories" })),
      ),
      h("div", { class: "row" },
        h("label", {}, t("resolved 件数"), h("input", { name: "resolved", type: "number", min: 0, value: 50 })),
        h("label", {}, t("unresolved 件数"), h("input", { name: "unresolved", type: "number", min: 0, value: 50 })),
        h("label", {}, "seed", h("input", { name: "seed", type: "number", value: 42 })),
      ),
      h("label", {}, t("ホールドアウトリポジトリ（カンマ区切り・任意）"), h("input", { name: "holdout" })),
      h("label", {}, t("除外タスクID（カンマ区切り・任意）"), h("input", { name: "exclude" })),
      h("p", { class: "note" }, t("git replay（ローカルリポジトリの再生・テスト実行）は安全のため CLI 専用です: kev corpus build --replay-repo ...")),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("コーパスを構築"))),
    );
    const createTabs = this.makeTabs([
      [t("合成データ"), synth],
      [t("トレースをアップロード"), upload],
      [t("公開 SWE コーパス"), corpus],
    ]);
    replace(root,
      h("section", { class: "panel" }, h("h2", {}, t("データセット"), h("span", { class: "actions" }, h("button", { onclick: () => refresh() }, t("再読込")))), this.list),
      this.detail,
      h("section", { class: "panel" }, h("h2", {}, t("データセットを作成")), createTabs),
    );
  },

  makeTabs(items) {
    const bar = h("div", { class: "tabs" });
    const body = h("div");
    const buttons = items.map(([label, content], i) => {
      const b = h("button", { type: "button", onclick: () => select(i) }, label);
      bar.append(b);
      return b;
    });
    const select = (i) => {
      buttons.forEach((b, j) => b.classList.toggle("active", i === j));
      replace(body, items[i][1]);
    };
    select(0);
    return h("div", {}, bar, body);
  },

  refresh() {
    const rows = store.datasets.map((d) =>
      h("tr", { class: `clickable ${this.selected === d.name ? "selected" : ""}`, onclick: () => this.select(d.name) },
        h("td", {}, d.name),
        h("td", {}, badge(d.layout, "")),
        h("td", {}, d.source),
        h("td", {}, badge(d.status)),
        h("td", {}, d.splits.map((s) => h("div", {}, h("code", {}, splitLabel(s.split)), " ", countsText(s.counts)))),
        h("td", {}, fmtTime(d.created_at)),
      ));
    replace(this.list, rows.length
      ? h("table", {}, h("thead", {}, h("tr", {}, [t("名前"), t("構造"), t("作成元"), t("状態"), t("split / 件数"), t("作成日時")].map((t) => h("th", {}, t)))), h("tbody", {}, rows))
      : h("div", { class: "empty" }, t("データセットがありません。下のフォームから作成してください。")));
    if (this.selected && !store.datasets.some((d) => d.name === this.selected)) {
      this.selected = null;
      replace(this.detail);
    }
  },

  async select(name) {
    this.selected = name;
    this.refresh();
    const d = await guarded(() => api("GET", `/datasets/${encodeURIComponent(name)}`));
    if (!d) return;
    const splitSel = h("select", {}, d.splits.map((s) => h("option", { value: s.split }, splitLabel(s.split))));
    const files = ["span_train", "span_val", "span_test", "guard_train", "guard_val", "guard_test"];
    if (d.layout === "corpus") files.push("all_span", "all_guard");
    if (d.source === "traces") files.push("traces");
    if (d.source === "synthetic") files.push("synthetic_traces");
    const fileSel = h("select", {}, files.map((f) => h("option", {}, f)));
    const out = h("pre", {}, t("プレビューを選択してください"));
    const doPreview = async () => {
      const q = new URLSearchParams({ split: splitSel.value || ".", file: fileSel.value, limit: 5 });
      const res = await guarded(() => api("GET", `/datasets/${encodeURIComponent(name)}/preview?${q}`));
      if (res) out.textContent = res.rows.length ? res.rows.map((r) => JSON.stringify(r, null, 2)).join("\n\n") : t("(空)");
    };
    replace(this.detail, h("section", { class: "panel" },
      h("h2", {}, t("データセット: {name}", { name }), h("span", { class: "actions" },
        h("button", { onclick: () => (location.hash = `#train?dataset=${encodeURIComponent(name)}`) }, t("このデータで学習")),
        h("button", { class: "danger", onclick: () => this.remove(name) }, t("削除")),
      )),
      h("div", { class: "grid2" },
        h("div", {},
          kvList({ 構造: d.layout, 作成元: d.source, 状態: d.status, 作成日時: fmtTime(d.created_at), ...(d.all_counts || {}) }),
          h("h3", {}, t("パラメータ")), h("pre", {}, JSON.stringify(d.manifest.params ?? {}, null, 2)),
          d.holdout_repos ? [h("h3", {}, t("ホールドアウトリポジトリ")), h("pre", {}, JSON.stringify(d.holdout_repos))] : null,
          d.manifest.job_id ? h("p", { class: "note" }, t("作成ジョブ: "), h("a", { href: `#jobs?id=${d.manifest.job_id}` }, d.manifest.job_id)) : null,
        ),
        h("div", {},
          h("div", { class: "row" }, h("label", {}, "split", splitSel), h("label", {}, t("ファイル"), fileSel), h("button", { onclick: doPreview }, t("プレビュー"))),
          h("div", { style: "margin-top:8px" }, out),
        ),
      ),
    ));
    if (d.splits.length) doPreview();
  },

  async remove(name) {
    if (!(await confirmDialog(t("データセット「{name}」を削除しますか？", { name }), { okLabel: t("削除"), danger: true }))) return;
    const ok = await guarded(() => api("DELETE", `/datasets/${encodeURIComponent(name)}`), t("削除しました"));
    if (ok) { this.selected = null; replace(this.detail); await refresh(); }
  },

  excludeList(v) {
    return (v || "").split(",").map((s) => s.trim()).filter(Boolean);
  },

  async submitSynthetic(e) {
    e.preventDefault();
    const f = new FormData(e.target);
    const job = await guarded(() => api("POST", "/datasets/synthetic", {
      name: f.get("name"), num_tasks: Number(f.get("num_tasks")), seed: Number(f.get("seed")),
      val_ratio: Number(f.get("val_ratio")), group_key: f.get("group_key"), exclude_task_ids: this.excludeList(f.get("exclude")),
    }), t("合成データの生成を開始しました"));
    if (job) await refresh();
  },

  async submitTraces(e) {
    e.preventDefault();
    const f = new FormData(e.target);
    const file = f.get("file");
    const q = new URLSearchParams({ val_ratio: f.get("val_ratio"), group_key: f.get("group_key"), exclude_task_ids: f.get("exclude") || "" });
    const job = await guarded(() => api("POST", `/datasets/${encodeURIComponent(f.get("name"))}/traces?${q}`, file, {
      headers: { "content-type": "application/x-ndjson" },
    }), t("アップロードしました。抽出ジョブを開始します"));
    if (job) await refresh();
  },

  async submitCorpus(e) {
    e.preventDefault();
    const f = new FormData(e.target);
    const job = await guarded(() => api("POST", "/datasets/corpus", {
      name: f.get("name"), dataset_id: f.get("dataset_id"), resolved: Number(f.get("resolved")),
      unresolved: Number(f.get("unresolved")), seed: Number(f.get("seed")),
      holdout_repos: this.excludeList(f.get("holdout")), exclude_task_ids: this.excludeList(f.get("exclude")),
    }), t("コーパス構築を開始しました"));
    if (job) await refresh();
  },
};

// ---------------------------------------------------------------------------
// Models view
// ---------------------------------------------------------------------------

const ModelsView = {
  selected: null,
  detailData: null,

  mount(root, params) {
    this.list = h("div");
    this.official = h("div");
    this.detail = h("div");
    if (params.get("id")) this.selected = params.get("id");
    this.pendingSelect = this.selected;
    this.wasBusy = false;
    replace(root,
      h("section", { class: "panel" }, h("h2", {}, t("モデル"), h("span", { class: "actions" }, h("button", { onclick: () => refresh() }, t("再読込")))), this.list),
      h("section", { class: "panel" }, h("h2", {}, t("公式プリセット"), h("span", { class: "actions" }, h("button", { onclick: () => refresh() }, t("再読込")))), this.official),
      this.detail,
      this.importPanel(),
    );
  },

  officialPulling(name) {
    return activeJobs().some((j) => j.target?.preset === name);
  },

  async pullOfficial(p) {
    const job = await guarded(() => api("POST", `/official-presets/${encodeURIComponent(p.name)}/pull`), t("「{name}」の Pull を開始しました", { name: p.name }));
    if (job) await refresh();
  },

  async serveOfficial(p) {
    if (await switchServing(p.model_id)) location.hash = "#inference";
  },

  refreshOfficial() {
    const items = store.officialPresets || [];
    if (!items.length) {
      replace(this.official, h("div", { class: "empty" }, t("公式プリセットがありません")));
      return;
    }
    const rows = items.map((p) => {
      const pulling = this.officialPulling(p.name);
      const isServing = store.serving?.model_id === p.model_id;
      const disabled = isServing || Boolean(store.serving?.switching);
      return h("tr", {},
        h("td", {}, h("code", {}, p.name)),
        h("td", {}, p.backbone_id ?? ""),
        h("td", {}, p.description ?? ""),
        h("td", {}, p.downloaded ? badge(t("取得済み"), "ok") : badge(t("未取得"), "")),
        h("td", {}, p.downloaded
          ? h("button", { disabled, title: isServing ? t("既に推論中です") : undefined, onclick: () => this.serveOfficial(p) }, t("Serve"))
          : pulling
            ? badge(t("Pull 中"), "warn")
            : h("button", { class: "primary", onclick: () => this.pullOfficial(p) }, t("Pull"))),
      );
    });
    replace(this.official, h("table", {},
      h("thead", {}, h("tr", {}, [t("名前"), "backbone", t("説明"), t("状態"), t("操作")].map((x) => h("th", {}, x)))),
      h("tbody", {}, rows)));
  },

  // Import externally trained weights (e.g. Google Colab) into workspace/models/<name>.
  importPanel() {
    const files = {
      "model.safetensors": h("input", { type: "file", accept: ".safetensors", required: true }),
      "model.head_meta.json": h("input", { type: "file", accept: ".json", required: true }),
      "train_log.jsonl": h("input", { type: "file", accept: ".jsonl" }),
      "eval.json": h("input", { type: "file", accept: ".json" }),
      "calibration.json": h("input", { type: "file", accept: ".json" }),
    };
    const name = h("input", { required: true, placeholder: "colab-qwen3-0.6b-001" });
    const source = h("input", { value: "colab" });
    const presetSel = h("select");
    const metaInfo = h("div", { class: "note" });
    const status = h("div");
    let metaBackbone = null;

    const fillPresets = () => {
      const train = store.presets.filter((p) => p.kind === "train");
      const match = train.filter((p) => metaBackbone && p.backbone_id === metaBackbone);
      const rest = train.filter((p) => !match.includes(p));
      replace(presetSel,
        h("option", { value: "" }, t("(割り当てない — 推論のみ)")),
        match.map((p, i) => h("option", { value: p.name, selected: i === 0 }, t("{name}  ({backbone}) ✓ backbone 一致", { name: p.name, backbone: p.backbone_id }))),
        rest.map((p) => h("option", { value: p.name }, `${p.name}  (${p.backbone_id ?? "?"})`)));
    };
    files["model.head_meta.json"].addEventListener("change", async () => {
      const f = files["model.head_meta.json"].files[0];
      metaBackbone = null;
      if (f) {
        try {
          const meta = JSON.parse(await f.text());
          metaBackbone = meta.backbone_id ?? null;
          replace(metaInfo, `head_meta: backbone_id=${meta.backbone_id}, hidden_size=${meta.hidden_size}, heads=${Object.keys(meta.heads || {}).join(", ")}, created_by_backend=${meta.created_by_backend ?? "?"}`);
          if (!name.value && meta.backbone_id) name.value = `import-${meta.backbone_id.split("/").pop().toLowerCase().replace(/[^a-z0-9._-]+/g, "-")}`;
        } catch (_) {
          replace(metaInfo, t("head_meta.json を JSON として読めません"));
        }
      }
      fillPresets();
    });
    fillPresets();
    // Presets may not be loaded yet on first mount; refill once they arrive.
    this.refillImportPresets = () => { if (presetSel.options.length <= 1) fillPresets(); };

    const submit = async (e) => {
      e.preventDefault();
      const model = name.value.trim();
      const enc = encodeURIComponent(model);
      replace(status, t("アップロード中…"));
      try {
        for (const [fname, input] of Object.entries(files)) {
          const file = input.files[0];
          if (!file) continue;
          replace(status, t("アップロード中: {file}", { file: fname }));
          await api("PUT", `/model-imports/${enc}/files/${encodeURIComponent(fname)}`, file, { headers: { "content-type": "application/octet-stream" } });
        }
        replace(status, t("検証中…"));
        const info = await api("POST", `/model-imports/${enc}/commit`, { preset: presetSel.value || null, source: source.value || "import" });
        replace(status, badge(t("取り込み完了"), "ok"));
        toast(t("「{id}」を取り込みました", { id: info.id }));
        this.selected = info.id;
        this.pendingSelect = info.id;
        await refresh();
      } catch (err) {
        replace(status, h("p", { class: "warnbox", style: "color:var(--err);background:var(--err-weak)" }, err.message));
        await api("DELETE", `/model-imports/${enc}`).catch(() => null);
      }
    };

    return h("section", { class: "panel" },
      h("h2", {}, t("モデルを取り込む（Colab 等で学習した重み）")),
      h("form", { onsubmit: submit },
        h("div", { class: "row" },
          h("label", {}, t("model.safetensors（必須）"), fileField(files["model.safetensors"])),
          h("label", {}, t("model.head_meta.json（必須）"), fileField(files["model.head_meta.json"])),
        ),
        metaInfo,
        h("div", { class: "row" },
          h("label", {}, t("train_log.jsonl（任意）"), fileField(files["train_log.jsonl"])),
          h("label", {}, t("eval.json（任意）"), fileField(files["eval.json"])),
          h("label", {}, t("calibration.json（任意）"), fileField(files["calibration.json"])),
        ),
        h("div", { class: "row" },
          h("label", {}, t("モデル名"), name),
          h("label", { style: "flex:0 1 140px" }, t("取得元ラベル"), source),
          h("label", { style: "flex:2 1 300px" }, t("学習設定（プリセット）"), presetSel),
        ),
        h("p", { class: "note" }, t("較正（kev calibrate）済みの model.safetensors と model.head_meta.json の組を選んでください。SHA-256 で組の一致を検証します（best.safetensors との取り違えはエラーになります）。プリセットを割り当てると、ローカルで較正・評価・ベンチが行えます。")),
        h("div", { class: "row", style: "align-items:center" }, h("button", { class: "primary", type: "submit" }, t("取り込む")), status),
      ),
    );
  },

  headline(m) {
    const pick = ["recall_at_budget", "guard_f1", "guard_fpr", "span_ece"];
    return pick.filter((k) => m.metrics?.[k] !== undefined).map((k) => `${k}=${fmtNum(m.metrics[k])}`).join("  ");
  },

  refresh() {
    this.refillImportPresets?.();
    this.refreshOfficial();
    const rows = store.models.map((m) =>
      h("tr", { class: `clickable ${this.selected === m.id ? "selected" : ""}`, onclick: () => this.select(m.id) },
        h("td", {}, m.name, " ", m.serving ? badge(t("推論中"), "info") : null),
        h("td", {}, badge(m.source === "preset" ? t("preset (読取専用)") : "workspace", m.source === "preset" ? "" : "info"),
          m.origin && !["synthetic", "traces"].includes(m.origin) && m.source !== "preset" ? [" ", badge(t("取込: {origin}", { origin: m.origin }), "warn")] : null,
          m.source === "workspace" && m.has_weights && !m.has_config ? [" ", badge(t("設定未割当"), "")] : null),
        h("td", {}, badge(m.status)),
        h("td", {}, m.backbone_id ?? "-"),
        h("td", {}, (m.heads || []).join(", ")),
        h("td", {}, m.calibrated ? badge(t("済"), "ok") : badge(t("未"), "")),
        h("td", {}, h("code", {}, this.headline(m) || "-")),
        h("td", {}, m.dataset ? `${m.dataset}/${splitLabel(m.split)}` : "-"),
      ));
    replace(this.list, rows.length
      ? h("table", {}, h("thead", {}, h("tr", {}, [t("名前"), t("種別"), t("状態"), "backbone", t("ヘッド"), t("較正済"), t("主要指標"), t("学習データ")].map((t) => h("th", {}, t)))), h("tbody", {}, rows))
      : h("div", { class: "empty" }, t("モデルがありません。「学習」タブから作成してください。")));
    if (this.selected) {
      const busy = activeJobs().some((j) => j.target?.model === this.selected);
      if (!store.models.some((m) => m.id === this.selected)) {
        this.selected = null;
        replace(this.detail);
      } else if (this.pendingSelect || busy || this.wasBusy) {
        // Re-render while a job touches this model, plus once right after it finishes.
        this.pendingSelect = null;
        this.select(this.selected, { quiet: true });
      }
      this.wasBusy = busy;
    }
  },

  async select(id, { quiet = false } = {}) {
    if (!quiet) { this.selected = id; this.refresh(); }
    const m = await guarded(() => api("GET", modelPath(id)));
    if (!m) return;
    this.detailData = m;
    const busy = activeJobs().some((j) => j.target?.model === id);
    const editable = !m.read_only && m.has_weights && m.has_config && !busy;
    const meta = m.head_meta || {};
    const heads = meta.heads || {};

    const dsSel = h("select", {}, store.datasets.filter((d) => d.splits.length).map((d) => h("option", { value: d.name, selected: d.name === m.dataset }, d.name)));
    const splitSel = h("select");
    const fillSplits = () => {
      const d = store.datasets.find((x) => x.name === dsSel.value);
      replace(splitSel, (d?.splits || []).map((s) => h("option", { value: s.split, selected: s.split === m.split }, splitLabel(s.split))));
    };
    dsSel.addEventListener("change", fillSplits);
    fillSplits();
    const evalSplit = h("select", {}, h("option", {}, "val"), h("option", {}, "test"));
    const budget = h("input", { type: "number", min: 1, value: 500 });

    const run = async (action) => {
      const body = action === "bench"
        ? { num_runs: 20, num_spans: 16 }
        : { dataset: dsSel.value, split: splitSel.value, eval_split: evalSplit.value, budget: Number(budget.value) };
      const job = await guarded(() => api("POST", `${modelPath(id)}/${action}`, body), t("{action} ジョブを開始しました", { action }));
      if (job) await refresh();
    };

    replace(this.detail, h("section", { class: "panel" },
      h("h2", {}, t("モデル: {name}", { name: m.name }), m.serving ? badge(t("推論中"), "info") : null, busy ? badge(t("ジョブ実行中"), "warn") : null,
        h("span", { class: "actions" },
          h("button", {
            disabled: m.serving || !m.has_weights || store.serving?.switching,
            title: m.serving ? t("既に推論中です") : "",
            onclick: async () => { if (await switchServing(m.id)) location.hash = "#inference"; },
          }, t("推論で使う")),
          h("button", { class: "danger", disabled: m.read_only || m.serving || busy, title: m.serving ? t("推論中のモデルは削除できません") : m.read_only ? t("プリセットは読み取り専用です") : "", onclick: () => this.remove(id) }, t("削除")),
        )),
      m.read_only ? h("p", { class: "note" }, t("同梱プリセット（読み取り専用）です。較正・評価・削除はできません。")) : null,
      h("div", { class: "grid2" },
        h("div", {},
          kvList({
            id: m.id, backbone_id: m.backbone_id, backbone_hidden_size: m.backbone_hidden_size, hidden_size: m.hidden_size,
            heads: (m.heads || []).join(", "), 較正済: m.calibrated ? t("済") : t("未"), 作成日時: fmtTime(m.created_at),
            学習データ: m.dataset ? `${m.dataset}/${splitLabel(m.split)}` : "-", preset: m.manifest?.preset,
            取得元: m.manifest?.imported_at ? t("{origin} (取込 {time})", { origin: m.origin, time: fmtTime(m.manifest.imported_at) }) : undefined,
            created_by_backend: m.head_meta?.created_by_backend,
          }),
          h("h3", {}, t("ヘッド（温度・推奨閾値）")),
          h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "head"), h("th", {}, "temperature"), h("th", {}, "recommended_threshold"))),
            h("tbody", {}, Object.entries(heads).map(([name, spec]) => h("tr", {}, h("td", {}, name), h("td", {}, JSON.stringify(spec.temperature ?? null)), h("td", {}, JSON.stringify(spec.recommended_threshold ?? null)))))),
        ),
        h("div", {}, h("h3", {}, t("学習曲線")), lossChart(m.train_log || [])),
      ),
      h("div", { class: "grid3" },
        h("div", {}, h("h3", {}, t("評価 (eval.json)")), metricsTable(m.eval, ["command", "backend_name"])),
        h("div", {}, h("h3", {}, t("較正 (calibration.json)")), m.calibration?.heads
          ? h("table", {}, h("thead", {}, h("tr", {}, ["head", t("NLL 前→後"), t("ECE 前→後")].map((t) => h("th", {}, t)))),
            h("tbody", {}, Object.entries(m.calibration.heads).map(([n, c]) => h("tr", {}, h("td", {}, n), h("td", {}, `${fmtNum(c.nll_before)} → ${fmtNum(c.nll_after)}`), h("td", {}, `${fmtNum(c.ece_before)} → ${fmtNum(c.ece_after)}`)))))
          : h("div", { class: "empty" }, t("なし"))),
        h("div", {}, h("h3", {}, t("ベンチ (bench.json)")), metricsTable(m.bench, ["command", "backend"])),
      ),
      h("h3", {}, t("操作")),
      editable
        ? h("div", { class: "row" },
          h("label", {}, t("対象データセット"), dsSel), h("label", {}, "split", splitSel),
          h("label", {}, t("評価 split"), evalSplit), h("label", {}, t("トークン予算"), budget),
          h("button", { onclick: () => run("calibrate") }, t("較正")),
          h("button", { onclick: () => run("eval") }, t("評価")),
          h("button", { onclick: () => run("bench") }, t("ベンチ")))
        : (!m.read_only && m.has_weights && !m.has_config && !busy)
          ? this.assignConfigForm(m)
          : h("p", { class: "note" }, busy ? t("ジョブ実行中のため操作できません。") : m.read_only ? t("読み取り専用モデルです（推論のみ）。") : t("学習済みの重みがまだありません。")),
      m.config_yaml ? [h("h3", {}, t("学習設定 (config.yaml)")), h("pre", {}, m.config_yaml)] : null,
    ));
  },

  assignConfigForm(m) {
    const train = store.presets.filter((p) => p.kind === "train");
    const match = train.filter((p) => p.backbone_id === m.backbone_id);
    const sel = h("select", {}, [...match, ...train.filter((p) => !match.includes(p))].map((p, i) =>
      h("option", { value: p.name, selected: i === 0 && match.length > 0 }, `${p.name}  (${p.backbone_id ?? "?"})${match.includes(p) ? t(" ✓ backbone 一致") : ""}`)));
    const assign = async () => {
      const info = await guarded(() => api("POST", `${modelPath(m.id)}/config`, { preset: sel.value }), t("学習設定を割り当てました"));
      if (info) { await refresh(); this.select(m.id, { quiet: true }); }
    };
    return h("div", {},
      h("p", { class: "note" }, t("このモデルは推論に使えます。ローカルで較正・評価・ベンチを行うには、学習時と同じ学習設定（プリセット）を割り当ててください。backbone・次元が一致しない場合はエラーになります。")),
      h("div", { class: "row" }, h("label", {}, t("学習設定（プリセット）"), sel), h("button", { class: "primary", onclick: assign }, t("割り当てる"))));
  },

  async remove(id) {
    if (!(await confirmDialog(t("モデル「{id}」を削除しますか？", { id }), { okLabel: t("削除"), danger: true }))) return;
    const ok = await guarded(() => api("DELETE", modelPath(id)), t("削除しました"));
    if (ok) { this.selected = null; replace(this.detail); await refresh(); }
  },
};

// ---------------------------------------------------------------------------
// Train view
// ---------------------------------------------------------------------------

const TrainView = {
  watching: null, // { jobId, model }

  mount(root, params) {
    this.presetShown = false;
    this.dsSel = h("select", { name: "dataset", required: true });
    this.splitSel = h("select", { name: "split" });
    this.presetSel = h("select", { name: "preset", required: true });
    this.presetInfo = h("pre", { style: "max-height:260px" });
    this.presetWarn = h("div");
    this.dsSel.addEventListener("change", () => this.fillSplits());
    this.presetSel.addEventListener("change", () => this.showPreset());
    this.progress = h("div");
    this.form = h("form", { onsubmit: (e) => this.submit(e) },
      h("div", { class: "row" },
        h("label", {}, t("モデル名（出力先）"), h("input", { name: "model_name", required: true, placeholder: "kev-qwen3-0.6b-001" })),
        h("label", {}, t("対象データセット"), this.dsSel),
        h("label", {}, "split", this.splitSel),
      ),
      h("label", {}, t("設定プリセット"), this.presetSel),
      this.presetWarn,
      h("h3", {}, t("上書き（空欄はプリセット値）")),
      h("div", { class: "row" },
        h("label", {}, "epochs", h("input", { name: "epochs", type: "number", min: 1 })),
        h("label", {}, "backend", h("select", { name: "backend" }, h("option", { value: "" }, t("(プリセット)")), h("option", {}, "auto"), h("option", {}, "mlx"), h("option", {}, "torch"))),
        h("label", {}, "learning_rate", h("input", { name: "learning_rate", type: "number", step: "any", min: 0 })),
        h("label", {}, "micro_batch_size", h("input", { name: "micro_batch_size", type: "number", min: 1 })),
        h("label", {}, "seed", h("input", { name: "seed", type: "number" })),
      ),
      h("h3", {}, t("学習後の処理")),
      h("div", { class: "row" },
        h("label", { class: "inline" }, h("input", { type: "checkbox", name: "calibrate_after", checked: true }), t("較正")),
        h("label", { class: "inline" }, h("input", { type: "checkbox", name: "eval_after", checked: true }), t("評価")),
        h("label", {}, t("評価 split"), h("select", { name: "eval_split" }, h("option", {}, "val"), h("option", {}, "test"))),
        h("label", {}, t("トークン予算"), h("input", { name: "budget", type: "number", min: 1, value: 500 })),
      ),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("学習を開始"))),
      h("p", { class: "note" }, t("学習・較正・評価・ベンチは GPU 競合を避けるため 1 件ずつ順番に実行されます（ジョブタブで確認・キャンセルできます）。")),
    );
    replace(root,
      h("div", { class: "grid2" },
        h("section", { class: "panel" }, h("h2", {}, t("学習ジョブを作成")), this.form),
        h("section", { class: "panel" }, h("h2", {}, t("プリセット内容")), this.presetInfo),
      ),
      h("section", { class: "panel" }, h("h2", {}, t("進捗")), this.progress),
    );
    this.initialDataset = params.get("dataset");
    this.fillOptions();
  },

  fillOptions() {
    const curDs = this.dsSel.value || this.initialDataset;
    replace(this.dsSel, store.datasets.filter((d) => d.status === "ready" && d.splits.length)
      .map((d) => h("option", { value: d.name, selected: d.name === curDs }, d.name)));
    this.fillSplits();
    const trainPresets = store.presets.filter((p) => p.kind === "train");
    // Default to the lightweight dummy-backbone preset so a first click never triggers a large
    // backbone download by accident.
    const curPreset = this.presetSel.value
      || (trainPresets.find((p) => p.name === "train_default.yaml") ?? trainPresets[0])?.name;
    replace(this.presetSel, trainPresets.map((p) => h("option", { value: p.name, selected: p.name === curPreset }, `${p.name}${p.backbone_id ? `  (${p.backbone_id})` : ""}`)));
    if (!this.presetShown && this.presetSel.value) { this.presetShown = true; this.showPreset(); }
  },

  fillSplits() {
    const cur = this.splitSel.value;
    const d = store.datasets.find((x) => x.name === this.dsSel.value);
    replace(this.splitSel, (d?.splits || []).map((s) => h("option", { value: s.split, selected: s.split === cur }, `${splitLabel(s.split)}  [${countsText(s.counts)}]`)));
  },

  async showPreset() {
    if (!this.presetSel.value) { this.presetInfo.textContent = t("学習用プリセットがありません"); return; }
    const meta = store.presets.find((p) => p.name === this.presetSel.value);
    replace(this.presetWarn, meta?.backbone_id && !meta.backbone_id.startsWith("dummy")
      ? h("p", { class: "warnbox" }, t("このプリセットは {backbone} を使用します。初回はバックボーンのダウンロードと特徴抽出に時間がかかります（進捗はジョブのログで確認できます）。", { backbone: meta.backbone_id }))
      : null);
    const p = await guarded(() => api("GET", `/presets/${encodeURIComponent(this.presetSel.value)}`));
    if (p) this.presetInfo.textContent = p.yaml;
  },

  async submit(e) {
    e.preventDefault();
    const f = new FormData(this.form);
    const overrides = {};
    for (const k of ["epochs", "micro_batch_size", "seed"]) if (f.get(k)) overrides[k] = Number(f.get(k));
    if (f.get("learning_rate")) overrides.learning_rate = Number(f.get("learning_rate"));
    if (f.get("backend")) overrides.backend = f.get("backend");
    const body = {
      model_name: f.get("model_name"), dataset: f.get("dataset"), split: f.get("split") || ".", preset: f.get("preset"),
      overrides, calibrate_after: f.get("calibrate_after") === "on", eval_after: f.get("eval_after") === "on",
      eval_split: f.get("eval_split"), budget: Number(f.get("budget")),
    };
    const job = await guarded(() => api("POST", "/train", body), t("学習ジョブを開始しました"));
    if (job) {
      this.watching = { jobId: job.id, model: body.model_name };
      await refresh();
    }
  },

  async refresh() {
    this.fillOptions();
    if (!this.watching) {
      const running = store.jobs.find((j) => j.kind === "train" && (j.state === "running" || j.state === "queued"));
      if (running) this.watching = { jobId: running.id, model: running.target?.model };
    }
    if (!this.watching) { replace(this.progress, h("div", { class: "empty" }, t("実行中の学習ジョブはありません"))); return; }
    const job = store.jobs.find((j) => j.id === this.watching.jobId);
    const model = await api("GET", modelPath(this.watching.model)).catch(() => null);
    replace(this.progress,
      job ? h("div", { class: "row", style: "align-items:center" },
        h("strong", {}, job.title), badge(job.state), stepsView(job),
        h("span", { class: "note" }, t("経過 {d}", { d: fmtDuration(job.started_at, job.finished_at) })),
        h("a", { href: `#jobs?id=${job.id}` }, t("ログを見る")),
        (job.state === "running" || job.state === "queued") ? h("button", { class: "danger small", onclick: () => cancelJob(job.id) }, t("キャンセル")) : null,
        job.state === "succeeded" ? h("a", { href: `#models?id=${encodeURIComponent(this.watching.model)}` }, t("モデルを開く")) : null,
      ) : null,
      job?.error ? h("p", { class: "warnbox" }, job.error) : null,
      model ? lossChart(model.train_log || []) : null,
      model?.eval ? [h("h3", {}, t("評価結果")), metricsTable(model.eval, ["command", "backend_name"])] : null,
    );
  },
};

// ---------------------------------------------------------------------------
// Jobs view
// ---------------------------------------------------------------------------

async function cancelJob(id) {
  if (!(await confirmDialog(t("このジョブをキャンセルしますか？"), { danger: true }))) return;
  await guarded(() => api("POST", `/jobs/${encodeURIComponent(id)}/cancel`), t("キャンセルを要求しました"));
  await refresh();
}

const JobsView = {
  selected: null,
  stream: "stdout",

  mount(root, params) {
    this.list = h("div");
    this.detail = h("div");
    replace(root,
      h("section", { class: "panel" }, h("h2", {}, t("ジョブ"), h("span", { class: "actions" }, h("button", { onclick: () => refresh() }, t("再読込")))), this.list),
      this.detail,
    );
    if (params.get("id")) this.selected = params.get("id");
  },

  refresh() {
    const rows = store.jobs.map((j) =>
      h("tr", { class: `clickable ${this.selected === j.id ? "selected" : ""}`, onclick: () => { this.selected = j.id; this.refresh(); } },
        h("td", {}, badge(j.state)),
        h("td", {}, j.title ?? j.id, h("div", { class: "note" }, j.id)),
        h("td", {}, j.kind),
        h("td", {}, stepsView(j)),
        h("td", {}, fmtTime(j.created_at)),
        h("td", { class: "num" }, fmtDuration(j.started_at, j.finished_at)),
        h("td", {}, (j.state === "running" || j.state === "queued")
          ? h("button", { class: "danger small", onclick: (e) => { e.stopPropagation(); cancelJob(j.id); } }, t("キャンセル")) : null),
      ));
    replace(this.list, rows.length
      ? h("table", {}, h("thead", {}, h("tr", {}, [t("状態"), t("ジョブ"), t("種別"), t("ステップ"), t("作成"), t("経過"), ""].map((t) => h("th", {}, t)))), h("tbody", {}, rows))
      : h("div", { class: "empty" }, t("ジョブはまだありません")));
    this.renderDetail();
  },

  async renderDetail(force = false) {
    const job = store.jobs.find((j) => j.id === this.selected);
    if (!job) { replace(this.detail); this.rendered = null; return; }
    // Avoid re-rendering finished jobs on every poll (keeps scroll position / text selection).
    const key = `${job.id}|${job.state}|${this.stream}`;
    const active = job.state === "running" || job.state === "queued";
    if (!force && !active && this.rendered === key) return;
    this.rendered = key;
    const logEl = h("pre", { class: "log" }, t("読み込み中…"));
    const tabs = h("div", { class: "tabs" }, ["stdout", "stderr"].map((s) =>
      h("button", { class: this.stream === s ? "active" : "", onclick: () => { this.stream = s; this.renderDetail(true); } }, s)));
    replace(this.detail, h("section", { class: "panel" },
      h("h2", {}, t("ジョブ: {title}", { title: job.title ?? job.id }), badge(job.state)),
      kvList({ id: job.id, 種別: job.kind, 作成: fmtTime(job.created_at), 開始: fmtTime(job.started_at), 終了: fmtTime(job.finished_at), exit_code: job.exit_code, 対象: job.target }),
      job.error ? h("p", { class: "warnbox" }, job.error) : null,
      h("h3", {}, t("ステップ")),
      h("table", {}, h("tbody", {}, (job.steps || []).map((s) => h("tr", {}, h("td", {}, s.name), h("td", {}, badge(s.state)), h("td", {}, h("code", {}, `kev ${(s.argv || []).join(" ")}`)))))),
      h("h3", {}, t("ログ（末尾）")), tabs, logEl,
    ));
    const text = await api("GET", `/jobs/${encodeURIComponent(job.id)}/log?stream=${this.stream}&tail=200000`, undefined, { raw: true }).catch((e) => e.message);
    logEl.textContent = text || t("(空)");
    logEl.scrollTop = logEl.scrollHeight;
  },
};

// ---------------------------------------------------------------------------
// Inference view: serving-model switching, playground, endpoints
// ---------------------------------------------------------------------------

function shellQuote(s) {
  return `'${String(s).replace(/'/g, `'\\''`)}'`;
}

function curlFor(method, url, body) {
  const parts = [`curl -sS -X ${method} ${shellQuote(url)}`];
  if (body !== undefined) {
    parts.push(`-H 'content-type: application/json'`, `-d ${shellQuote(JSON.stringify(body))}`);
  }
  return parts.join(" \\\n  ");
}

async function kev(method, path, body) {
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

function csv(v) {
  return (v || "").split(",").map((s) => s.trim()).filter(Boolean);
}

function probBar(p, kind = "info") {
  const pct = Math.max(0, Math.min(1, Number(p) || 0)) * 100;
  return h("div", { style: "display:flex;align-items:center;gap:6px;min-width:140px" },
    h("div", { style: "flex:1;height:6px;background:var(--code-bg);border-radius:3px;overflow:hidden" },
      h("div", { style: `width:${pct.toFixed(1)}%;height:100%;background:var(--${kind === "err" ? "err" : kind === "ok" ? "ok" : "accent"})` })),
    h("code", {}, fmtNum(Number(p))));
}

function responseMeta(data, rtt) {
  return h("div", { class: "row", style: "align-items:center;margin:8px 0" },
    badge(`backend: ${data.backend_used}`, "info"),
    data.fallback_used ? badge(`Fail-Open: ${data.fallback_reason ?? "fallback"}`, "warn") : badge("no fallback", "ok"),
    badge(`mode: ${data.mode}`, data.mode === "shadow" ? "warn" : ""),
    h("span", { class: "note" }, `engine ${fmtNum(data.latency_ms)} ms / round-trip ${fmtNum(rtt)} ms`),
  );
}

async function switchServing(modelId, backend = "auto") {
  const label = modelId ?? "heuristic";
  if (!(await confirmDialog(t("推論モデルを「{label}」に切り替えますか？\n切替中のリクエストはヒューリスティックで応答し、全セッションはリセットされます。", { label }), { okLabel: t("切り替える") }))) return false;
  const res = await guarded(() => api("POST", "/serving", { model_id: modelId, backend }), t("「{label}」への切り替えを開始しました", { label }));
  if (res) await refresh();
  return Boolean(res);
}

const SAMPLE_LOG = [
  "============================= test session starts ==============================",
  "collected 3 items",
  "",
  "tests/test_calc.py::test_add PASSED                                        [ 33%]",
  "tests/test_calc.py::test_divide FAILED                                     [ 66%]",
  "tests/test_util.py::test_fmt PASSED                                        [100%]",
  "",
  "=================================== FAILURES ===================================",
  "________________________________ test_divide _________________________________",
  "Traceback (most recent call last):",
  '  File "src/calc.py", line 12, in divide_values',
  "    return a / b",
  "ZeroDivisionError: division by zero",
  "=========================== short test summary info ============================",
  "FAILED tests/test_calc.py::test_divide - ZeroDivisionError: division by zero",
].join("\n");

const InferenceView = {
  mount(root, params) {
    this.statusBox = h("div");
    this.modelSel = h("select");
    this.backendSel = h("select", {}, ["auto", "mlx", "torch"].map((b) => h("option", {}, b)));
    this.preselect = params.get("model");
    this.endpointsBox = h("div");

    // --- Score Spans form
    this.spanOut = h("div");
    this.spanCurl = h("pre", {}, t("実行すると curl 例を表示します"));
    this.spanForm = h("form", { onsubmit: (e) => this.runSpans(e) },
      h("label", {}, t("intent（タスクの意図）"), h("input", { name: "intent", value: "Fix ZeroDivisionError in src/calc.py divide_values" })),
      h("label", {}, t("raw_text（テストログ / grep 出力を貼り付け）"), h("textarea", { name: "raw_text", rows: 10 }, SAMPLE_LOG)),
      h("div", { class: "row" },
        h("label", {}, "source_type", h("select", { name: "source_type" }, ["test_log", "grep_output", "generic"].map((t) => h("option", {}, t)))),
        h("label", {}, "token_budget", h("input", { name: "token_budget", type: "number", min: 1, value: 120 })),
        h("label", {}, t("session_id（任意）"), h("input", { name: "session_id", placeholder: "sess-1" })),
        h("label", { class: "inline" }, h("input", { type: "checkbox", name: "update_session" }), t("セッション更新")),
      ),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("score_spans を実行"))),
    );

    // --- Guard form
    this.guardOut = h("div");
    this.guardCurl = h("pre", {}, t("実行すると curl 例を表示します"));
    this.guardForm = h("form", { onsubmit: (e) => this.runGuard(e) },
      h("label", {}, t("proposed_action（これから実行する操作）"), h("input", { name: "proposed_action", value: "pytest tests/test_calc.py" })),
      h("div", { class: "row" },
        h("label", {}, t("target_files（カンマ区切り）"), h("input", { name: "target_files", value: "src/calc.py" })),
        h("label", {}, t("allowed_scope（カンマ区切り）"), h("input", { name: "allowed_scope", value: "src/calc.py, tests/test_calc.py" })),
      ),
      h("label", {}, t("failed_attempts（1 行 1 件: action | error_type | error_message）"),
        h("textarea", { name: "failed", rows: 3 }, "pytest tests/test_calc.py | ZeroDivisionError | division by zero")),
      h("div", { class: "row" },
        h("label", {}, t("session_id（任意）"), h("input", { name: "session_id", placeholder: "sess-1" })),
        h("label", {}, "head_name", h("input", { name: "head_name", value: "guard" })),
      ),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("guard を実行"))),
    );

    // --- Session tools
    this.sessOut = h("pre", {}, "");
    this.sessForm = h("form", { onsubmit: (e) => this.runEvent(e) },
      h("div", { class: "row" },
        h("label", {}, "session_id", h("input", { name: "session_id", value: "sess-1", required: true })),
        h("label", {}, "event_type", h("select", { name: "event_type" }, ["failure", "edit", "bash_ok", "read_only", "intent", "observation", "action"].map((t) => h("option", {}, t)))),
      ),
      h("label", {}, "text", h("input", { name: "text", value: "pytest tests/test_calc.py", required: true })),
      h("div", { class: "row" },
        h("label", {}, t("error_type（failure 時）"), h("input", { name: "error_type" })),
        h("label", {}, t("target_files（カンマ区切り）"), h("input", { name: "target_files" })),
      ),
      h("div", { class: "row" },
        h("button", { type: "submit" }, t("イベント送信")),
        h("button", { type: "button", class: "danger", onclick: () => this.deleteSession() }, t("セッション削除")),
      ),
    );

    replace(root,
      h("section", { class: "panel" },
        h("h2", {}, t("推論モデル")),
        this.statusBox,
        h("div", { class: "row", style: "margin-top:10px" },
          h("label", {}, t("使用モデル"), this.modelSel),
          h("label", { style: "flex:0 1 120px" }, "backend", this.backendSel),
          h("button", { class: "primary", onclick: () => switchServing(this.modelSel.value || null, this.backendSel.value) }, t("切り替え")),
        ),
        h("p", { class: "note" }, t("切替中は Fail-Open（ヒューリスティック）で応答し続けます。旧モデルを解放してから新モデルを読み込むため、メモリを二重に確保しません。切替時に全セッションはリセットされます。")),
      ),
      h("div", { class: "grid2" },
        h("section", { class: "panel" }, h("h2", {}, t("動作確認: Score Spans")), this.spanForm, this.spanOut, h("h3", {}, "curl"), this.spanCurl),
        h("section", { class: "panel" }, h("h2", {}, t("動作確認: Guard")), this.guardForm, this.guardOut, h("h3", {}, "curl"), this.guardCurl,
          h("h3", {}, t("セッション")), this.sessForm, h("div", { style: "margin-top:8px" }, this.sessOut)),
      ),
      h("section", { class: "panel" }, h("h2", {}, t("API エンドポイント")), this.endpointsBox),
    );
    this.renderedModels = null;
  },

  refresh() {
    const s = store.serving;
    if (!s) return;
    const sw = s.switch || {};
    replace(this.statusBox,
      s.training_active ? h("p", { class: "warnbox" }, t("学習系ジョブが実行中です。同一マシンでの推論は GPU を奪い合うため遅くなる可能性があります。")) : null,
      s.switching ? h("p", { class: "warnbox" }, t("「{target}」に切り替え中です（{d}）。この間の推論はヒューリスティックで応答します。", { target: sw.target ?? "heuristic", d: fmtDuration(sw.started_at) })) : null,
      sw.status === "error" ? h("p", { class: "warnbox", style: "color:var(--err);background:var(--err-weak)" }, t("切り替えに失敗しました（{target}）: {error}", { target: sw.target, error: sw.error })) : null,
      kvList({
        使用モデル: s.model_id ?? "(heuristic)", backend: s.backend, mode: s.mode, timeout_ms: s.timeout_ms,
        backbone_id: s.health?.backbone_id, loaded_heads: (s.health?.loaded_heads || []).join(", "),
        active_sessions: s.health?.active_sessions, 最終切替: fmtTime(sw.finished_at),
      }),
    );

    // Model selector (rebuild only when the list changes, to keep the user's selection)
    const candidates = store.models.filter((m) => m.has_weights);
    const key = candidates.map((m) => m.id).join("|") + `#${s.model_id}`;
    if (key !== this.renderedModels) {
      this.renderedModels = key;
      const want = this.preselect || this.modelSel.value || s.model_id || "";
      this.preselect = null;
      replace(this.modelSel,
        h("option", { value: "", selected: !want }, t("(heuristic — 学習済みモデルなし)")),
        candidates.map((m) => h("option", { value: m.id, selected: m.id === want },
          `${m.name}${m.read_only ? " [preset]" : ""}  —  ${m.backbone_id ?? "?"}${m.id === s.model_id ? t("  (推論中)") : ""}`)));
    }

    replace(this.endpointsBox,
      h("table", {}, h("tbody", {}, s.endpoints.map((e) => h("tr", {},
        h("td", {}, badge(e.method, "info")), h("td", {}, h("code", {}, e.url)), h("td", { class: "note" }, e.description))))),
      h("p", {}, h("a", { href: s.docs_url, target: "_blank", rel: "noopener" }, t("API ドキュメント (Swagger UI) を開く")), "  ",
        h("a", { href: `${s.base_url}/openapi.json`, target: "_blank", rel: "noopener" }, "openapi.json")),
      h("h3", {}, t("ヘルスチェック")),
      h("pre", {}, curlFor("GET", `${s.base_url}/v1/kev/health`)),
    );
  },

  baseUrl() {
    return store.serving?.base_url ?? location.origin;
  },

  async runSpans(e) {
    e.preventDefault();
    const f = new FormData(this.spanForm);
    const body = {
      intent: f.get("intent"), raw_text: f.get("raw_text"), source_type: f.get("source_type"),
      token_budget: Number(f.get("token_budget")), update_session: f.get("update_session") === "on",
    };
    if (f.get("session_id")) body.session_id = f.get("session_id");
    this.spanCurl.textContent = curlFor("POST", `${this.baseUrl()}/v1/kev/score_spans`, body);
    try {
      const { data, rtt } = await kev("POST", "/v1/kev/score_spans", body);
      const spans = [...data.spans].sort((a, b) => b.ranking_score - a.ranking_score);
      const used = data.spans.filter((sp) => sp.selected).reduce((acc, sp) => acc + (sp.token_count || 0), 0);
      replace(this.spanOut,
        responseMeta(data, rtt),
        h("p", { class: "note" }, t("選択 {sel}/{total} スパン、{used}/{budget} トークン", { sel: data.selected_span_ids.length, total: data.spans.length, used, budget: body.token_budget })),
        h("table", {}, h("thead", {}, h("tr", {}, ["", "span", "calibrated_prob", "ranking", "tokens", "text"].map((t) => h("th", {}, t)))),
          h("tbody", {}, spans.map((sp) => h("tr", { style: sp.selected ? "" : "opacity:0.5" },
            h("td", {}, sp.protected ? badge(t("保護"), "err") : null, " ", sp.selected ? badge(t("選択"), "ok") : badge(t("除外"), "")),
            h("td", {}, h("code", {}, sp.span_id)),
            h("td", {}, probBar(sp.calibrated_prob, sp.protected ? "err" : "info")),
            h("td", { class: "num" }, fmtNum(sp.ranking_score)),
            h("td", { class: "num" }, sp.token_count),
            h("td", {}, h("pre", { style: "max-height:120px;margin:0" }, sp.text)),
          )))),
      );
    } catch (err) {
      replace(this.spanOut, h("p", { class: "warnbox" }, err.message));
    }
  },

  async runGuard(e) {
    e.preventDefault();
    const f = new FormData(this.guardForm);
    const failed = (f.get("failed") || "").split("\n").map((l) => l.trim()).filter(Boolean).map((line) => {
      const [action, error_type = "", error_message = ""] = line.split("|").map((x) => x.trim());
      return { action, error_type, error_message };
    });
    const body = {
      proposed_action: f.get("proposed_action"), target_files: csv(f.get("target_files")),
      allowed_scope: csv(f.get("allowed_scope")), failed_attempts: failed, head_name: f.get("head_name") || "guard",
    };
    if (f.get("session_id")) body.session_id = f.get("session_id");
    this.guardCurl.textContent = curlFor("POST", `${this.baseUrl()}/v1/kev/guard`, body);
    try {
      const { data, rtt } = await kev("POST", "/v1/kev/guard", body);
      const sig = data.signal;
      replace(this.guardOut,
        responseMeta(data, rtt),
        h("div", { class: "row", style: "align-items:center" },
          data.blocked ? badge("BLOCK", "err") : badge("ALLOW", "ok"),
          (data.reasons || []).map((r) => badge(r, "err")),
          data.shadow ? badge(`shadow would_block=${data.shadow.would_block}`, "warn") : null),
        h("table", {}, h("tbody", {},
          h("tr", {}, h("td", {}, "repeat_failure"), h("td", {}, probBar(sig.repeat_failure_prob, sig.repeat_failure_triggered ? "err" : "ok")),
            h("td", {}, sig.repeat_failure_triggered ? badge(t("閾値超過"), "err") : badge("OK", "ok"))),
          h("tr", {}, h("td", {}, "scope_drift"), h("td", {}, probBar(sig.scope_drift_prob, sig.scope_drift_triggered ? "err" : "ok")),
            h("td", {}, sig.scope_drift_triggered ? badge(t("閾値超過"), "err") : badge("OK", "ok"))),
        )),
      );
    } catch (err) {
      replace(this.guardOut, h("p", { class: "warnbox" }, err.message));
    }
  },

  async runEvent(e) {
    e.preventDefault();
    const f = new FormData(this.sessForm);
    const sid = encodeURIComponent(f.get("session_id"));
    const body = { event_type: f.get("event_type"), text: f.get("text"), error_type: f.get("error_type") || "", target_files: csv(f.get("target_files")) };
    try {
      const { data } = await kev("POST", `/v1/kev/sessions/${sid}/events`, body);
      this.sessOut.textContent = `${JSON.stringify(data, null, 2)}\n\n${curlFor("POST", `${this.baseUrl()}/v1/kev/sessions/${sid}/events`, body)}`;
    } catch (err) {
      this.sessOut.textContent = err.message;
    }
  },

  async deleteSession() {
    const sid = encodeURIComponent(new FormData(this.sessForm).get("session_id"));
    try {
      const { data } = await kev("DELETE", `/v1/kev/sessions/${sid}`);
      this.sessOut.textContent = `${JSON.stringify(data, null, 2)}\n\n${curlFor("DELETE", `${this.baseUrl()}/v1/kev/sessions/${sid}`)}`;
    } catch (err) {
      this.sessOut.textContent = err.message;
    }
  },
};

// ---------------------------------------------------------------------------
// Router & polling
// ---------------------------------------------------------------------------

const VIEWS = { data: DataView, models: ModelsView, train: TrainView, jobs: JobsView, inference: InferenceView };
let current = null;

function parseHash() {
  const raw = location.hash.replace(/^#/, "") || "data";
  const [name, query] = raw.split("?");
  return { name: VIEWS[name] ? name : "data", params: new URLSearchParams(query || "") };
}

async function refresh() {
  try {
    await loadAll();
  } catch (e) {
    toast(t("更新に失敗しました: {msg}", { msg: e.message }), "err");
    return;
  }
  renderStatus();
  if (current?.refresh) await current.refresh();
}

async function route() {
  const { name, params } = parseHash();
  for (const a of document.querySelectorAll("#nav a")) a.classList.toggle("active", a.dataset.tab === name);
  current = VIEWS[name];
  current.mount(document.getElementById("view"), params);
  await refresh();
}

function renderChrome() {
  document.documentElement.lang = getLang();
  for (const a of document.querySelectorAll("#nav a")) a.textContent = t(a.dataset.label);
  const sel = document.getElementById("lang");
  sel.value = getLang();
}

async function main() {
  for (const a of document.querySelectorAll("#nav a")) a.dataset.label = a.textContent.trim();
  document.getElementById("lang").addEventListener("change", async (e) => {
    setLang(e.target.value);
    renderChrome();
    await route();
  });
  renderChrome();
  store.info = await api("GET", "/info").catch(() => null);
  window.addEventListener("hashchange", route);
  await route();
  setInterval(() => {
    if (document.hidden) return;
    // Poll quickly while jobs run; otherwise keep the jobs/serving status reasonably fresh.
    if (activeJobs().length || store.serving?.switching || current === JobsView || current === InferenceView) refresh();
  }, POLL_MS);
}

main();
