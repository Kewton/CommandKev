// CommandKev GUI shell: router, shared state, polling, theme and language.
// All dynamic text is inserted via textContent / DOM nodes only.

import { t, getLang, setLang } from "./i18n.js";
import { h, replace, toast, badge, copyText, confirmDialog, api, kev, guarded, baseName, closeDrawer, closeModal } from "./ui.js";
import { HomeView, PlaygroundView, IntegrateView, ModelsView } from "./views_ops.js";
import { DataView, TrainView, JobsView } from "./views_lab.js";

const POLL_MS = 2500;
const THEME_KEY = "commandkev.gui.theme";
const VIEWS = {
  home: HomeView,
  playground: PlaygroundView,
  integrate: IntegrateView,
  models: ModelsView,
  data: DataView,
  train: TrainView,
  jobs: JobsView,
};

const store = {
  info: null,
  datasets: [],
  models: [],
  presets: [],
  officialPresets: [],
  jobs: [],
  serving: null,
  metrics: null,
};

let current = null;
let routeName = "home";
let refreshPromise = null;
let refreshQueued = false;
let metricsBusy = false;

function activeJobs() {
  return (store.jobs || []).filter((j) => j.state === "queued" || j.state === "running");
}

async function loadMetrics() {
  if (metricsBusy) return;
  metricsBusy = true;
  try {
    const { data } = await kev("GET", "/v1/kev/metrics");
    store.metrics = data;
  } catch (_) {
    store.metrics = null;
  } finally {
    metricsBusy = false;
  }
}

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

const ctx = {
  store,
  activeJobs,
  refresh: () => refresh(),
  guard: guarded,
  closeDrawer,
  closeModal,
  go: (hash) => {
    if (location.hash === hash) route();
    else location.hash = hash;
  },
  switchServing: (modelId, opts) => switchServing(modelId, opts),
};

async function switchServing(modelId, { confirm = true, backend = "auto" } = {}) {
  const label = modelId ?? "heuristic";
  if (confirm) {
    const ok = await confirmDialog(
      t("推論モデルを「{label}」に切り替えますか？\n切替中のリクエストはヒューリスティックで応答し、全セッションはリセットされます。", { label }),
      { okLabel: t("切り替える") },
    );
    if (!ok) return false;
  }
  const res = await guarded(
    () => api("POST", "/serving", { model_id: modelId, backend }),
    t("「{label}」への切り替えを開始しました", { label }),
  );
  if (res) await refresh();
  return Boolean(res);
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

function parseHash() {
  const raw = location.hash.replace(/^#/, "") || "home";
  const [rawName, query] = raw.split("?");
  let name = rawName || "home";
  if (name === "inference") {
    name = "playground";
    history.replaceState(null, "", `#playground${query ? `?${query}` : ""}`);
  }
  if (!VIEWS[name]) name = "home";
  return { name, params: new URLSearchParams(query || "") };
}

function pageTitle() {
  switch (routeName) {
    case "home": return t("ホーム");
    case "playground": return t("試す");
    case "integrate": return t("接続ガイド");
    case "models": return t("モデル");
    case "data": return t("データ");
    case "train": return t("学習");
    default: return t("ジョブ");
  }
}

function pageDesc() {
  switch (routeName) {
    case "home": return t("現在の稼働状態・トークン削減メトリクス・最短セットアップ導線");
    case "playground": return t("Before / After で出力圧縮と Guard v2 Soft Nudge を体感");
    case "integrate": return t("Claude Code・Python クライアント・HTTP API への接続スニペット");
    case "models": return t("公式プリセットの取得・切り替えとカスタムモデルの統合管理");
    case "data": return t("カスタム学習用データセットの作成とプレビュー (Lab)");
    case "train": return t("PHOTON Adapter + Head の学習・較正・評価ジョブ実行 (Lab)");
    default: return t("バックグラウンド実行履歴とログ確認 (Lab)");
  }
}

function renderSidebarStatus() {
  const box = document.getElementById("sidebar-status");
  if (!box) return;
  const serving = store.serving;
  const switching = Boolean(serving?.switching);
  const dotClass = switching ? "info" : serving?.model_id ? "ok" : "warn";
  const label = switching
    ? `${t("切替中…")} (${serving?.switch?.target ?? "heuristic"})`
    : serving?.model_id
      ? `${serving.model_id} (${serving.mode ?? "?"})`
      : t("待機中 (heuristic)");
  const note = serving?.model_id
    ? `${serving.backend ?? "?"} · ${serving.base_url ?? ""}`
    : t("クリックしてモデルを有効化 →");
  replace(box,
    h("div", { class: "status-line" }, h("span", { class: `dot ${dotClass}` }), h("span", {}, label)),
    h("div", { class: "note" }, note),
  );
  box.style.cursor = "pointer";
  box.onclick = () => { ctx.go(serving?.model_id ? "#home" : "#models"); };
}

function renderTopbar() {
  const serving = store.serving;
  const base = serving?.base_url ?? location.origin;
  const right = document.getElementById("topbar-right");
  if (!right) return;
  const mode = serving?.mode ?? "-";
  replace(right,
    badge(t("mode: {mode}", { mode }), mode === "shadow" ? "warn" : mode === "-" ? "" : "ok"),
    h("button", {
      class: "small",
      type: "button",
      title: t("API ベース URL をコピー"),
      onclick: () => copyText(`${base}/v1/kev`),
    }, `${base}/v1/kev`),
  );
}

function renderChrome() {
  document.documentElement.lang = getLang();
  for (const el of document.querySelectorAll("[data-i18n]")) {
    el.textContent = t(el.dataset.i18n);
  }
  for (const a of document.querySelectorAll("#nav a")) {
    a.classList.toggle("active", a.dataset.tab === routeName);
  }
  const jobsLink = document.querySelector('#nav a[data-tab="jobs"]');
  if (jobsLink) {
    const running = activeJobs().length;
    if (running) jobsLink.append(h("span", { class: "nav-count" }, String(running)));
  }
  const brandSub = document.getElementById("brand-sub");
  if (brandSub) {
    const ws = store.info ? baseName(store.info.workspace) : "workspace";
    brandSub.textContent = store.info ? `v${store.info.version} · ${ws}` : ws;
  }
  const title = document.getElementById("page-title");
  if (title) {
    replace(title, h("h1", {}, pageTitle()), h("p", {}, pageDesc()));
  }
  renderSidebarStatus();
  renderTopbar();
}

function refresh() {
  if (refreshPromise) {
    refreshQueued = true;
    return refreshPromise;
  }
  refreshPromise = (async () => {
    try {
      let again = true;
      while (again) {
        again = false;
        refreshQueued = false;
        try {
          await loadAll();
          await loadMetrics();
          renderChrome();
          if (current?.refresh) await current.refresh(ctx);
        } catch (e) {
          toast(t("更新に失敗しました: {msg}", { msg: e.message }), "err");
        }
        if (refreshQueued) again = true;
      }
    } finally {
      refreshPromise = null;
    }
  })();
  return refreshPromise;
}

async function route() {
  const { name, params } = parseHash();
  routeName = name;
  if (current?.unmount) current.unmount();
  current = VIEWS[name];
  closeDrawer();
  closeModal();
  renderChrome();
  current.mount(document.getElementById("view"), params, ctx);
  await refresh();
}

// ---------------------------------------------------------------------------
// Theme & language
// ---------------------------------------------------------------------------

function applyTheme(value) {
  if (value === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", value);
  try { localStorage.setItem(THEME_KEY, value); } catch (_) { /* ignore */ }
}

function initialTheme() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (["auto", "light", "dark"].includes(saved)) return saved;
  } catch (_) { /* ignore */ }
  return "auto";
}

async function main() {
  const themeSel = document.getElementById("theme");
  const theme = initialTheme();
  if (themeSel) {
    themeSel.value = theme;
    themeSel.addEventListener("change", (e) => applyTheme(e.target.value));
  }
  applyTheme(theme);

  const langSel = document.getElementById("lang");
  if (langSel) {
    langSel.value = getLang();
    langSel.addEventListener("change", async (e) => {
      setLang(e.target.value);
      await route();
    });
  }

  if (!location.hash) history.replaceState(null, "", "#home");
  window.addEventListener("hashchange", route);

  store.info = await api("GET", "/info").catch(() => null);
  renderChrome();
  await route();

  setInterval(() => {
    if (document.hidden) return;
    refresh();
  }, POLL_MS);
}

main();
