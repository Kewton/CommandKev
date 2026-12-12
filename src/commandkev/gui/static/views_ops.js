// Operations views: Home, Playground, Integrate, Models.

import { t } from "./i18n.js";
import {
  h, replace, toast, copyText, badge, codeBox, probBar, kvList, metricsTable, lossChart,
  openDrawer, openModal, confirmDialog, fileField, fmtTime, fmtDuration, fmtNum, baseName,
  csv, curlFor, api, kev, responseMeta, sleep, splitLabel, countsText,
} from "./ui.js";
import { SCENARIOS } from "./scenarios.js";

function panel(title, desc, ...children) {
  return h("section", { class: "panel" },
    h("div", { class: "panel-header" },
      h("div", {}, h("h2", {}, title), desc ? h("p", {}, desc) : null)),
    ...children);
}

function modelPath(id) {
  return "/models/" + String(id).split("/").map(encodeURIComponent).join("/");
}

function isPullJob(job) {
  return job.kind === "preset.pull" && (job.state === "queued" || job.state === "running");
}

function pullJobFor(ctx, row) {
  if (!row.presetName) return undefined;
  return ctx.activeJobs().find((j) => isPullJob(j) && j.target?.preset === row.presetName);
}

function pickRecommended(officialPresets) {
  const items = officialPresets || [];
  return items.find((p) => /qwen3[-.]?0?\.?6b/i.test(p.name)) ?? items[0] ?? null;
}

function fmtTokens(n) {
  if (!Number.isFinite(n)) return "-";
  if (Math.abs(n) < 1000) return String(Math.round(n));
  return `${(n / 1000).toFixed(1)}k`;
}

// ---------------------------------------------------------------------------
// Home
// ---------------------------------------------------------------------------

export const HomeView = {
  busy: false,
  status: null,

  mount(root, params, ctx) {
    this.root = root;
    this.render(ctx);
  },

  unmount() {
    this.root = null;
  },

  refresh(ctx) {
    this.render(ctx);
  },

  async enableRecommended(ctx) {
    if (this.busy || ctx.store.serving?.switching) return;
    const preset = pickRecommended(ctx.store.officialPresets);
    if (!preset) {
      toast(t("推奨モデルが見つかりません"), "err");
      return;
    }
    this.busy = true;
    this.status = preset.downloaded
      ? t("モデルを切り替えています…")
      : t("モデルを取得しています…");
    this.render(ctx);
    try {
      if (!preset.downloaded) {
        let pullJobId = null;
        const active = ctx.activeJobs().find(
          (j) => isPullJob(j) && j.target?.preset === preset.name,
        );
        if (active) {
          pullJobId = active.id;
        } else {
          try {
            const job = await api("POST", `/official-presets/${encodeURIComponent(preset.name)}/pull`);
            pullJobId = job?.id ?? null;
          } catch (e) {
            if (e.status !== 409) throw e;
            const jobs = await api("GET", "/jobs");
            const running = jobs.find(
              (j) => isPullJob(j) && j.target?.preset === preset.name,
            );
            pullJobId = running?.id ?? null;
          }
        }
        let ok = false;
        let failure = null;
        for (let i = 0; i < 600; i++) {
          await sleep(1500);
          if (!this.root) return;
          const list = await api("GET", "/official-presets");
          const current = list.find((p) => p.model_id === preset.model_id || p.name === preset.name);
          if (current && current.downloaded) { ok = true; break; }
          if (!pullJobId) {
            if (i > 4) break;
            continue;
          }
          const jobs = await api("GET", "/jobs");
          const job = jobs.find((j) => j.id === pullJobId);
          if (!job) {
            if (i > 4) break;
            continue;
          }
          if (job.state === "failed" || job.state === "cancelled") {
            failure = job.error || job.state;
            break;
          }
          if (job.state === "succeeded" && i > 4) break;
        }
        if (!ok) throw new Error(failure || preset.name);
        if (!this.root) return;
        this.status = t("モデルを取得しました。切り替えます…");
        this.render(ctx);
      }
      const switched = await ctx.switchServing(preset.model_id, { confirm: false });
      if (!switched) return;
    } catch (e) {
      toast(t("モデルの有効化に失敗しました: {msg}", { msg: e.message }), "err");
    } finally {
      this.busy = false;
      this.status = null;
      if (this.root) await ctx.refresh();
    }
  },

  render(ctx) {
    if (!this.root) return;
    const store = ctx.store;
    const serving = store.serving;
    const metrics = store.metrics;
    const isHeuristic = !serving?.model_id;
    const switching = Boolean(serving?.switching);
    const tokensIn = metrics?.tokens_in ?? 0;
    const tokensOut = metrics?.tokens_out ?? 0;
    const saved = Math.max(0, tokensIn - tokensOut);
    const reduction = tokensIn ? (saved / tokensIn) * 100 : 0;
    const requests = metrics?.kev_requests ?? 0;
    const fallbacks = metrics?.kev_fallbacks ?? 0;
    const fallbackPct = requests ? (fallbacks / requests) * 100 : 0;
    const nudges = (metrics?.advisory_semantic_repeat ?? 0) + (metrics?.advisory_stagnation ?? 0);
    const sessions = Object.entries(metrics?.sessions ?? {});
    const active = metrics?.active_sessions ?? 0;
    const recommended = pickRecommended(store.officialPresets);
    const baseUrl = serving?.base_url ?? location.origin;
    const hasMetrics = metrics !== null;
    const hasRequests = hasMetrics && requests > 0;
    const hasTokens = hasMetrics && tokensIn > 0;
    const dash = "—";

    const switchError = serving?.switch?.status === "error"
      ? h("div", { class: "alert warn", style: "border-color:var(--err);color:var(--err)" },
        t("切り替えに失敗しました（{target}）: {error}", {
          target: serving.switch.target ?? "heuristic",
          error: serving.switch.error ?? "-",
        }))
      : null;
    const trainingWarn = serving?.training_active
      ? h("div", { class: "alert warn" }, t("学習系ジョブが実行中です。同一マシンでの推論は GPU を奪い合うため遅くなる可能性があります。"))
      : null;

    const switchProgress = switching
      ? h("p", { class: "note" },
        t("「{target}」に切り替え中です（{d}）。この間の推論はヒューリスティックで応答します。", {
          target: serving?.switch?.target ?? "heuristic",
          d: fmtDuration(serving?.switch?.started_at),
        }))
      : null;

    const hero = isHeuristic
      ? h("section", { class: "hero-banner warn" },
        h("div", {},
          h("h2", {}, t("モデル未選択（ヒューリスティックで応答中）")),
          h("p", {}, t("公式モデル qwen3-0.6b を有効にすると、Apple Silicon（MLX）での実測で約 42ms のレイテンシでツール出力を圧縮し、Guard v2 の Soft Nudge が高精度に動作します。")),
          switchProgress,
          this.status ? h("p", { class: "note" }, this.status) : null,
        ),
        h("div", { class: "row" },
          h("button", {
            class: "primary",
            type: "button",
            disabled: this.busy || switching,
            onclick: () => this.enableRecommended(ctx),
          }, this.busy || switching ? t("切替中…") : (recommended && recommended.downloaded
            ? t("公式モデルを有効化")
            : t("qwen3-0.6b を有効化 (推奨)"))),
          h("button", { type: "button", onclick: () => ctx.go("#models") }, t("モデル一覧を見る")),
        ),
      )
      : h("section", { class: "hero-banner" },
        h("div", {},
          h("div", { class: "row", style: "align-items:center;margin-bottom:6px" },
            badge(t("稼働中"), "ok"),
            badge(serving.model_id, "info"),
            badge(`backend: ${serving.backend ?? "?"}`),
            badge(`mode: ${serving.mode ?? "?"}`),
          ),
          h("h2", {}, `Fast Signal Lane — ${baseUrl}/v1/kev`),
          h("p", {}, `Backbone: ${serving.health?.backbone_id ?? "-"} · Fail-Open timeout ${fmtNum(serving.timeout_ms)}ms · APC Prefix Cache safe`),
          switchProgress,
        ),
        h("div", { class: "row" },
          h("button", { class: "primary", type: "button", onclick: () => ctx.go("#playground") }, t("今すぐ試す")),
          h("button", { type: "button", onclick: () => ctx.go("#integrate") }, t("接続方法を見る")),
          h("button", { type: "button", onclick: () => ctx.go("#models") }, t("モデルを変更")),
        ),
      );

    const kpis = h("div", { class: "kpi-grid" },
      h("div", { class: "kpi-card" },
        h("span", { class: "kpi-label" }, t("トークン削減率")),
        h("span", { class: "kpi-value ok" }, hasTokens ? `-${reduction.toFixed(1)}%` : dash),
        h("span", { class: "kpi-sub" }, hasTokens
          ? t("{saved} トークン節約（{in} → {out}）", {
            saved: fmtTokens(saved), in: fmtTokens(tokensIn), out: fmtTokens(tokensOut),
          })
          : dash),
      ),
      h("div", { class: "kpi-card" },
        h("span", { class: "kpi-label" }, t("推論レイテンシ")),
        h("span", { class: "kpi-value" }, hasRequests ? `${fmtNum(metrics.kev_latency_p50_ms ?? 0)} ms` : dash),
        h("span", { class: "kpi-sub" }, hasRequests
          ? (isHeuristic
            ? t("Heuristic（ルールベース） · p50 / p95 {p95} ms", { p95: fmtNum(metrics.kev_latency_p95_ms ?? 0) })
            : t("p50 / p95 {p95} ms", { p95: fmtNum(metrics.kev_latency_p95_ms ?? 0) }))
          : dash),
      ),
      h("div", { class: "kpi-card" },
        h("span", { class: "kpi-label" }, t("総リクエスト / Fail-Open")),
        h("span", { class: "kpi-value" }, hasRequests ? requests.toLocaleString() : dash),
        h("span", { class: "kpi-sub" }, hasRequests
          ? t("Fallback {n} ({pct}%)", { n: fallbacks, pct: fallbackPct.toFixed(1) })
          : dash),
      ),
      h("div", { class: "kpi-card" },
        h("span", { class: "kpi-label" }, t("Guard v2 Soft Nudge")),
        h("span", { class: "kpi-value" }, hasRequests ? String(nudges) : dash),
        h("span", { class: "kpi-sub" }, hasRequests
          ? t("再発 {n} · 停滞 {m}", {
            n: metrics.advisory_semantic_repeat ?? 0, m: metrics.advisory_stagnation ?? 0,
          })
          : dash),
      ),
    );

    const heuristicNote = isHeuristic && hasMetrics
      ? h("p", { class: "note" }, t("現在は heuristic（ルールベース）で応答しており、以下はその実測値です。"))
      : null;

    const quickstart = panel(t("クイックスタート"), t("3 ステップで CommandKev の効果を体感・導入できます"),
      h("div", { class: "steps-grid" },
        h("div", { class: `step-card ${!isHeuristic ? "done" : ""}` },
          h("div", { class: "step-num" }, !isHeuristic ? `✓ ${t("完了")}` : "STEP 1"),
          h("h3", {}, t("1. 公式モデルを有効化")),
          h("p", {}, t("推奨の qwen3-0.6b（896 KB アダプタ）を自動取得して推論にセットします。")),
          !isHeuristic
            ? badge(t("推論中: {name}", { name: serving.model_id }), "ok")
            : h("button", { class: "primary small", type: "button", disabled: this.busy || switching, onclick: () => this.enableRecommended(ctx) },
              this.busy || switching ? t("切替中…") : t("公式モデルを有効化")),
        ),
        h("div", { class: "step-card" },
          h("div", { class: "step-num" }, "STEP 2"),
          h("h3", {}, t("2. 圧縮と Nudge を体感")),
          h("p", {}, t("大規模 pytest ログがどれだけ圧縮され、重要エラーだけ残るかを Before / After で確認できます。")),
          h("button", { class: "small", type: "button", onclick: () => ctx.go("#playground") }, t("今すぐ試す")),
        ),
        h("div", { class: "step-card" },
          h("div", { class: "step-num" }, "STEP 3"),
          h("h3", {}, t("3. エージェントへ接続")),
          h("p", {}, t("Claude Code なら 2 コマンド、独自エージェントなら Python クライアント数行で接続できます。")),
          h("button", { class: "small", type: "button", onclick: () => ctx.go("#integrate") }, t("接続方法を見る")),
        ),
      ),
    );

    const sessionRows = sessions.map(([id, sm]) => h("tr", {},
      h("td", {}, h("code", {}, id)),
      h("td", { class: "num" }, String(sm.kev_requests ?? 0)),
      h("td", { class: "num" }, String(Math.max(0, (sm.tokens_in ?? 0) - (sm.tokens_out ?? 0)))),
      h("td", { class: "num" }, String((sm.advisory_semantic_repeat ?? 0) + (sm.advisory_stagnation ?? 0))),
      h("td", { class: "num" }, String(sm.kev_fallbacks ?? 0)),
    ));

    const sessionsPanel = panel(t("セッション（累計）"), t("セッション別の累計リクエスト・削減トークン・Nudge"),
      h("div", { class: "row", style: "align-items:center;margin-bottom:10px" },
        badge(t("{n} 件アクティブ", { n: active }), "info"),
        h("span", { class: "note" }, t("累計 {n} セッション", { n: sessions.length })),
      ),
      sessions.length
        ? h("table", {},
          h("thead", {}, h("tr", {},
            h("th", {}, t("セッション ID")),
            h("th", {}, t("リクエスト")),
            h("th", {}, t("削減トークン")),
            h("th", {}, t("Nudge")),
            h("th", {}, t("Fallback")),
          )),
          h("tbody", {}, sessionRows))
        : h("p", { class: "note" }, t("セッションがありません（エージェントが接続するか「試す」を実行すると表示されます）")),
    );

    replace(this.root,
      switchError,
      trainingWarn,
      hero,
      metrics ? null : h("div", { class: "alert warn" }, t("メトリクスを取得できませんでした（画面はそのまま使えます）")),
      heuristicNote,
      kpis,
      quickstart,
      sessionsPanel,
    );
  },
};

// ---------------------------------------------------------------------------
// Playground
// ---------------------------------------------------------------------------

function scenario(key) {
  return SCENARIOS.find((s) => s.key === key) ?? SCENARIOS[0];
}

function scenarioLabel(key) {
  switch (key) {
    case "pytest": return t("大規模 pytest ログ（圧縮を体感）");
    case "grep": return t("grep 検索ノイズ（関連行を抽出）");
    case "nudge": return t("エラー繰り返し（Guard v2 Nudge 体感）");
    case "python_assert": return t("pytest の AssertionError（失敗の詳細）");
    case "ts_tsc": return t("tsc の型エラー（error TS）");
    case "ts_jest": return t("jest の失敗（FAIL / Expected）");
    case "rust_build": return t("cargo build のコンパイルエラー（error[E]）");
    case "rust_test": return t("cargo test の panic（panicked at）");
    case "pytest_pass": return t("成功した長い pytest ログ（削除の対比）");
    default: return key;
  }
}

const PRIMARY_SCENARIO_KEYS = ["pytest", "grep", "nudge"];

const SCENARIO_GROUP_ORDER = ["python", "typescript", "rust", "grep", "other"];

function scenarioGroup(key) {
  if (key === "grep") return "grep";
  if (key.startsWith("ts_")) return "typescript";
  if (key.startsWith("rust_")) return "rust";
  if (["pytest", "nudge", "python_assert", "pytest_pass"].includes(key)) return "python";
  return "other";
}

function scenarioGroupLabel(group) {
  switch (group) {
    case "python": return t("Python");
    case "typescript": return t("TypeScript");
    case "rust": return t("Rust");
    case "grep": return t("grep");
    default: return t("その他");
  }
}

export const PlaygroundView = {
  tab: "post",
  scenarioKey: "pytest",
  generation: 0,
  running: false,
  replaying: false,
  error: null,
  last: null,
  guard: null,
  event: null,
  sessionId: "playground-demo",

  mount(root, params, ctx) {
    this.generation += 1;
    this.running = false;
    this.replaying = false;
    this.root = root;
    this.render(ctx);
  },

  unmount() {
    this.generation += 1;
    this.running = false;
    this.replaying = false;
    this.root = null;
  },

  refresh() {
    // Keep user input intact; nothing on this page needs polling.
  },

  baseUrl(ctx) {
    return ctx.store.serving?.base_url ?? location.origin;
  },

  render(ctx) {
    if (!this.root) return;
    const tabs = h("div", { class: "tabs" },
      h("button", {
        type: "button",
        class: this.tab === "post" ? "active" : "",
        onclick: () => { this.tab = "post"; this.render(ctx); },
      }, t("Post-Tool 圧縮 & Guard v2（主軸・推奨）")),
      h("button", {
        type: "button",
        class: this.tab === "pre" ? "active" : "",
        onclick: () => { this.tab = "pre"; this.render(ctx); },
      }, t("Pre-Tool Guard（Experimental）")),
    );
    replace(this.root, this.tab === "pre" ? this.renderPre(ctx, tabs) : this.renderPost(ctx, tabs));
  },

  applyScenario(key) {
    const sc = scenario(key);
    this.scenarioKey = key;
    this.sessionId = key === "nudge" ? "playground-nudge" : "playground-demo";
    this.last = null;
    this.error = null;
    for (const [chipKey, btn] of this.chipButtons || []) {
      btn.classList.toggle("active", chipKey === key);
    }
    if (this.scenarioSel) this.scenarioSel.value = key;
    this.intentInput.value = sc.intent;
    this.budgetInput.value = String(sc.token_budget);
    this.sourceSel.value = sc.source_type;
    this.toolInput.value = sc.tool_name;
    this.errorCheck.checked = Boolean(sc.is_error);
    this.sessionInput.value = this.sessionId;
    this.textArea.value = sc.raw_text;
  },

  payload() {
    return {
      session_id: this.sessionInput.value.trim() || undefined,
      intent: this.intentInput.value,
      raw_text: this.textArea.value,
      source_type: this.sourceSel.value,
      token_budget: Number(this.budgetInput.value),
      tool_name: this.toolInput.value,
      is_error: this.errorCheck.checked,
      update_session: Boolean(this.updateSession?.checked),
    };
  },

  syncBusyControls() {
    const busy = this.running || this.replaying;
    if (this.runButton) this.runButton.disabled = busy;
    if (this.scenarioSel) this.scenarioSel.disabled = busy;
    for (const btn of (this.chipButtons || new Map()).values()) btn.disabled = busy;
    if (this.nudgeReplayButton) this.nudgeReplayButton.disabled = busy;
    if (this.nudgeResetButton) this.nudgeResetButton.disabled = busy;
  },

  renderPost(ctx, tabs) {
    const sc = scenario(this.scenarioKey);
    this.chipButtons = new Map();
    const chips = h("div", { class: "chips" },
      SCENARIOS.filter((s) => PRIMARY_SCENARIO_KEYS.includes(s.key)).map((s) => {
        const btn = h("button", {
          type: "button",
          class: `chip ${this.scenarioKey === s.key ? "active" : ""}`,
          disabled: this.running || this.replaying,
          onclick: () => {
            if (this.running || this.replaying) return;
            this.applyScenario(s.key);
            this.runCompression(ctx);
          },
        }, scenarioLabel(s.key));
        this.chipButtons.set(s.key, btn);
        return btn;
      }),
    );

    const grouped = new Map();
    for (const s of SCENARIOS) {
      const group = scenarioGroup(s.key);
      if (!grouped.has(group)) grouped.set(group, []);
      grouped.get(group).push(s);
    }
    this.scenarioSel = h("select", {
      name: "scenario",
      onchange: () => {
        if (this.running || this.replaying) return;
        this.applyScenario(this.scenarioSel.value);
        this.runCompression(ctx);
      },
    },
      SCENARIO_GROUP_ORDER
        .filter((group) => (grouped.get(group) || []).length > 0)
        .map((group) => h("optgroup", { label: scenarioGroupLabel(group) },
          grouped.get(group).map((s) => h("option", {
            value: s.key,
            selected: s.key === this.scenarioKey,
          }, scenarioLabel(s.key))))));

    this.intentInput = h("input", { name: "intent", value: sc.intent });
    this.budgetInput = h("input", { name: "token_budget", type: "number", min: 1, value: sc.token_budget });
    this.sourceSel = h("select", { name: "source_type" },
      ["test_log", "grep_output", "generic"].map((x) => h("option", { value: x, selected: x === sc.source_type }, x)));
    this.toolInput = h("input", { name: "tool_name", value: sc.tool_name });
    this.errorCheck = h("input", { name: "is_error", type: "checkbox", checked: sc.is_error });
    this.sessionInput = h("input", { name: "session_id", value: this.sessionId });
    this.updateSession = h("input", { name: "update_session", type: "checkbox" });
    this.textArea = h("textarea", { name: "raw_text", rows: 10 }, sc.raw_text);
    this.runButton = h("button", {
      class: "primary",
      type: "button",
      onclick: () => { if (!this.running && !this.replaying) this.runCompression(ctx); },
    }, t("圧縮を実行"));
    this.resultBox = h("div", { class: "playground-result" });
    this.statusBox = h("span", { class: "note" });

    const panelNode = panel(t("Post-Tool 圧縮 & Guard v2（主軸・推奨）"), t("シナリオを選んで 1 クリック実行"),
      tabs,
      chips,
      h("div", { class: "row", style: "margin-bottom:10px" },
        h("label", { class: "field", style: "flex:2 1 320px" }, t("見本ログ（言語別）"), this.scenarioSel),
      ),
      h("div", { class: "row", style: "margin-bottom:10px" },
        h("label", { class: "field", style: "flex:3 1 280px" }, t("タスクの意図 (intent)"), this.intentInput),
        h("label", { class: "field", style: "flex:1 1 110px" }, t("トークン予算"), this.budgetInput),
        h("label", { class: "field", style: "flex:1 1 130px" }, t("ログ種別"), this.sourceSel),
        h("label", { class: "field", style: "flex:1 1 110px" }, t("ツール名"), this.toolInput),
      ),
      h("label", { class: "inline", style: "margin-bottom:10px" }, this.errorCheck, t("エラー出力として扱う")),
      h("details", { class: "disclosure" },
        h("summary", {}, t("詳細オプション")),
        h("div", { class: "disclosure-body" },
          h("div", { class: "row" },
            h("label", { class: "field" }, t("セッション ID"), this.sessionInput),
            h("label", { class: "inline" }, this.updateSession, t("セッション更新")),
          ),
        ),
      ),
      h("label", { class: "field", style: "margin-bottom:10px" }, t("ツール出力 (Before)"), this.textArea),
      h("div", { class: "row", style: "align-items:center;margin-bottom:12px" }, this.runButton, this.statusBox),
      this.resultBox,
    );
    this.renderResult(ctx);
    this.syncBusyControls();
    return panelNode;
  },

  renderResult(ctx) {
    if (!this.resultBox || !this.root) return;
    if (this.error) {
      replace(this.resultBox, h("p", { class: "warnbox" }, this.error));
      return;
    }
    if (!this.last) {
      const nodes = [h("p", { class: "note" }, t("シナリオを選んで 1 クリック実行"))];
      if (this.scenarioKey === "nudge") nodes.push(this.nudgePanel(ctx, null));
      replace(this.resultBox, ...nodes);
      return;
    }
    const { data, rtt, body } = this.last;
    const spans = data.spans || [];
    const selected = spans.filter((s) => s.selected);
    const tokensIn = spans.reduce((acc, s) => acc + (s.token_count || 0), 0);
    const tokensOut = selected.reduce((acc, s) => acc + (s.token_count || 0), 0);
    const pct = tokensIn ? Math.round(((tokensIn - tokensOut) / tokensIn) * 100) : 0;
    const protectedCount = spans.filter((s) => s.protected).length;
    const advisory = data.advisory;
    const nudge = advisory?.recommended_nudge ?? null;
    const copyBody = selected.map((s) => s.text).join("\n\n") + (nudge ? `\n${nudge}` : "");

    const afterChildren = [];
    selected.forEach((sp, i) => {
      if (i) afterChildren.push(document.createTextNode("\n\n"));
      if (sp.protected) afterChildren.push(h("span", { class: "line-protected" }, sp.text));
      else afterChildren.push(document.createTextNode(sp.text));
    });

    const compare = h("div", { class: "compare-grid" },
      h("div", { class: "compare-pane" },
        h("div", { class: "compare-head" },
          h("span", {}, t("元のツール出力 (Before)")),
          badge(t("{n} トークン", { n: tokensIn.toLocaleString() })),
        ),
        h("pre", { class: "compare-body" }, body.raw_text),
      ),
      h("div", { class: "compare-pane after" },
        h("div", { class: "compare-head" },
          h("span", {}, t("LLM に渡される出力 (After)")),
          h("div", { style: "display:flex;gap:6px;align-items:center" },
            badge(`-${pct}% (${tokensOut.toLocaleString()} tok)`, "ok"),
            badge(`${fmtNum(data.latency_ms)} ms`, "info"),
            h("button", { class: "small", type: "button", onclick: () => copyText(copyBody) }, t("コピー")),
          ),
        ),
        h("pre", { class: "compare-body" }, afterChildren),
        nudge
          ? h("div", { class: "nudge-box" },
            h("strong", {}, t("Guard v2 Soft Nudge（APC-safe 1 行追記）")),
            nudge)
          : null,
      ),
    );

    const nudgePanel = this.scenarioKey === "nudge" ? this.nudgePanel(ctx, data) : null;

    const spanRows = [...spans].sort((a, b) => b.ranking_score - a.ranking_score).map((sp) => h("tr", { style: sp.selected ? "" : "opacity:0.5" },
      h("td", {}, sp.protected ? [badge(t("保護"), "err"), " "] : null, sp.selected ? badge(t("選択"), "ok") : badge(t("除外"), "")),
      h("td", {}, h("code", {}, sp.span_id)),
      h("td", {}, probBar(sp.calibrated_prob, sp.protected ? "var(--err)" : "var(--accent)")),
      h("td", { class: "num" }, String(sp.token_count)),
      h("td", {}, h("code", {}, String(sp.text).split("\n")[0].slice(0, 90))),
    ));

    const curl = curlFor("POST", `${this.baseUrl(ctx)}/v1/kev/score_spans`, body);

    replace(this.resultBox,
      responseMeta(data, rtt),
      h("p", { class: "note" },
        t("圧縮完了: {before} → {after} トークン（-{pct}%）", { before: tokensIn, after: tokensOut, pct })),
      advisory
        ? h("p", { class: "note" },
          t("advisory: {trigger} · 連続 {n} · 類似度 {sim}", {
            trigger: advisory.trigger,
            n: advisory.consecutive_same_error,
            sim: fmtNum(advisory.last_error_cosine_sim),
          }))
        : null,
      protectedCount ? h("p", { class: "note" }, t("保護スパンが {n} 件残ります", { n: protectedCount })) : null,
      compare,
      nudgePanel,
      h("details", { class: "disclosure" },
        h("summary", {}, `${t("スパンごとのスコア詳細を見る")} (${t("{sel}/{total} スパン選択", { sel: selected.length, total: spans.length })})`),
        h("div", { class: "disclosure-body" },
          h("table", {},
            h("thead", {}, h("tr", {},
              h("th", {}, t("状態")),
              h("th", {}, t("スパン")),
              h("th", {}, t("スコア")),
              h("th", {}, t("トークン")),
              h("th", {}, t("抜粋")),
            )),
            h("tbody", {}, spanRows))),
      ),
      h("details", { class: "disclosure" },
        h("summary", {}, t("curl コマンドを見る")),
        h("div", { class: "disclosure-body" }, codeBox("POST /v1/kev/score_spans", curl)),
      ),
    );
  },

  nudgePanel(ctx, data) {
    const advisory = data?.advisory;
    this.nudgeReplayButton = h("button", {
      type: "button",
      class: "small",
      disabled: this.running || this.replaying,
      onclick: () => this.replayNudge(ctx),
    }, t("3 回続けて実行（Nudge を再現）"));
    this.nudgeResetButton = h("button", {
      type: "button",
      class: "small",
      disabled: this.running || this.replaying,
      onclick: () => this.resetSession(ctx),
    }, t("セッションをリセット"));
    return h("div", { class: "panel", style: "background:var(--panel-subtle);margin-top:12px" },
      h("div", { class: "row", style: "align-items:center;margin-bottom:8px" },
        badge(t("連続失敗: {n} / 3", { n: advisory?.consecutive_same_error ?? 0 }), advisory?.trigger && advisory.trigger !== "none" ? "warn" : ""),
        this.nudgeReplayButton,
        this.nudgeResetButton,
      ),
      h("p", { class: "note", style: "margin:0" }, t("同じセッションでエラーを送り続けると、3 回目に Guard v2 の Soft Nudge が返ります。")),
      data?.mode === "shadow" ? h("p", { class: "note", style: "margin:6px 0 0" }, t("shadow モードでは Nudge は返りません（ログにだけ記録されます）。")) : null,
    );
  },

  async runCompression(ctx, { body = null, replay = false } = {}) {
    if (this.running || (!replay && this.replaying) || !this.root) return;
    const generation = this.generation;
    const payload = body ?? this.payload();
    if (!payload.raw_text || !String(payload.raw_text).trim()) {
      toast(t("入力が空です。シナリオを選ぶか、ツール出力を貼り付けてください。"), "err");
      return;
    }
    if (!(payload.token_budget >= 1)) {
      toast(t("token_budget は 1 以上にしてください"), "err");
      return;
    }
    if (payload.session_id === undefined) delete payload.session_id;
    this.running = true;
    this.error = null;
    this.syncBusyControls();
    if (this.statusBox) this.statusBox.textContent = t("実行中…");
    try {
      const { data, rtt } = await kev("POST", "/v1/kev/score_spans", payload);
      if (this.generation !== generation || !this.root) return;
      this.last = { data, rtt, body: payload };
    } catch (e) {
      if (this.generation !== generation || !this.root) return;
      this.error = t("出力の圧縮に失敗しました: {msg}", { msg: e.message });
    } finally {
      if (this.generation === generation) {
        this.running = false;
        this.syncBusyControls();
        if (this.statusBox) this.statusBox.textContent = "";
        this.renderResult(ctx);
      }
    }
  },

  async replayNudge(ctx) {
    if (this.running || this.replaying) return;
    const generation = this.generation;
    this.replaying = true;
    this.syncBusyControls();
    try {
      this.applyScenario("nudge");
      await this.resetSession(ctx, { silent: true });
      for (let i = 0; i < 3; i++) {
        if (this.generation !== generation || !this.root) break;
        await this.runCompression(ctx, { replay: true });
        if (this.generation !== generation || !this.root) break;
        await sleep(300);
      }
    } finally {
      if (this.generation === generation) {
        this.replaying = false;
        this.syncBusyControls();
        if (this.root) this.renderResult(ctx);
      }
    }
  },

  async resetSession(ctx, { silent = false } = {}) {
    if (this.running) return;
    const generation = this.generation;
    const sid = this.sessionInput?.value.trim();
    if (!sid) return;
    try {
      await kev("DELETE", `/v1/kev/sessions/${encodeURIComponent(sid)}`);
      if (this.generation !== generation || !this.root) return;
      this.last = null;
      this.error = null;
      this.renderResult(ctx);
      if (!silent) toast(t("セッションをリセットしました"));
    } catch (e) {
      if (this.generation !== generation || !this.root) return;
      if (!silent) toast(e.message, "err");
    }
  },

  renderPre(ctx, tabs) {
    this.guardAction = h("input", { name: "proposed_action", value: "pytest tests/unit/test_calc.py" });
    this.guardTargets = h("input", { name: "target_files", value: "src/calc.py" });
    this.guardScope = h("input", { name: "allowed_scope", value: "src/calc.py, tests/unit/test_calc.py" });
    this.guardFailed = h("textarea", { name: "failed", rows: 3 }, "pytest tests/unit/test_calc.py | ZeroDivisionError | division by zero");
    this.guardSession = h("input", { name: "guard_session", placeholder: "sess-1" });
    this.guardHead = h("input", { name: "head_name", value: "guard" });
    this.guardResult = h("div");

    this.eventSession = h("input", { name: "event_session", value: "sess-1" });
    this.eventType = h("select", { name: "event_type" },
      ["failure", "edit", "bash_ok", "read_only", "intent", "observation", "action"].map((x) => h("option", {}, x)));
    this.eventText = h("input", { name: "event_text", value: "pytest tests/unit/test_calc.py" });
    this.eventError = h("input", { name: "event_error", placeholder: "ZeroDivisionError" });
    this.eventTargets = h("input", { name: "event_targets", placeholder: "src/calc.py" });
    this.eventResult = h("pre", {}, "");
    this.guardButton = h("button", { class: "primary", type: "button", onclick: () => this.runGuard(ctx) }, t("guard を試す"));
    this.eventSendButton = h("button", { type: "button", onclick: () => this.sendEvent(ctx) }, t("イベント送信"));
    this.eventDeleteButton = h("button", { type: "button", class: "danger", onclick: () => this.deleteSession(ctx) }, t("セッション削除"));

    const guardCurlBox = h("div");
    const eventCurlBox = h("div");
    this.guardCurlBox = guardCurlBox;
    this.eventCurlBox = eventCurlBox;

    return panel(t("Pre-Tool Guard（Experimental）"), null,
      tabs,
      h("div", { class: "alert warn" },
        h("strong", {}, t("注意: Pre-Tool /guard は Experimental 機能です")),
        h("div", {}, t("v0.1 プリセットの GuardHead は短い手書き入力に対して誤検知することがあります。まずは Shadow Mode で実データを観測してから有効化してください。")),
      ),
      h("div", { class: "grid2" },
        h("div", {},
          h("h3", {}, t("guard を試す")),
          h("div", { class: "row", style: "margin-bottom:10px" },
            h("label", { class: "field", style: "flex:2 1 240px" }, t("proposed_action（これから実行する操作）"), this.guardAction),
            h("label", { class: "field" }, t("target_files（カンマ区切り）"), this.guardTargets),
            h("label", { class: "field" }, t("allowed_scope（カンマ区切り）"), this.guardScope),
          ),
          h("label", { class: "field", style: "margin-bottom:10px" }, t("failed_attempts（1 行 1 件: action | error_type | error_message）"), this.guardFailed),
          h("div", { class: "row", style: "margin-bottom:10px" },
            h("label", { class: "field" }, t("session_id（任意）"), this.guardSession),
            h("label", { class: "field" }, "head_name", this.guardHead),
            this.guardButton,
          ),
          this.guardResult,
          h("details", { class: "disclosure" },
            h("summary", {}, t("curl コマンドを見る")),
            h("div", { class: "disclosure-body" }, guardCurlBox),
          ),
        ),
        h("div", {},
          h("h3", {}, t("セッションイベント")),
          h("div", { class: "row", style: "margin-bottom:10px" },
            h("label", { class: "field" }, t("セッション ID"), this.eventSession),
            h("label", { class: "field" }, "event_type", this.eventType),
          ),
          h("label", { class: "field", style: "margin-bottom:10px" }, "text", this.eventText),
          h("div", { class: "row", style: "margin-bottom:10px" },
            h("label", { class: "field" }, t("error_type（failure 時）"), this.eventError),
            h("label", { class: "field" }, t("target_files（カンマ区切り）"), this.eventTargets),
          ),
          h("div", { class: "row", style: "margin-bottom:10px" },
            this.eventSendButton,
            this.eventDeleteButton,
          ),
          this.eventResult,
          h("details", { class: "disclosure" },
            h("summary", {}, t("curl コマンドを見る")),
            h("div", { class: "disclosure-body" }, eventCurlBox),
          ),
        ),
      ),
    );
  },

  async runGuard(ctx) {
    if (!this.root) return;
    const failed = this.guardFailed.value.split("\n").map((l) => l.trim()).filter(Boolean).map((line) => {
      const [action, error_type = "", error_message = ""] = line.split("|").map((x) => x.trim());
      return { action, error_type, error_message };
    });
    const body = {
      proposed_action: this.guardAction.value,
      target_files: csv(this.guardTargets.value),
      allowed_scope: csv(this.guardScope.value),
      failed_attempts: failed,
      head_name: this.guardHead.value || "guard",
    };
    if (this.guardSession.value.trim()) body.session_id = this.guardSession.value.trim();
    replace(this.guardCurlBox, codeBox("POST /v1/kev/guard", curlFor("POST", `${this.baseUrl(ctx)}/v1/kev/guard`, body)));
    if (this.guardButton) this.guardButton.disabled = true;
    try {
      const { data, rtt } = await kev("POST", "/v1/kev/guard", body);
      if (!this.root) return;
      const sig = data.signal;
      replace(this.guardResult,
        responseMeta(data, rtt),
        h("div", { class: "row", style: "align-items:center" },
          data.blocked ? badge("BLOCK", "err") : badge("ALLOW", "ok"),
          (data.reasons || []).map((r) => badge(r, "err")),
          data.shadow ? badge(`shadow would_block=${data.shadow.would_block}`, "warn") : null),
        h("table", {}, h("tbody", {},
          h("tr", {},
            h("td", {}, "repeat_failure"),
            h("td", {}, probBar(sig.repeat_failure_prob, sig.repeat_failure_triggered ? "var(--err)" : "var(--ok)")),
            h("td", {}, sig.repeat_failure_triggered ? badge(t("閾値超過"), "err") : badge("OK", "ok"))),
          h("tr", {},
            h("td", {}, "scope_drift"),
            h("td", {}, probBar(sig.scope_drift_prob, sig.scope_drift_triggered ? "var(--err)" : "var(--ok)")),
            h("td", {}, sig.scope_drift_triggered ? badge(t("閾値超過"), "err") : badge("OK", "ok"))),
        )),
      );
    } catch (e) {
      if (!this.root) return;
      replace(this.guardResult, h("p", { class: "warnbox" }, t("guard の実行に失敗しました: {msg}", { msg: e.message })));
    } finally {
      if (this.guardButton) this.guardButton.disabled = false;
    }
  },

  async sendEvent(ctx) {
    if (!this.root) return;
    const sidRaw = this.eventSession.value.trim();
    if (!sidRaw) {
      toast(t("session_id を入力してください"), "err");
      return;
    }
    const sid = encodeURIComponent(sidRaw);
    const body = {
      event_type: this.eventType.value,
      text: this.eventText.value,
      error_type: this.eventError.value || "",
      target_files: csv(this.eventTargets.value),
    };
    replace(this.eventCurlBox, codeBox(`POST /v1/kev/sessions/${sid}/events`, curlFor("POST", `${this.baseUrl(ctx)}/v1/kev/sessions/${sid}/events`, body)));
    if (this.eventSendButton) this.eventSendButton.disabled = true;
    try {
      const { data } = await kev("POST", `/v1/kev/sessions/${sid}/events`, body);
      if (!this.root) return;
      this.eventResult.textContent = JSON.stringify(data, null, 2);
      toast(t("イベントを送信しました"));
    } catch (e) {
      if (!this.root) return;
      this.eventResult.textContent = e.message;
      toast(t("イベント送信に失敗しました: {msg}", { msg: e.message }), "err");
    } finally {
      if (this.eventSendButton) this.eventSendButton.disabled = false;
    }
  },

  async deleteSession(ctx) {
    const sidRaw = this.eventSession.value.trim();
    if (!sidRaw) {
      toast(t("session_id を入力してください"), "err");
      return;
    }
    const sid = encodeURIComponent(sidRaw);
    if (!(await confirmDialog(t("セッションを削除しますか？"), { okLabel: t("削除"), danger: true }))) return;
    if (!this.root) return;
    if (this.eventDeleteButton) this.eventDeleteButton.disabled = true;
    try {
      const { data } = await kev("DELETE", `/v1/kev/sessions/${sid}`);
      if (!this.root) return;
      this.eventResult.textContent = JSON.stringify(data, null, 2);
      toast(t("セッションを削除しました"));
    } catch (e) {
      if (!this.root) return;
      this.eventResult.textContent = e.message;
      toast(e.message, "err");
    } finally {
      if (this.eventDeleteButton) this.eventDeleteButton.disabled = false;
    }
  },
};

// ---------------------------------------------------------------------------
// Integrate
// ---------------------------------------------------------------------------

function integrateSignature(serving) {
  return [
    serving ? "1" : "0",
    serving?.base_url ?? "",
    serving?.endpoints?.length ?? 0,
    serving?.docs_url ?? "",
  ].join("|");
}

export const IntegrateView = {
  tab: "claude",
  sig: null,

  mount(root, params, ctx) {
    this.root = root;
    this.sig = null;
    this.render(ctx);
  },

  unmount() {
    this.root = null;
  },

  refresh(ctx) {
    if (integrateSignature(ctx.store.serving) !== this.sig) this.render(ctx);
  },

  render(ctx) {
    if (!this.root) return;
    const serving = ctx.store.serving;
    const base = serving?.base_url ?? location.origin;
    this.sig = integrateSignature(serving);
    const snippets = {
      claude: {
        title: t("Claude Code（最短 2 コマンド）"),
        note: t("既存の Claude Code 設定を壊さずに Post-Tool Guard v2（Soft Nudge）フックを登録します。サーバー停止時も Fail-Open で Claude Code を止めません。"),
        code: `# 1. Register the hooks in this project (use --scope user for every project)\nkev init claude-code --base-url ${base}\n\n# 2. Check the connection, serving model and saved tokens\nkev status`,
      },
      python: {
        title: t("Python クライアント (KevClient)"),
        note: t("任意の Python エージェントへ数行で組み込めます。サーバー停止・タイムアウト時も元の出力をそのまま返しエージェントを止めません。"),
        code: `from commandkev.client import KevClient, append_nudge, selected_text\n\nkev = KevClient(base_url="${base}", session_id=task_id)\nres = kev.score_spans(\n    intent=task_description,\n    raw_text=tool_output,\n    source_type="test_log",\n    token_budget=500,\n    tool_name="bash",\n    is_error=exit_code != 0,\n)\nobservation = append_nudge(selected_text(res), res.advisory)`,
      },
      curl: {
        title: t("HTTP / curl"),
        note: t("どの言語のフレームワークからでも直接呼び出せます。"),
        code: `curl -s ${base}/v1/kev/health\ncurl -s ${base}/v1/kev/metrics\ncurl -sS -X POST ${base}/v1/kev/score_spans \\\n  -H 'content-type: application/json' \\\n  -d '{"intent":"Fix the failing test","raw_text":"<tool output>","source_type":"test_log","token_budget":200,"tool_name":"bash","is_error":true}'`,
      },
    };
    const cur = snippets[this.tab];
    const endpoints = serving?.endpoints ?? [];

    const snippetsPanel = panel(t("稼働中エンドポイント"), t("コピーしてそのまま実行できます（現在のポート設定を自動反映済み）"),
      h("div", { class: "row", style: "margin-bottom:12px" },
        h("code", {}, `${base}/v1/kev`),
        h("button", { class: "small", type: "button", onclick: () => copyText(`${base}/v1/kev`) }, t("コピー")),
      ),
      h("div", { class: "tabs" },
        [["claude", "Claude Code"], ["python", "Python (KevClient)"], ["curl", "HTTP / curl"]].map(([k, label]) =>
          h("button", {
            type: "button",
            class: this.tab === k ? "active" : "",
            onclick: () => { this.tab = k; this.render(ctx); },
          }, label)),
      ),
      h("p", { class: "note", style: "margin:0 0 8px" }, cur.note),
      codeBox(cur.title, cur.code),
    );

    const endpointRows = endpoints.map((e) => h("tr", {},
      h("td", {}, badge(e.method, e.method === "GET" ? "ok" : e.method === "DELETE" ? "err" : "info")),
      h("td", {}, h("code", {}, e.url)),
      h("td", { class: "note" }, e.description),
      h("td", { class: "num" }, h("button", { class: "small ghost", type: "button", onclick: () => copyText(e.url) }, t("コピー"))),
    ));

    const endpointsPanel = panel(t("API エンドポイント一覧"), null,
      h("div", { class: "row", style: "margin-bottom:12px" },
        h("a", { href: serving?.docs_url ?? `${base}/docs`, target: "_blank", rel: "noopener" }, t("Swagger UI を開く")),
        " ",
        h("a", { href: `${base}/openapi.json`, target: "_blank", rel: "noopener" }, t("openapi.json を開く")),
      ),
      serving
        ? h("table", {},
          h("thead", {}, h("tr", {},
            h("th", {}, t("メソッド")),
            h("th", {}, t("パス")),
            h("th", {}, t("用途")),
            h("th", {}, ""),
          )),
          h("tbody", {}, endpointRows))
        : h("p", { class: "note" }, t("稼働サーバーが見つかりません。`kev gui` を起動してください。")),
    );

    replace(this.root, snippetsPanel, endpointsPanel);
  },
};

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

function unifiedRows(store) {
  const official = (store.officialPresets || []).map((p) => {
    const model = (store.models || []).find((m) => m.id === p.model_id) ?? null;
    return {
      id: p.model_id,
      name: p.name,
      kind: "official",
      readOnly: true,
      backbone: p.backbone_id,
      description: p.description,
      downloaded: Boolean(p.downloaded),
      presetName: p.name,
      model,
      status: model?.status ?? (p.downloaded ? "ready" : "incomplete"),
      origin: null,
      metrics: model?.metrics ?? null,
    };
  });
  const seen = new Set(official.map((r) => r.id));
  const workspace = (store.models || [])
    .filter((m) => !seen.has(m.id))
    .map((m) => ({
      id: m.id,
      name: m.name,
      kind: m.source === "preset" ? "official" : "workspace",
      readOnly: m.source === "preset",
      backbone: m.backbone_id,
      description: "",
      downloaded: Boolean(m.has_weights),
      presetName: null,
      model: m,
      status: m.status,
      origin: m.origin ?? null,
      metrics: m.metrics ?? null,
    }));
  return [...official, ...workspace];
}

function modelHeadline(row) {
  const metrics = row.metrics || {};
  const pick = ["recall_at_budget", "guard_f1", "guard_fpr", "span_ece"];
  const parts = [];
  for (const name of pick) {
    const key = metrics[name] !== undefined
      ? name
      : Object.keys(metrics).find((k) => k.split(".").pop() === name);
    if (key !== undefined) parts.push(`${name}=${fmtNum(metrics[key])}`);
  }
  return parts.join("  ");
}

function statusBadgeFor(row, { serving, pulling }) {
  if (serving) return badge(t("推論中"), "info");
  if (row.kind === "official") {
    if (pulling) return badge(t("Pull 中…"), "warn");
    return row.downloaded ? badge(t("取得済み"), "ok") : badge(t("未取得"));
  }
  return badge(row.status ?? (row.downloaded ? "ready" : "incomplete"));
}

function modelKindBadge(row) {
  if (row.kind === "official") return badge("Official");
  if (row.origin && !["synthetic", "traces"].includes(row.origin)) {
    return badge(t("取込: {origin}", { origin: row.origin }), "warn");
  }
  return badge("Workspace", "info");
}

function calibrationTable(calibration) {
  if (!calibration?.heads) return h("div", { class: "empty" }, t("なし"));
  return h("table", {},
    h("thead", {}, h("tr", {},
      h("th", {}, "head"),
      h("th", {}, t("NLL 前→後")),
      h("th", {}, t("ECE 前→後")),
    )),
    h("tbody", {}, Object.entries(calibration.heads).map(([name, c]) => h("tr", {},
      h("td", {}, name),
      h("td", {}, `${fmtNum(c.nll_before)} → ${fmtNum(c.nll_after)}`),
      h("td", {}, `${fmtNum(c.ece_before)} → ${fmtNum(c.ece_after)}`),
    ))));
}

function captureFocus(root) {
  const el = document.activeElement;
  if (!el || !root || !root.contains(el)) return null;
  if (el.name) return { kind: "name", tag: el.tagName.toLowerCase(), value: el.name };
  if (el.dataset && el.dataset.filter) return { kind: "filter", value: el.dataset.filter };
  return null;
}

function restoreFocus(root, info) {
  if (!root || !info) return;
  const selector = info.kind === "name"
    ? `${info.tag}[name="${info.value}"]`
    : `[data-filter="${info.value}"]`;
  const el = root.querySelector(selector);
  if (el) el.focus();
}

export const ModelsView = {
  filter: "all",
  pendingId: null,
  busySwitch: false,
  busyPulling: new Set(),
  backend: "auto",
  renderSig: null,
  openDrawerId: null,
  openRow: null,
  drawerBusy: false,
  drawerLoading: false,
  drawerLoadToken: 0,
  drawerStateKey: null,
  pendingDrawerRefresh: false,
  switchTarget: null,
  switchStarted: null,

  mount(root, params, ctx) {
    this.root = root;
    this.pendingId = params.get("id");
    this.renderSig = null;
    if (!["auto", "mlx", "torch"].includes(this.backend)) this.backend = "auto";
    this.render(ctx);
  },

  unmount() {
    this.root = null;
    this.renderSig = null;
    this.pendingId = null;
    this.openDrawerId = null;
    this.openRow = null;
    this.drawerBusy = false;
    this.drawerLoading = false;
    this.drawerLoadToken += 1;
    this.drawerStateKey = null;
    this.pendingDrawerRefresh = false;
    this.busySwitch = false;
    this.switchTarget = null;
    this.switchStarted = null;
    this.updateElapsed = null;
  },

  refresh(ctx) {
    if (!this.root) return;
    this.render(ctx);
    if (this.pendingId) {
      const row = unifiedRows(ctx.store).find((r) => r.id === this.pendingId);
      if (row) {
        this.pendingId = null;
        this.openDrawer(ctx, row);
        return;
      }
    }
    if (this.drawerLoading) return;
    const drawerRoot = document.getElementById("drawer-root");
    if (this.openDrawerId) {
      if (!drawerRoot || !drawerRoot.firstChild) {
        this.openDrawerId = null;
        this.openRow = null;
        this.drawerBusy = false;
        this.drawerStateKey = null;
      } else {
        const row = unifiedRows(ctx.store).find((r) => r.id === this.openDrawerId);
        const busy = ctx.activeJobs().some((j) => j.target?.model === this.openDrawerId);
        const pulling = row
          ? Boolean(pullJobFor(ctx, row)) || this.busyPulling.has(row.id)
          : false;
        const serving = ctx.store.serving?.model_id === this.openDrawerId;
        const switching = Boolean(ctx.store.serving?.switching) || this.busySwitch;
        const stateKey = `${busy}|${pulling}|${row?.downloaded}|${serving}|${switching}`;
        if (this.pendingDrawerRefresh || stateKey !== this.drawerStateKey) {
          this.pendingDrawerRefresh = false;
          this.drawerStateKey = stateKey;
          this.drawerBusy = busy;
          if (row) this.openDrawer(ctx, row);
        }
      }
    }
  },

  render(ctx) {
    if (!this.root) return;
    const store = ctx.store;
    const rows = unifiedRows(store);
    const filtered = rows.filter((r) => this.filter === "all"
      || (this.filter === "official" ? r.kind === "official" : r.kind !== "official"));
    const switching = Boolean(store.serving?.switching) || this.busySwitch;
    const switchTarget = this.switchTarget ?? store.serving?.switch?.target;
    const switchStarted = this.switchStarted ?? store.serving?.switch?.started_at;
    const activePulls = rows
      .map((r) => ({ row: r, job: pullJobFor(ctx, r) }))
      .filter((x) => x.job);

    const sig = JSON.stringify({
      filter: this.filter,
      rows: rows.map((r) => [
        r.id, r.name, r.kind, r.downloaded, r.status, r.origin, r.backbone,
        r.description, r.metrics ? JSON.stringify(r.metrics) : "",
      ]),
      serving: store.serving?.model_id ?? null,
      switching: Boolean(store.serving?.switching),
      switchStatus: store.serving?.switch?.status ?? null,
      switchError: store.serving?.switch?.error ?? null,
      switchTarget: switchTarget ?? null,
      switchStarted: switchStarted ?? null,
      training: Boolean(store.serving?.training_active),
      busySwitch: this.busySwitch,
      busyPulling: [...this.busyPulling].sort(),
      activePulls: activePulls.map(({ row, job }) => `${row.id}:${job.id}:${job.state}`),
    });
    if (sig === this.renderSig) {
      if (this.updateElapsed) this.updateElapsed();
      return;
    }
    this.renderSig = sig;
    const focus = captureFocus(this.root);

    const elapsedBanners = [];
    const banners = [];
    if (store.serving?.switch?.status === "error") {
      banners.push(h("div", { class: "alert warn", style: "border-color:var(--err);color:var(--err)" },
        t("切り替えに失敗しました（{target}）: {error}", {
          target: store.serving.switch.target ?? "heuristic",
          error: store.serving.switch.error ?? "-",
        })));
    }
    if (store.serving?.training_active) {
      banners.push(h("div", { class: "alert warn" },
        t("学習系ジョブが実行中です。同一マシンでの推論は GPU を奪い合うため遅くなる可能性があります。")));
    }
    if (switching) {
      const target = switchTarget ?? "heuristic";
      const banner = h("div", { class: "alert warn" });
      const label = document.createTextNode("");
      banner.append(label);
      const update = () => {
        label.nodeValue = t("切替中: {target}（{d}）", {
          target, d: fmtDuration(switchStarted),
        });
      };
      update();
      elapsedBanners.push(update);
      banners.push(banner);
    }
    for (const { row, job } of activePulls) {
      const banner = h("div", { class: "alert warn" });
      const label = document.createTextNode("");
      const link = h("a", { href: `#jobs?id=${encodeURIComponent(job.id)}` }, t("ジョブログを見る"));
      const update = () => {
        label.nodeValue = t("Pull 中: {name}（{d}）", {
          name: row.name, d: fmtDuration(job.started_at),
        });
      };
      update();
      replace(banner, label, " ", link);
      elapsedBanners.push(update);
      banners.push(banner);
    }
    this.updateElapsed = () => { for (const update of elapsedBanners) update(); };

    const backendSel = h("select", { name: "backend", style: "width:auto" },
      ["auto", "mlx", "torch"].map((v) => h("option", { value: v, selected: this.backend === v }, v)));
    backendSel.addEventListener("change", (e) => { this.backend = e.target.value; });
    const releaseDisabled = !store.serving?.model_id || switching;
    const toolbar = h("div", { class: "row", style: "align-items:flex-end;margin-bottom:12px" },
      h("label", { class: "field", style: "flex:0 1 160px" }, t("推論バックエンド"), backendSel),
      h("button", { type: "button", disabled: releaseDisabled, onclick: () => this.release(ctx) }, t("heuristic に戻す")),
      h("button", { type: "button", onclick: () => this.openImport(ctx) }, `+ ${t("Colab 等からモデルを取り込む")}`),
    );

    const tableRows = filtered.map((row) => {
      const serving = store.serving?.model_id === row.id;
      const job = pullJobFor(ctx, row);
      const pulling = Boolean(job) || this.busyPulling.has(row.id);
      const status = statusBadgeFor(row, { serving, pulling });
      let action = null;
      if (serving) {
        action = badge("Active", "ok");
      } else if (row.kind === "official" && !row.downloaded) {
        action = h("button", {
          class: "small",
          type: "button",
          disabled: pulling,
          onclick: (e) => { e.stopPropagation(); this.pull(ctx, row); },
        }, pulling ? t("Pull 中…") : t("Pull"));
      } else if (row.downloaded) {
        action = h("button", {
          class: "primary small",
          type: "button",
          disabled: switching,
          onclick: (e) => { e.stopPropagation(); this.switchTo(ctx, row); },
        }, switching ? t("切替中…") : t("使う"));
      }
      return h("tr", { class: "clickable", onclick: () => this.openDrawer(ctx, row) },
        h("td", {},
          h("div", { style: "display:flex;align-items:center;gap:6px;flex-wrap:wrap" },
            h("strong", {}, row.name),
            row.kind === "official" && /qwen3[-.]?0?\.?6b/i.test(row.name) ? badge(t("推奨"), "ok") : null,
            modelKindBadge(row),
          ),
          row.kind === "official" && row.description ? h("div", { class: "note" }, row.description) : null,
        ),
        h("td", {}, h("code", {}, row.backbone ?? "-")),
        h("td", {}, h("div", { class: "row", style: "align-items:center;gap:8px" }, status, action)),
        h("td", {}, h("code", {}, modelHeadline(row) || "-")),
      );
    });

    const panelNode = panel(
      t("すべてのモデル（公式プリセット・ローカルモデル）"),
      t("重複なし・1 つのリストで取得から切り替えまで完結します。行をクリックすると右側に詳細が開きます。"),
      toolbar,
      h("div", { class: "chips" },
        [["all", t("すべて")], ["official", t("公式プリセット")], ["workspace", t("ローカル / 取込")]].map(([k, label]) =>
          h("button", {
            type: "button",
            class: `chip ${this.filter === k ? "active" : ""}`,
            "data-filter": k,
            onclick: () => { this.filter = k; this.render(ctx); },
          }, label)),
      ),
      ...banners,
      tableRows.length
        ? h("table", {},
          h("thead", {}, h("tr", {},
            h("th", {}, t("モデル")),
            h("th", {}, "backbone"),
            h("th", {}, `${t("状態")} / ${t("操作")}`),
            h("th", {}, t("評価指標")),
          )),
          h("tbody", {}, tableRows))
        : h("p", { class: "empty" }, t("モデルがありません")),
    );
    replace(this.root, panelNode);
    restoreFocus(this.root, focus);
  },

  async switchTo(ctx, row) {
    if (this.busySwitch) return false;
    const label = row.id;
    const ok = await confirmDialog(
      t("推論モデルを「{label}」に切り替えますか？\n切替中のリクエストはヒューリスティックで応答し、全セッションはリセットされます。", { label }),
      { okLabel: t("切り替える") },
    );
    if (!ok || !this.root) return false;
    this.busySwitch = true;
    this.switchTarget = row.id;
    this.switchStarted = new Date().toISOString();
    this.render(ctx);
    let res = false;
    try {
      res = await ctx.switchServing(row.id, { confirm: false, backend: this.backend });
    } finally {
      this.busySwitch = false;
      this.switchTarget = null;
      this.switchStarted = null;
      this.render(ctx);
    }
    return res;
  },

  async release(ctx) {
    if (this.busySwitch) return;
    const ok = await confirmDialog(
      t("推論モデルを heuristic に戻しますか？\n読み込み済みのモデルを解放し、全セッションはリセットされます。"),
      { okLabel: t("heuristic に戻す") },
    );
    if (!ok || !this.root) return;
    this.busySwitch = true;
    this.switchTarget = "heuristic";
    this.switchStarted = new Date().toISOString();
    this.render(ctx);
    try {
      await ctx.switchServing(null, { confirm: false, backend: this.backend });
    } finally {
      this.busySwitch = false;
      this.switchTarget = null;
      this.switchStarted = null;
      this.render(ctx);
    }
  },

  async pull(ctx, row) {
    if (row.kind !== "official" || !row.presetName) return;
    if (this.busyPulling.has(row.id)) return;
    this.busyPulling.add(row.id);
    this.render(ctx);
    try {
      const job = await ctx.guard(() => api("POST", `/official-presets/${encodeURIComponent(row.presetName)}/pull`), t("「{name}」の Pull を開始しました", { name: row.name }));
      if (job) await ctx.refresh();
    } finally {
      this.busyPulling.delete(row.id);
      if (this.root) this.render(ctx);
    }
  },

  async openDrawer(ctx, row) {
    const token = this.drawerLoadToken + 1;
    this.drawerLoadToken = token;
    this.openDrawerId = row.id;
    this.openRow = row;
    this.drawerLoading = true;
    let model = row.model;
    if (row.kind !== "official" || row.downloaded) {
      try { model = await api("GET", modelPath(row.id)); } catch (_) { model = row.model; }
    }
    if (token !== this.drawerLoadToken || !this.root || this.openDrawerId !== row.id) {
      if (token === this.drawerLoadToken) this.drawerLoading = false;
      return;
    }
    const serving = ctx.store.serving?.model_id === row.id;
    const switching = Boolean(ctx.store.serving?.switching) || this.busySwitch;
    const busy = ctx.activeJobs().some((j) => j.target?.model === row.id);
    const pulling = Boolean(pullJobFor(ctx, row)) || this.busyPulling.has(row.id);
    this.drawerBusy = busy;
    this.drawerStateKey = `${busy}|${pulling}|${row.downloaded}|${serving}|${switching}`;
    const meta = model?.head_meta || {};
    const heads = meta.heads || {};
    const body = [];

    if (row.kind === "official" && row.description) {
      body.push(h("p", { class: "note", style: "margin:0" }, row.description));
    }

    body.push(h("dl", { class: "kv" },
      h("dt", {}, t("モデル ID")), h("dd", {}, h("code", {}, row.id)),
      h("dt", {}, "Backbone"), h("dd", {}, row.backbone ?? "-"),
      h("dt", {}, t("状態")), h("dd", {}, statusBadgeFor(row, { serving, pulling })),
      h("dt", {}, t("ヘッド")), h("dd", {}, (model?.heads || []).join(", ") || "-"),
      h("dt", {}, t("取得元")), h("dd", {}, model?.manifest?.source ?? row.origin ?? (row.kind === "official" ? "official preset" : "-")),
      h("dt", {}, t("学習データ")), h("dd", {}, model?.dataset ? `${model.dataset}/${splitLabel(model.split)}` : "-"),
      h("dt", {}, t("較正済")), h("dd", {}, model ? (model.calibrated ? t("済") : t("未")) : "-"),
    ));

    if (row.kind === "official" && !row.downloaded) {
      body.push(h("p", { class: pulling ? "note" : "warnbox" },
        pulling ? t("Pull 中…") : t("未取得のモデルです。Pull すると詳細な評価指標と学習曲線が表示されます。")));
    } else if (model) {
      if (model.manifest?.error) body.push(h("p", { class: "warnbox" }, model.manifest.error));
      body.push(h("h3", {}, t("ヘッド（温度・推奨閾値）")));
      const headRows = Object.entries(heads).map(([name, spec]) => h("tr", {},
        h("td", {}, name),
        h("td", {}, JSON.stringify(spec.temperature ?? null)),
        h("td", {}, JSON.stringify(spec.recommended_threshold ?? null)),
      ));
      body.push(headRows.length
        ? h("table", {},
          h("thead", {}, h("tr", {}, h("th", {}, "head"), h("th", {}, t("温度")), h("th", {}, t("推奨閾値")))),
          h("tbody", {}, headRows))
        : h("div", { class: "empty" }, t("なし")));
      body.push(h("h3", {}, t("学習曲線")), lossChart(model.train_log || []));
      body.push(h("h3", {}, t("評価 (eval.json)")), metricsTable(model.eval, ["command", "backend_name"]));
      body.push(h("h3", {}, t("較正 (calibration.json)")), calibrationTable(model.calibration));
      body.push(h("h3", {}, t("ベンチ (bench.json)")), metricsTable(model.bench, ["command", "backend"]));
      if (model.config_yaml) {
        body.push(h("h3", {}, t("学習設定 (config.yaml)")), h("pre", {}, model.config_yaml));
      }
      if (model.has_weights && !model.has_config && !model.read_only) {
        body.push(this.assignConfig(ctx, model));
      }
      if (!model.read_only && model.has_weights && model.has_config && !busy) {
        body.push(this.operations(ctx, model));
      }
      if (busy) body.push(h("p", { class: "note" }, t("ジョブ実行中のため操作できません。")));
      else if (model.read_only) body.push(h("p", { class: "note" }, t("同梱プリセット（読み取り専用）です。較正・評価・削除はできません。")));
      else if (!model.has_weights) body.push(h("p", { class: "note" }, t("学習済みの重みがまだありません。")));
    }

    const footer = [];
    if (serving) {
      footer.push(badge(t("推論中"), "info"));
    } else if (row.kind === "official" && !row.downloaded) {
      footer.push(h("button", {
        class: "primary",
        type: "button",
        disabled: pulling,
        onclick: () => this.pull(ctx, row),
      }, pulling ? t("Pull 中…") : t("Pull")));
    } else if (row.downloaded) {
      footer.push(h("button", {
        class: "primary",
        type: "button",
        disabled: switching,
        onclick: async () => {
          const ok = await this.switchTo(ctx, row);
          if (ok) ctx.closeDrawer();
        },
      }, switching ? t("切替中…") : t("使う")));
    }
    if (row.kind === "workspace" && model && !model.read_only) {
      footer.push(h("button", {
        class: "danger",
        type: "button",
        disabled: serving || busy,
        title: serving ? t("推論中のモデルは削除できません") : "",
        onclick: () => this.remove(ctx, row.id),
      }, t("削除")));
    }

    openDrawer({
      title: row.name,
      badges: [serving ? badge(t("推論中"), "info") : modelKindBadge(row)],
      body,
      footer,
      onClose: () => {
        if (this.openDrawerId === row.id) {
          this.openDrawerId = null;
          this.openRow = null;
          this.drawerBusy = false;
          this.drawerStateKey = null;
        }
      },
    });
    if (token === this.drawerLoadToken) this.drawerLoading = false;
  },

  assignConfig(ctx, model) {
    const train = (ctx.store.presets || []).filter((p) => p.kind === "train");
    const match = train.filter((p) => p.backbone_id === model.backbone_id);
    const sel = h("select", {}, [...match, ...train.filter((p) => !match.includes(p))].map((p, i) =>
      h("option", { value: p.name, selected: i === 0 && match.length > 0 },
        `${p.name}  (${p.backbone_id ?? "?"})${match.includes(p) ? t(" ✓ backbone 一致") : ""}`)));
    const btn = h("button", { class: "primary", type: "button" }, t("割り当てる"));
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        const info = await ctx.guard(() => api("POST", `${modelPath(model.id)}/config`, { preset: sel.value }), t("学習テンプレートを割り当てました"));
        if (info) {
          this.pendingDrawerRefresh = true;
          await ctx.refresh();
        }
      } finally {
        if (btn.isConnected) btn.disabled = false;
      }
    });
    return h("div", {},
      h("h3", {}, t("学習テンプレート（YAML）")),
      h("p", { class: "note" }, t("このモデルは推論に使えます。ローカルで較正・評価・ベンチを行うには、学習時と同じ学習テンプレート（YAML）を割り当ててください。backbone・次元が一致しない場合はエラーになります。")),
      h("div", { class: "row" },
        h("label", { class: "field" }, t("学習テンプレート（YAML）"), sel),
        btn),
    );
  },

  operations(ctx, model) {
    const datasets = (ctx.store.datasets || []).filter((d) => d.splits.length);
    const dsSel = h("select", {}, datasets.map((d) => h("option", { value: d.name, selected: d.name === model.dataset }, d.name)));
    const splitSel = h("select");
    const fillSplits = () => {
      const d = (ctx.store.datasets || []).find((x) => x.name === dsSel.value);
      replace(splitSel, (d?.splits || []).map((s) => h("option", { value: s.split, selected: s.split === model.split }, splitLabel(s.split))));
    };
    dsSel.addEventListener("change", fillSplits);
    fillSplits();
    const evalSplit = h("select", {}, h("option", {}, "val"), h("option", {}, "test"));
    const budget = h("input", { type: "number", min: 1, value: 500 });
    const makeButton = (action, label) => {
      const btn = h("button", { type: "button" }, label);
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        try {
          const body = action === "bench"
            ? { num_runs: 20, num_spans: 16 }
            : { dataset: dsSel.value, split: splitSel.value, eval_split: evalSplit.value, budget: Number(budget.value) };
          const job = await ctx.guard(() => api("POST", `${modelPath(model.id)}/${action}`, body), t("{action} ジョブを開始しました", { action }));
          if (job) {
            this.pendingDrawerRefresh = true;
            await ctx.refresh();
          }
        } finally {
          if (btn.isConnected) btn.disabled = false;
        }
      });
      return btn;
    };
    return h("div", {},
      h("h3", {}, t("操作")),
      h("div", { class: "row" },
        h("label", { class: "field" }, t("対象データセット"), dsSel),
        h("label", { class: "field" }, "split", splitSel),
        h("label", { class: "field" }, t("評価 split"), evalSplit),
        h("label", { class: "field" }, t("トークン予算"), budget),
        makeButton("calibrate", t("較正")),
        makeButton("eval", t("評価")),
        makeButton("bench", t("ベンチ")),
      ),
    );
  },

  async remove(ctx, id) {
    if (!(await confirmDialog(t("モデル「{id}」を削除しますか？", { id }), { okLabel: t("削除"), danger: true }))) return;
    if (!this.root) return;
    const ok = await ctx.guard(() => api("DELETE", modelPath(id)), t("削除しました"));
    if (!this.root) return;
    if (ok) { ctx.closeDrawer(); await ctx.refresh(); }
  },

  openImport(ctx) {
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
      const train = (ctx.store.presets || []).filter((p) => p.kind === "train");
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

    const runImport = async () => {
      const modelName = name.value.trim();
      if (!modelName) {
        replace(status, h("p", { class: "warnbox" }, t("モデル名を入力してください")));
        return false;
      }
      if (!files["model.safetensors"].files[0] || !files["model.head_meta.json"].files[0]) {
        replace(status, h("p", { class: "warnbox" }, t("model.safetensors と model.head_meta.json を選択してください")));
        return false;
      }
      const enc = encodeURIComponent(modelName);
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
        await ctx.refresh();
        return true;
      } catch (err) {
        replace(status, h("p", { class: "warnbox" }, t("取り込みに失敗しました: {msg}", { msg: err.message })));
        await api("DELETE", `/model-imports/${enc}`).catch(() => null);
        return false;
      }
    };

    openModal({
      title: t("モデルの取り込み"),
      wide: true,
      body: [
        h("p", { class: "note", style: "margin:0" }, t("Google Colab 等で学習・較正した model.safetensors と model.head_meta.json の組を SHA-256 検証して取り込みます。")),
        h("div", { class: "row" },
          h("label", { class: "field" }, t("model.safetensors（必須）"), fileField(files["model.safetensors"])),
          h("label", { class: "field" }, t("model.head_meta.json（必須）"), fileField(files["model.head_meta.json"])),
        ),
        metaInfo,
        h("div", { class: "row" },
          h("label", { class: "field" }, t("train_log.jsonl（任意）"), fileField(files["train_log.jsonl"])),
          h("label", { class: "field" }, t("eval.json（任意）"), fileField(files["eval.json"])),
          h("label", { class: "field" }, t("calibration.json（任意）"), fileField(files["calibration.json"])),
        ),
        h("div", { class: "row" },
          h("label", { class: "field" }, t("モデル名"), name),
          h("label", { class: "field" }, t("取得元ラベル"), source),
        ),
        h("label", { class: "field" }, t("学習テンプレート（YAML）"), presetSel),
        h("p", { class: "note" }, t("較正（kev calibrate）済みの model.safetensors と model.head_meta.json の組を選んでください。SHA-256 で組の一致を検証します（best.safetensors との取り違えはエラーになります）。学習テンプレートを割り当てると、ローカルで較正・評価・ベンチが行えます。")),
        status,
      ],
      actions: [
        { label: t("キャンセル") },
        { label: t("取り込む"), primary: true, run: runImport },
      ],
    });
  },
};
