// Lab views: Datasets, Train, Jobs.

import { t } from "./i18n.js";
import {
  h, replace, toast, copyText, badge, codeBox, kvList, metricsTable, lossChart, stepsView,
  openDrawer, confirmDialog, fileField, fmtTime, fmtDuration, fmtNum, splitLabel, countsText,
  api, guarded,
} from "./ui.js";

// Smallest valid `AgentTraceRecord` shape shown in the upload tab.
const SAMPLE_TRACE_JSON = JSON.stringify(
  {
    task_id: "sample-0000",
    repo: "acme/python-service",
    intent: "Fix SyntaxError in src/parser.py",
    language: "python",
    source: "sample",
    tool_outputs: [
      {
        output_id: "testlog-0",
        source_type: "test_log",
        text: "FAILED tests/test_parser.py::test_parse_tokens",
      },
    ],
    actions: [
      {
        step: 0,
        action: "pytest tests/test_parser.py",
        target_files: ["src/parser.py"],
        allowed_scope: ["src/parser.py", "tests/test_parser.py"],
        succeeded: false,
        error_type: "SyntaxError",
        error_message: "unexpected EOF",
      },
    ],
    git_diff: "diff --git a/src/parser.py b/src/parser.py\n--- a/src/parser.py\n+++ b/src/parser.py",
  },
  null,
  2,
);

function panel(title, desc, ...children) {
  return h("section", { class: "panel" },
    h("div", { class: "panel-header" },
      h("div", {}, h("h2", {}, title), desc ? h("p", {}, desc) : null)),
    ...children);
}

function makeTabs(items) {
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
}

async function submitOnce(e, fn) {
  const btn = e.submitter;
  if (btn) btn.disabled = true;
  try {
    await fn();
  } finally {
    if (btn && btn.isConnected) btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Datasets
// ---------------------------------------------------------------------------

export const DataView = {
  createVisible: false,
  sampleBusy: false,
  sampleButton: null,

  mount(root, params, ctx) {
    this.root = root;
    this.list = h("div");
    this.createPanel = h("section", { class: "panel" });
    this.buildCreate(ctx);
    this.createPanel.hidden = !this.createVisible;
    this.toggleButton = h("button", {
      class: "primary",
      type: "button",
      onclick: () => {
        this.createVisible = !this.createVisible;
        this.createPanel.hidden = !this.createVisible;
      },
    }, `+ ${t("データセットを作成")}`);
    replace(root,
      h("p", { class: "note" }, t("推論だけ試す場合は公式プリセットを使えるため、データ作成は不要です。")),
      panel(t("データセット一覧"), t("カスタムモデルの学習・評価に使うデータセット（公式プリセットだけ使う場合は不要です）"),
        h("div", { class: "row", style: "align-items:center;margin-bottom:12px" },
          this.toggleButton,
          h("button", { type: "button", class: "small", onclick: () => ctx.refresh() }, t("再読込")),
        ),
        this.list),
      this.createPanel,
    );
    this.refresh(ctx);
  },

  unmount() {
    this.root = null;
    this.list = null;
    this.createPanel = null;
    this.sampleButton = null;
    // Keep sampleBusy: an in-flight upload must stay locked after leaving and coming back.
  },

  refresh(ctx) {
    if (!this.root || !this.list) return;
    const rows = (ctx.store.datasets || []).map((d) => h("tr", { class: "clickable", onclick: () => this.openDrawer(ctx, d.name) },
      h("td", {}, h("strong", {}, d.name)),
      h("td", {}, badge(d.layout)),
      h("td", {}, d.source),
      h("td", {}, badge(d.status)),
      h("td", {}, d.splits.map((s) => h("div", {}, h("code", {}, splitLabel(s.split)), " ", countsText(s.counts)))),
      h("td", { class: "note" }, fmtTime(d.created_at)),
    ));
    replace(this.list, rows.length
      ? h("table", {},
        h("thead", {}, h("tr", {},
          h("th", {}, t("名前")),
          h("th", {}, t("構造")),
          h("th", {}, t("作成元")),
          h("th", {}, t("状態")),
          h("th", {}, t("split / 件数")),
          h("th", {}, t("作成日時")),
        )),
        h("tbody", {}, rows))
      : h("p", { class: "empty" }, t("データセットがありません。上のボタンから作成してください。")));
  },

  buildCreate(ctx) {
    const synthetic = h("form", { onsubmit: (e) => this.submitSynthetic(ctx, e) },
      h("div", { class: "row" },
        h("label", { class: "field" }, t("データセット名"), h("input", { name: "name", required: true, placeholder: "syn-001" })),
        h("label", { class: "field" }, t("タスク数"), h("input", { name: "num_tasks", type: "number", min: 1, value: 24 })),
        h("label", { class: "field" }, "seed", h("input", { name: "seed", type: "number", value: 42 })),
      ),
      h("div", { class: "row" },
        h("label", { class: "field" }, t("検証比率"), h("input", { name: "val_ratio", type: "number", step: "0.05", min: 0.05, max: 0.95, value: 0.25 })),
        h("label", { class: "field" }, t("分割キー"), h("select", { name: "group_key" }, h("option", {}, "task_id"), h("option", {}, "repo"))),
      ),
      h("label", { class: "field" }, t("除外タスクID（カンマ区切り・任意）"), h("input", { name: "exclude", placeholder: "task-0001,task-0002" })),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("合成データを生成"))),
    );

    const upload = h("form", { onsubmit: (e) => this.submitTraces(ctx, e) },
      h("div", { class: "row" },
        h("label", { class: "field" }, t("データセット名"), h("input", { name: "name", required: true, placeholder: "traces-001" })),
        h("label", { class: "field" }, t("検証比率"), h("input", { name: "val_ratio", type: "number", step: "0.05", min: 0.05, max: 0.95, value: 0.25 })),
        h("label", { class: "field" }, t("分割キー"), h("select", { name: "group_key" }, h("option", {}, "task_id"), h("option", {}, "repo"))),
      ),
      h("p", { class: "note" }, t("サンプルトレース（Python / TypeScript / Rust 各 3 件）をダウンロードし、そのままアップロードして抽出まで試せます。")),
      h("div", { class: "row", style: "align-items:center;margin-bottom:8px" },
        h("a", { href: "/ui/api/datasets/sample-traces", download: "commandkev_sample_traces.jsonl" }, t("サンプル JSONL をダウンロード")),
        this.sampleButton = h("button", { type: "button", class: "small", onclick: () => this.trySample(ctx) }, t("サンプルデータで今すぐ試す")),
      ),
      h("label", { class: "field" }, t("トレース JSONL（AgentTraceRecord）"), fileField(h("input", { name: "file", type: "file", accept: ".jsonl,.ndjson,application/x-ndjson", required: true }))),
      h("label", { class: "field" }, t("除外タスクID（カンマ区切り・任意）"), h("input", { name: "exclude" })),
      h("details", { class: "disclosure" },
        h("summary", {}, t("AgentTraceRecord の最小例")),
        h("div", { class: "disclosure-body" }, codeBox(t("サンプル JSON"), SAMPLE_TRACE_JSON)),
      ),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("アップロードして抽出"))),
    );

    const corpus = h("form", { onsubmit: (e) => this.submitCorpus(ctx, e) },
      h("div", { class: "row" },
        h("label", { class: "field" }, t("データセット名"), h("input", { name: "name", required: true, placeholder: "swe-001" })),
        h("label", { class: "field" }, t("HF データセット ID"), h("input", { name: "dataset_id", value: "SWE-bench/SWE-smith-trajectories" })),
      ),
      h("div", { class: "row" },
        h("label", { class: "field" }, t("resolved 件数"), h("input", { name: "resolved", type: "number", min: 0, value: 50 })),
        h("label", { class: "field" }, t("unresolved 件数"), h("input", { name: "unresolved", type: "number", min: 0, value: 50 })),
        h("label", { class: "field" }, "seed", h("input", { name: "seed", type: "number", value: 42 })),
      ),
      h("label", { class: "field" }, t("ホールドアウトリポジトリ（カンマ区切り・任意）"), h("input", { name: "holdout" })),
      h("label", { class: "field" }, t("除外タスクID（カンマ区切り・任意）"), h("input", { name: "exclude" })),
      h("p", { class: "note" }, t("git replay（ローカルリポジトリの再生・テスト実行）は安全のため CLI 専用です: kev corpus build --replay-repo ...")),
      h("div", {}, h("button", { class: "primary", type: "submit" }, t("コーパスを構築"))),
    );

    replace(this.createPanel,
      h("div", { class: "panel-header" }, h("div", {}, h("h2", {}, t("データセットを作成")))),
      makeTabs([
        [t("合成データ"), synthetic],
        [t("トレースをアップロード"), upload],
        [t("公開 SWE コーパス"), corpus],
      ]),
    );
    this.syncSampleButton();
  },

  syncSampleButton() {
    if (!this.sampleButton) return;
    this.sampleButton.disabled = this.sampleBusy;
    this.sampleButton.textContent = this.sampleBusy
      ? t("サンプルを準備中…")
      : t("サンプルデータで今すぐ試す");
  },

  excludeList(v) {
    return (v || "").split(",").map((s) => s.trim()).filter(Boolean);
  },

  async submitSynthetic(ctx, e) {
    e.preventDefault();
    await submitOnce(e, async () => {
      const f = new FormData(e.target);
      const job = await guarded(() => api("POST", "/datasets/synthetic", {
        name: f.get("name"), num_tasks: Number(f.get("num_tasks")), seed: Number(f.get("seed")),
        val_ratio: Number(f.get("val_ratio")), group_key: f.get("group_key"),
        exclude_task_ids: this.excludeList(f.get("exclude")),
      }), t("合成データの生成を開始しました"));
      if (job) { this.createVisible = false; if (this.createPanel) this.createPanel.hidden = true; await ctx.refresh(); }
    });
  },

  async submitTraces(ctx, e) {
    e.preventDefault();
    await submitOnce(e, async () => {
      const f = new FormData(e.target);
      const file = f.get("file");
      const q = new URLSearchParams({ val_ratio: f.get("val_ratio"), group_key: f.get("group_key"), exclude_task_ids: f.get("exclude") || "" });
      const job = await guarded(() => api("POST", `/datasets/${encodeURIComponent(f.get("name"))}/traces?${q}`, file, {
        headers: { "content-type": "application/x-ndjson" },
      }), t("アップロードしました。抽出ジョブを開始します"));
      if (job) { this.createVisible = false; if (this.createPanel) this.createPanel.hidden = true; await ctx.refresh(); }
    });
  },

  sampleName(ctx) {
    const used = new Set((ctx.store.datasets || []).map((d) => d.name));
    for (let i = 1; i < 1000; i += 1) {
      const name = `sample-${String(i).padStart(3, "0")}`;
      if (!used.has(name)) return name;
    }
    return `sample-${Date.now()}`;
  },

  async trySample(ctx) {
    if (this.sampleBusy) return;
    this.sampleBusy = true;
    this.syncSampleButton();
    try {
      const text = await guarded(() => api("GET", "/datasets/sample-traces", undefined, { raw: true }));
      if (!text) return;
      const name = this.sampleName(ctx);
      const q = new URLSearchParams({ val_ratio: "0.25", group_key: "task_id", exclude_task_ids: "" });
      const job = await guarded(() => api("POST", `/datasets/${encodeURIComponent(name)}/traces?${q}`, text, {
        headers: { "content-type": "application/x-ndjson" },
      }), t("サンプルデータをアップロードしました。抽出ジョブを開始します"));
      if (job) {
        this.createVisible = false;
        if (this.createPanel) this.createPanel.hidden = true;
        if (this.root) await ctx.refresh();
      }
    } finally {
      this.sampleBusy = false;
      this.syncSampleButton();
    }
  },

  async submitCorpus(ctx, e) {
    e.preventDefault();
    await submitOnce(e, async () => {
      const f = new FormData(e.target);
      const job = await guarded(() => api("POST", "/datasets/corpus", {
        name: f.get("name"), dataset_id: f.get("dataset_id"), resolved: Number(f.get("resolved")),
        unresolved: Number(f.get("unresolved")), seed: Number(f.get("seed")),
        holdout_repos: this.excludeList(f.get("holdout")), exclude_task_ids: this.excludeList(f.get("exclude")),
      }), t("コーパス構築を開始しました"));
      if (job) { this.createVisible = false; if (this.createPanel) this.createPanel.hidden = true; await ctx.refresh(); }
    });
  },

  async openDrawer(ctx, name) {
    const d = await guarded(() => api("GET", `/datasets/${encodeURIComponent(name)}`));
    if (!d || !this.root) return;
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
    const body = [
      kvList({ 構造: d.layout, 作成元: d.source, 状態: d.status, 作成日時: fmtTime(d.created_at), ...(d.all_counts || {}) }),
      h("h3", {}, t("パラメータ")), h("pre", {}, JSON.stringify(d.manifest.params ?? {}, null, 2)),
      d.holdout_repos ? [h("h3", {}, t("ホールドアウトリポジトリ")), h("pre", {}, JSON.stringify(d.holdout_repos))] : null,
      d.manifest.job_id
        ? h("p", { class: "note" }, t("作成ジョブ: "), h("a", { href: `#jobs?id=${encodeURIComponent(d.manifest.job_id)}` }, d.manifest.job_id))
        : null,
      h("h3", {}, t("プレビュー")),
      h("div", { class: "row" }, h("label", { class: "field" }, "split", splitSel), h("label", { class: "field" }, t("ファイル"), fileSel), h("button", { type: "button", onclick: doPreview }, t("プレビュー"))),
      out,
    ];
    const footer = [
      h("button", {
        class: "primary",
        type: "button",
        onclick: () => { ctx.go(`#train?dataset=${encodeURIComponent(name)}`); },
      }, t("このデータで学習")),
      h("button", { class: "danger", type: "button", onclick: () => this.remove(ctx, name) }, t("削除")),
    ];
    openDrawer({ title: t("データセット: {name}", { name }), badges: [badge(d.status)], body, footer });
    if (d.splits.length) doPreview();
  },

  async remove(ctx, name) {
    if (!(await confirmDialog(t("データセット「{name}」を削除しますか？", { name }), { okLabel: t("削除"), danger: true }))) return;
    if (!this.root) return;
    const ok = await guarded(() => api("DELETE", `/datasets/${encodeURIComponent(name)}`), t("削除しました"));
    if (!this.root) return;
    if (ok) { ctx.closeDrawer(); await ctx.refresh(); }
  },
};

// ---------------------------------------------------------------------------
// Train
// ---------------------------------------------------------------------------

export const TrainView = {
  watching: null,

  mount(root, params, ctx) {
    this.root = root;
    this.dsSig = this.presetSig = this.splitSig = null;
    this.initialDataset = params.get("dataset");
    this.presetShown = false;
    this.dsSel = h("select", { name: "dataset", required: true });
    this.splitSel = h("select", { name: "split" });
    this.presetSel = h("select", { name: "preset", required: true });
    this.presetInfo = h("pre", { style: "max-height:320px" });
    this.presetWarn = h("div");
    this.dsSel.addEventListener("change", () => this.fillSplits());
    this.presetSel.addEventListener("change", () => this.showPreset());
    this.progress = h("div");

    this.form = h("form", { onsubmit: (e) => this.submit(ctx, e) },
      h("div", { class: "row" },
        h("label", { class: "field" }, t("モデル名（出力先）"), h("input", { name: "model_name", required: true, placeholder: "kev-qwen3-0.6b-001" })),
        h("label", { class: "field" }, t("対象データセット"), this.dsSel),
        h("label", { class: "field" }, "split", this.splitSel),
      ),
      h("label", { class: "field" }, t("学習テンプレート（YAML）"), this.presetSel),
      this.presetWarn,
      h("div", { class: "row", style: "align-items:center;margin:6px 0 4px" },
        h("label", { class: "inline" }, h("input", { type: "checkbox", name: "calibrate_after", checked: true }), t("較正")),
        h("label", { class: "inline" }, h("input", { type: "checkbox", name: "eval_after", checked: true }), t("評価")),
        h("label", { class: "field", style: "flex:0 1 140px" }, t("評価 split"), h("select", { name: "eval_split" }, h("option", {}, "val"), h("option", {}, "test"))),
        h("label", { class: "field", style: "flex:0 1 140px" }, t("トークン予算"), h("input", { name: "budget", type: "number", min: 1, value: 500 })),
      ),
      h("details", { class: "disclosure" },
        h("summary", {}, t("詳細設定（ハイパラ上書き）")),
        h("div", { class: "disclosure-body" },
          h("div", { class: "row" },
            h("label", { class: "field" }, "epochs", h("input", { name: "epochs", type: "number", min: 1, placeholder: t("テンプレート") })),
            h("label", { class: "field" }, "learning_rate", h("input", { name: "learning_rate", type: "number", step: "any", min: 0, placeholder: t("テンプレート") })),
            h("label", { class: "field" }, "micro_batch_size", h("input", { name: "micro_batch_size", type: "number", min: 1, placeholder: t("テンプレート") })),
            h("label", { class: "field" }, "backend", h("select", { name: "backend" }, h("option", { value: "" }, t("(テンプレート)")), h("option", {}, "auto"), h("option", {}, "mlx"), h("option", {}, "torch"))),
            h("label", { class: "field" }, "seed", h("input", { name: "seed", type: "number", placeholder: t("テンプレート") })),
          ),
        ),
      ),
      h("details", { class: "disclosure" },
        h("summary", {}, t("学習テンプレートの YAML 内容を確認")),
        h("div", { class: "disclosure-body" }, this.presetInfo),
      ),
      h("div", { style: "margin-top:16px" }, h("button", { class: "primary", type: "submit" }, t("学習を開始"))),
      h("p", { class: "note" }, t("学習・較正・評価・ベンチは GPU 競合を避けるため 1 件ずつ順番に実行されます（ジョブタブで確認・キャンセルできます）。")),
    );

    replace(root,
      panel(t("学習ジョブを作成"), t("基本項目を選ぶだけで 学習 → 較正 → 評価 を一括実行します。"), this.form),
      panel(t("進捗"), null, this.progress),
    );
    this.storeDatasets = ctx.store.datasets || [];
    this.storePresets = ctx.store.presets || [];
    this.fillOptions();
    this.renderProgress(ctx);
  },

  unmount() {
    this.root = null;
    this.progress = null;
    this.progressToken = (this.progressToken || 0) + 1;
    this.dsSig = this.presetSig = this.splitSig = null;
  },

  syncSelect(sel, sigField, options, selected) {
    const sig = options.map((o) => `${o.value}\u0001${o.label}`).join("\u0002");
    if (this[sigField] === sig) {
      if (selected != null && sel.value !== selected && options.some((o) => o.value === selected)) {
        sel.value = selected;
      }
      return;
    }
    this[sigField] = sig;
    const focused = document.activeElement === sel;
    const chosen = selected != null && options.some((o) => o.value === selected)
      ? selected
      : sel.value;
    replace(sel, options.map((o) => h("option", { value: o.value, selected: o.value === chosen }, o.label)));
    if (focused) sel.focus();
  },

  refresh(ctx) {
    if (!this.root) return;
    this.storeDatasets = ctx.store.datasets || [];
    this.storePresets = ctx.store.presets || [];
    this.fillOptions();
    this.renderProgress(ctx);
  },

  fillOptions() {
    const datasets = (this.storeDatasets || []).filter((d) => d.status === "ready" && d.splits.length);
    const wanted = this.initialDataset;
    let curDs = this.dsSel.value || wanted;
    if (wanted && datasets.some((d) => d.name === wanted)) {
      curDs = wanted;
      this.initialDataset = null;
    }
    this.syncSelect(this.dsSel, "dsSig", datasets.map((d) => ({ value: d.name, label: d.name })), curDs);
    this.fillSplits();
    const trainPresets = (this.storePresets || []).filter((p) => p.kind === "train");
    const curPreset = this.presetSel.value
      || (trainPresets.find((p) => p.name === "train_default.yaml") ?? trainPresets[0])?.name;
    this.syncSelect(
      this.presetSel,
      "presetSig",
      trainPresets.map((p) => ({
        value: p.name,
        label: `${p.name}${p.backbone_id ? `  (${p.backbone_id})` : ""}`,
      })),
      curPreset,
    );
    if (!this.presetShown && this.presetSel.value) { this.presetShown = true; this.showPreset(); }
  },

  fillSplits() {
    const cur = this.splitSel.value;
    const d = (this.storeDatasets || []).find((x) => x.name === this.dsSel.value);
    this.syncSelect(
      this.splitSel,
      "splitSig",
      (d?.splits || []).map((s) => ({
        value: s.split,
        label: `${splitLabel(s.split)}  [${countsText(s.counts)}]`,
      })),
      cur,
    );
  },

  async showPreset() {
    if (!this.presetSel.value) { this.presetInfo.textContent = t("学習用テンプレートがありません"); return; }
    const meta = (this.storePresets || []).find((p) => p.name === this.presetSel.value);
    replace(this.presetWarn, meta?.backbone_id && !meta.backbone_id.startsWith("dummy")
      ? h("p", { class: "warnbox" }, t("このテンプレートは {backbone} を使用します。初回はバックボーンのダウンロードと特徴抽出に時間がかかります（進捗はジョブのログで確認できます）。", { backbone: meta.backbone_id }))
      : null);
    const p = await guarded(() => api("GET", `/presets/${encodeURIComponent(this.presetSel.value)}`));
    if (p && this.root) this.presetInfo.textContent = p.yaml;
  },

  async submit(ctx, e) {
    e.preventDefault();
    const body = (() => {
      const f = new FormData(this.form);
      const overrides = {};
      for (const k of ["epochs", "micro_batch_size", "seed"]) if (f.get(k)) overrides[k] = Number(f.get(k));
      if (f.get("learning_rate")) overrides.learning_rate = Number(f.get("learning_rate"));
      if (f.get("backend")) overrides.backend = f.get("backend");
      return {
        model_name: f.get("model_name"), dataset: f.get("dataset"), split: f.get("split") || ".", preset: f.get("preset"),
        overrides, calibrate_after: f.get("calibrate_after") === "on", eval_after: f.get("eval_after") === "on",
        eval_split: f.get("eval_split"), budget: Number(f.get("budget")),
      };
    })();
    await submitOnce(e, async () => {
      const job = await guarded(() => api("POST", "/train", body), t("学習ジョブを開始しました"));
      if (job) {
        this.watching = { jobId: job.id, model: body.model_name };
        await ctx.refresh();
      }
    });
  },

  async renderProgress(ctx) {
    if (!this.root || !this.progress) return;
    const token = (this.progressToken = (this.progressToken || 0) + 1);
    const jobs = ctx.store.jobs || [];
    if (!this.watching) {
      const running = jobs.find((j) => j.kind === "train" && (j.state === "running" || j.state === "queued"));
      if (running) this.watching = { jobId: running.id, model: running.target?.model };
    }
    if (!this.watching) {
      replace(this.progress, h("div", { class: "empty" }, t("実行中の学習ジョブはありません")));
      return;
    }
    const job = jobs.find((j) => j.id === this.watching.jobId);
    if (!job) {
      replace(this.progress, h("div", { class: "empty" }, t("実行中の学習ジョブはありません")));
      return;
    }
    const modelId = this.watching.model;
    const model = modelId
      ? await api("GET", "/models/" + String(modelId).split("/").map(encodeURIComponent).join("/")).catch(() => null)
      : null;
    if (!this.root || token !== this.progressToken) return;
    replace(this.progress,
      h("div", { class: "row", style: "align-items:center;margin-bottom:10px" },
        h("strong", {}, job.title ?? job.id), badge(job.state), stepsView(job),
        h("span", { class: "note" }, t("経過 {d}", { d: fmtDuration(job.started_at, job.finished_at) })),
        h("a", { href: `#jobs?id=${encodeURIComponent(job.id)}` }, t("ログを見る")),
        (job.state === "running" || job.state === "queued")
          ? h("button", { class: "danger small", type: "button", onclick: () => this.cancel(ctx, job.id) }, t("キャンセル"))
          : null,
        job.state === "succeeded" && modelId
          ? h("a", { href: `#models?id=${encodeURIComponent(modelId)}` }, t("モデルを開く"))
          : null,
      ),
      job.error ? h("p", { class: "warnbox" }, job.error) : null,
      model ? lossChart(model.train_log || []) : null,
      model?.eval ? [h("h3", {}, t("評価結果")), metricsTable(model.eval, ["command", "backend_name"])] : null,
    );
  },

  async cancel(ctx, id) {
    if (!(await confirmDialog(t("このジョブをキャンセルしますか？"), { danger: true }))) return;
    await guarded(() => api("POST", `/jobs/${encodeURIComponent(id)}/cancel`), t("キャンセルを要求しました"));
    await ctx.refresh();
  },
};

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

function jobStepRows(job) {
  return (job.steps || []).map((s) => h("tr", {},
    h("td", {}, s.name),
    h("td", {}, badge(s.state)),
    h("td", {}, h("code", {}, `kev ${(s.argv || []).join(" ")}`))));
}

export const JobsView = {
  pendingId: null,
  openFor: null,
  stream: "stdout",
  drawerKey: null,
  drawerToken: 0,
  logToken: 0,
  logEl: null,
  stepsBody: null,

  mount(root, params, ctx) {
    this.root = root;
    this.pendingId = params.get("id");
    this.list = h("div");
    replace(root,
      panel(t("ジョブ一覧"), t("実行中・最近のバックグラウンド処理"),
        h("div", { class: "row", style: "align-items:center;margin-bottom:12px" },
          h("button", { type: "button", class: "small", onclick: () => ctx.refresh() }, t("再読込")),
        ),
        this.list),
    );
    this.refresh(ctx);
  },

  unmount() {
    this.root = null;
    this.list = null;
    this.pendingId = null;
    this.openFor = null;
    this.drawerKey = null;
    this.logEl = null;
    this.stepsBody = null;
    this.drawerToken += 1;
    this.logToken += 1;
  },

  refresh(ctx) {
    if (!this.root || !this.list) return;
    const jobs = ctx.store.jobs || [];
    const rows = jobs.map((j) => h("tr", { class: "clickable", onclick: () => this.openDrawer(ctx, j.id) },
      h("td", {}, badge(j.state)),
      h("td", {}, j.title ?? j.id, h("div", { class: "note" }, j.id)),
      h("td", {}, j.kind),
      h("td", {}, stepsView(j)),
      h("td", { class: "note" }, fmtTime(j.created_at)),
      h("td", { class: "num" }, fmtDuration(j.started_at, j.finished_at)),
    ));
    replace(this.list, rows.length
      ? h("table", {},
        h("thead", {}, h("tr", {},
          h("th", {}, t("状態")),
          h("th", {}, t("ジョブ")),
          h("th", {}, t("種別")),
          h("th", {}, t("ステップ")),
          h("th", {}, t("作成")),
          h("th", {}, t("経過")),
        )),
        h("tbody", {}, rows))
      : h("p", { class: "empty" }, t("ジョブはまだありません")));

    if (this.pendingId) {
      const id = this.pendingId;
      if (jobs.some((j) => j.id === id)) {
        this.pendingId = null;
        this.openDrawer(ctx, id, this.stream);
        return;
      }
    }

    if (this.openFor) {
      const job = jobs.find((j) => j.id === this.openFor);
      const drawerRoot = document.getElementById("drawer-root");
      if (!job || !drawerRoot || !drawerRoot.firstChild) {
        this.openFor = null;
        this.drawerKey = null;
        this.logEl = null;
        this.stepsBody = null;
      } else {
        const active = job.state === "running" || job.state === "queued";
        const key = `${job.id}|${job.state}|${this.stream}`;
        if (key !== this.drawerKey) {
          this.openDrawer(ctx, job.id, this.stream);
        } else if (active) {
          this.updateSteps(job);
          this.updateLog(ctx, job.id, this.stream);
        }
      }
    }
  },

  updateSteps(job) {
    if (!this.stepsBody || !this.stepsBody.isConnected) return;
    replace(this.stepsBody, ...jobStepRows(job));
  },

  async updateLog(ctx, id, stream) {
    if (!this.root || this.openFor !== id || !this.logEl || !this.logEl.isConnected) return;
    const token = this.logToken + 1;
    this.logToken = token;
    const text = await api("GET", `/jobs/${encodeURIComponent(id)}/log?stream=${stream}&tail=200000`, undefined, { raw: true }).catch((e) => e.message);
    if (!this.root || token !== this.logToken || this.openFor !== id || !this.logEl || !this.logEl.isConnected) {
      return;
    }
    const el = this.logEl;
    const next = text || t("(空)");
    if (el.textContent === next) return;
    const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 8;
    const prevTop = el.scrollTop;
    el.textContent = next;
    if (atBottom) el.scrollTop = el.scrollHeight;
    else el.scrollTop = prevTop;
  },

  async openDrawer(ctx, id, stream = "stdout") {
    if (!this.root) return;
    const job = (ctx.store.jobs || []).find((j) => j.id === id);
    if (!job) return;
    this.openFor = id;
    this.stream = stream;
    this.drawerKey = `${job.id}|${job.state}|${stream}`;
    this.drawerToken += 1;
    this.logToken += 1;
    const token = this.drawerToken;
    const logToken = this.logToken;
    const logEl = h("pre", { class: "log" }, t("読み込み中…"));
    const stepsBody = h("tbody", {}, jobStepRows(job));
    this.logEl = logEl;
    this.stepsBody = stepsBody;
    const tabs = h("div", { class: "tabs" }, ["stdout", "stderr"].map((s) =>
      h("button", {
        type: "button",
        class: stream === s ? "active" : "",
        onclick: () => this.openDrawer(ctx, id, s),
      }, s)));
    const body = [
      kvList({
        [t("ジョブ ID")]: job.id, 種別: job.kind, 作成: fmtTime(job.created_at),
        開始: fmtTime(job.started_at), 終了: fmtTime(job.finished_at),
        exit_code: job.exit_code, 対象: job.target,
      }),
      job.error ? h("p", { class: "warnbox" }, job.error) : null,
      h("h3", {}, t("ステップ")),
      h("table", {}, stepsBody),
      h("h3", {}, t("ログ（末尾）")),
      tabs,
      logEl,
    ];
    const footer = [
      h("button", { type: "button", class: "small", onclick: async () => copyText(logEl.textContent || "") }, t("ログをコピー")),
      (job.state === "running" || job.state === "queued")
        ? h("button", { class: "danger", type: "button", onclick: () => this.cancel(ctx, job.id) }, t("キャンセル"))
        : null,
    ].filter(Boolean);
    openDrawer({
      title: t("ジョブ: {title}", { title: job.title ?? job.id }),
      badges: [badge(job.state)],
      body,
      footer,
      onClose: () => {
        if (this.openFor === id) {
          this.openFor = null;
          this.drawerKey = null;
          this.logEl = null;
          this.stepsBody = null;
        }
      },
    });
    const text = await api("GET", `/jobs/${encodeURIComponent(job.id)}/log?stream=${stream}&tail=200000`, undefined, { raw: true }).catch((e) => e.message);
    if (!this.root || token !== this.drawerToken || logToken !== this.logToken || this.openFor !== id || !logEl.isConnected) return;
    logEl.textContent = text || t("(空)");
    logEl.scrollTop = logEl.scrollHeight;
  },

  async cancel(ctx, id) {
    if (!(await confirmDialog(t("このジョブをキャンセルしますか？"), { danger: true }))) return;
    if (!this.root) return;
    await guarded(() => api("POST", `/jobs/${encodeURIComponent(id)}/cancel`), t("キャンセルを要求しました"));
    if (!this.root) return;
    await ctx.refresh();
  },
};
