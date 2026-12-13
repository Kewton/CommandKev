#!/usr/bin/env python3
"""Regenerate the screenshots of the GUI tutorial (docs/tutorial/assets/{ja,en}/*.png).

Drives a running `kev gui` with Playwright (system Google Chrome, no browser download) through
the tutorial scenario: synthetic data -> training (dummy backbone) -> evaluation / bench ->
import -> inference with the `qwen3-0.6b` preset -> API.

Run it once per language, each time against a fresh, empty workspace:

    uv run kev gui --workspace /path/to/tutorial-ja/workspace --port 8090 &
    uv run --with playwright --with pillow python scripts/capture_gui_tutorial.py \\
        --base-url http://127.0.0.1:8090 --workspace /path/to/tutorial-ja/workspace \\
        --lang ja --out docs/tutorial/assets/ja

Requirements: `./artifacts/presets` or `kev pull qwen3-0.6b` (for the inference part), and
Google Chrome. Absolute paths shown by the GUI (job command lines, logs) are rewritten to
`~/CommandKev/...` in the DOM before each screenshot, and every screenshot is checked so that
no home directory / user name leaks into the images. PNGs are quantized to stay small.
"""

from __future__ import annotations

import argparse
import getpass
import io
import time
from pathlib import Path
from typing import Any

from PIL import Image
from playwright.sync_api import Locator, Page, sync_playwright

VIEWPORT = {"width": 1280, "height": 860}
MAX_PNG_BYTES = 200_000
DATASET = "tutorial-syn"
MODEL = "tutorial-dummy"
IMPORTED = "colab-demo"
PRESET_MODEL = "preset:commandkev-multilang-v0.1/qwen3-0.6b"

# Rewrites text nodes / form values (and keeps doing so for nodes the GUI re-renders).
MASK_SCRIPT = """
(rules) => {
  const apply = (s) => { for (const [a, b] of rules) s = s.split(a).join(b); return s; };
  const fix = (root) => {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const v = apply(n.nodeValue); if (v !== n.nodeValue) n.nodeValue = v;
    }
    for (const el of root.querySelectorAll ? root.querySelectorAll("input,textarea") : []) {
      if (el.type !== "file") { const v = apply(el.value); if (v !== el.value) el.value = v; }
    }
  };
  fix(document.body);
  if (!window.__kevMask) {
    window.__kevMask = new MutationObserver((muts) => {
      for (const m of muts) {
        if (m.type === "characterData") { const v = apply(m.target.nodeValue); if (v !== m.target.nodeValue) m.target.nodeValue = v; }
        for (const n of m.addedNodes) fix(n.nodeType === 1 ? n : n.parentNode || document.body);
      }
    });
    window.__kevMask.observe(document.body, { childList: true, subtree: true, characterData: true });
  }
}
"""


class Capture:
    def __init__(self, page: Page, args: argparse.Namespace) -> None:
        self.page = page
        self.base = args.base_url.rstrip("/")
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.lang = args.lang
        ws = Path(args.workspace).resolve()
        repo = Path(__file__).resolve().parents[1]
        home = Path.home()
        # Longest prefixes first.
        self.rules = [
            [str(ws), "~/CommandKev/workspace"],
            [str(repo), "~/CommandKev"],
            [str(home), "~"],
        ]
        self.forbidden = [str(home), f"/{getpass.getuser()}/", getpass.getuser()]
        self.ws = ws
        self.shots: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    def t(self, ja: str, en: str) -> str:
        return ja if self.lang == "ja" else en

    def api(self, path: str) -> Any:
        return self.page.request.get(f"{self.base}/ui/api{path}").json()

    def wait_jobs(self, timeout: float = 900) -> None:
        deadline = time.monotonic() + timeout
        time.sleep(1.0)
        while time.monotonic() < deadline:
            jobs = self.api("/jobs")
            if not any(j["state"] in ("queued", "running") for j in jobs):
                failed = [j for j in jobs if j["state"] == "failed"]
                if failed:
                    raise RuntimeError(
                        f"job failed: {failed[-1]['title']}: {failed[-1].get('error')}"
                    )
                time.sleep(3.0)  # let the GUI poll (2.5 s) pick up the final state
                return
            time.sleep(1.0)
        raise TimeoutError("jobs did not finish in time")

    def wait_serving(self, model_id: str, timeout: float = 600) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            s = self.api("/serving")
            if not s.get("switching") and s.get("model_id") == model_id:
                time.sleep(3.0)
                return
            if (s.get("switch") or {}).get("status") == "error":
                raise RuntimeError(f"switch failed: {s['switch'].get('error')}")
            time.sleep(1.0)
        raise TimeoutError(f"serving model did not become {model_id}")

    def goto(self, hash_: str) -> None:
        self.page.goto(f"{self.base}/ui/#{hash_}")
        self.page.wait_for_load_state("networkidle")
        self.page.wait_for_timeout(600)

    def clear_toast(self) -> None:
        """Drop transient toasts, but stop on error toasts so a failure is not hidden."""
        errors = self.page.evaluate(
            "() => [...document.querySelectorAll('#toast .toast-item.err')]"
            ".map((el) => el.textContent.trim())"
        )
        if errors:
            raise RuntimeError("error toast visible: " + " / ".join(errors))
        self.page.evaluate(
            "() => { const t = document.getElementById('toast'); if (t) t.replaceChildren(); }"
        )

    def panel(self, heading: str) -> Locator:
        return self.page.locator(
            "section.panel", has=self.page.locator("h2", has_text=heading)
        ).first

    def shot(self, name: str, target: Locator | None = None, until: Locator | None = None) -> None:
        """Screenshot the viewport, or `target` (optionally cut after the bottom of `until`)."""
        self.page.add_style_tag(content="header{position:static !important}")
        self.page.evaluate(MASK_SCRIPT, self.rules)
        self.page.wait_for_timeout(250)
        text = self.page.evaluate(
            "() => document.body.innerText + [...document.querySelectorAll('input,textarea')]"
            ".map(e => e.value).join(' ')"
        )
        leaks = [f for f in self.forbidden if f and f in text]
        if leaks:
            raise RuntimeError(f"{name}: personal path visible on the page: {leaks}")
        if target is None:
            png = self.page.screenshot(animations="disabled")
        else:
            box = doc_rect(target)
            bottom = box["y"] + box["height"]
            if until is not None:
                ub = doc_rect(until)
                bottom = min(bottom, ub["y"] + ub["height"] + 16)
            pad = 8
            clip = {
                "x": max(0, box["x"] - pad),
                "y": max(0, box["y"] - pad),
                "width": box["width"] + 2 * pad,
                "height": bottom - box["y"] + 2 * pad,
            }
            png = self.page.screenshot(full_page=True, clip=clip, animations="disabled")
        path = self.out / f"{name}.png"
        path.write_bytes(optimize_png(png))
        size = path.stat().st_size
        self.shots.append({"file": path.name, "bytes": size})
        print(f"  {path.name:40s} {size / 1024:7.1f} KB")

    # ------------------------------------------------------------------ scenario
    def run(self) -> None:
        p = self.page
        p.add_init_script(f"localStorage.setItem('commandkev.gui.lang', '{self.lang}')")

        # 1. Home (default screen)
        self.goto("home")
        self.shot("01-start")

        # 2. Data
        self.goto("data")
        self.page.get_by_role(
            "button", name=f"+ {self.t('データセットを作成', 'Create dataset')}"
        ).click()
        create = self.panel(self.t("データセットを作成", "Create dataset"))
        create.locator("input[name=name]").fill(DATASET)
        self.shot("02-data-synthetic-form", create)
        create.get_by_role(
            "button", name=self.t("合成データを生成", "Generate synthetic data")
        ).click()
        self.wait_jobs()
        self.goto("data")
        p.locator("tr.clickable", has_text=DATASET).click()
        p.locator(".drawer").wait_for()
        p.wait_for_timeout(1000)
        self.shot("03-data-detail", p.locator(".drawer"))
        p.keyboard.press("Escape")
        self.page.get_by_role(
            "button", name=f"+ {self.t('データセットを作成', 'Create dataset')}"
        ).click()
        create = self.panel(self.t("データセットを作成", "Create dataset"))
        create.get_by_role("button", name=self.t("公開 SWE コーパス", "Public SWE corpus")).click()
        self.shot("04-data-corpus-form", create)

        # 3. Train (dummy backbone: seconds on CPU)
        self.goto(f"train?dataset={DATASET}")
        form = self.panel(self.t("学習ジョブを作成", "New training job"))
        form.locator("select[name=preset]").select_option("preset_qwen3_0.6b.yaml")
        p.wait_for_timeout(800)
        self.shot("05-train-preset-qwen", form)
        form.locator("select[name=preset]").select_option("train_default.yaml")
        form.locator("input[name=model_name]").fill(MODEL)
        form.locator(
            "details",
            has_text=self.t("詳細設定（ハイパラ上書き）", "Advanced overrides (hyperparameters)"),
        ).locator("summary").click()
        form.locator("input[name=epochs]").fill("3")
        p.wait_for_timeout(500)
        self.shot("06-train-form")
        form.get_by_role("button", name=self.t("学習を開始", "Start training")).click()
        self.wait_jobs()
        self.goto("train")
        self.shot("07-train-progress", self.panel(self.t("進捗", "Progress")))

        # 4. Jobs (details open in the right-hand drawer)
        self.goto("jobs")
        p.locator("tr.clickable", has_text=MODEL).first.click()
        p.locator(".drawer").wait_for()
        p.wait_for_timeout(1500)
        self.shot("08-jobs-detail", p.locator(".drawer"))

        # 5. Models: bench inside the details drawer
        self.goto(f"models?id={MODEL}")
        p.locator(".drawer").wait_for()
        p.wait_for_timeout(1000)
        drawer = p.locator(".drawer")
        drawer.get_by_role("button", name=self.t("ベンチ", "Bench"), exact=True).click()
        self.wait_jobs()
        self.goto(f"models?id={MODEL}")
        p.locator(".drawer").wait_for()
        p.wait_for_timeout(1200)
        drawer = p.locator(".drawer")
        bench_btn = drawer.get_by_role("button", name=self.t("ベンチ", "Bench"), exact=True)
        self.shot("09-model-detail", drawer, until=bench_btn)

        # 6. Import modal (files of the model trained above stand in for Colab outputs)
        p.keyboard.press("Escape")
        self.page.get_by_role(
            "button",
            name=f"+ {self.t('Colab 等からモデルを取り込む', 'Import weights (Colab etc.)')}",
        ).click()
        imp = p.locator(".modal")
        imp.wait_for()
        src = self.ws / "models" / MODEL
        names = [
            "model.safetensors",
            "model.head_meta.json",
            "train_log.jsonl",
            "eval.json",
            "calibration.json",
        ]
        for i, fname in enumerate(names):
            imp.locator("input[type=file]").nth(i).set_input_files(str(src / fname))
        imp.locator("input[placeholder='colab-qwen3-0.6b-001']").fill(IMPORTED)
        p.wait_for_timeout(700)
        self.shot("10-import-form", imp)
        imp.get_by_role("button", name=self.t("取り込む", "Import"), exact=True).click()
        p.wait_for_timeout(4000)
        self.goto("models")
        self.shot(
            "11-models-list",
            self.panel(
                self.t(
                    "すべてのモデル（公式プリセット・ローカルモデル）",
                    "All models (official presets & workspace models)",
                )
            ),
        )

        # 7. Switch to the qwen3-0.6b preset from the model drawer
        self.goto("models")
        p.locator("tr.clickable", has_text="qwen3-0.6b").first.click()
        p.locator(".drawer").wait_for()
        p.locator(".drawer").get_by_role("button", name=self.t("使う", "Use"), exact=True).click()
        p.wait_for_selector(".modal")
        self.shot("12-inference-switch-confirm", p.locator(".modal"))
        p.locator(".modal button.primary").click()
        self.wait_serving(PRESET_MODEL)
        self.goto("home")
        p.wait_for_timeout(1200)
        self.shot("13-inference-model", p.locator(".hero-banner"))

        # 8. Playground: run the large pytest scenario
        self.goto("playground")
        play = self.panel(
            self.t(
                "Post-Tool 圧縮 & Guard v2（主軸・推奨）",
                "Post-Tool Compression & Guard v2 (Recommended)",
            )
        )
        play.get_by_role(
            "button",
            name=self.t("大規模 pytest ログ（圧縮を体感）", "Large pytest log (compression)"),
        ).click()
        play.locator(".compare-grid").wait_for()
        p.wait_for_timeout(800)
        self.shot("14-score-spans", play, until=play.locator(".compare-grid"))

        # 9. Pre-Tool Guard (Experimental) + a session event
        play.get_by_role(
            "button",
            name=self.t("Pre-Tool Guard（Experimental）", "Pre-Tool Guard (Experimental)"),
        ).click()
        guard = self.panel(
            self.t("Pre-Tool Guard（Experimental）", "Pre-Tool Guard (Experimental)")
        )
        guard.get_by_role("button", name=self.t("guard を試す", "Run guard")).click()
        guard.locator("table").first.wait_for()
        guard.locator("select[name=event_type]").select_option("failure")
        guard.locator("input[name=event_error]").fill("ZeroDivisionError")
        guard.get_by_role("button", name=self.t("イベント送信", "Send event")).click()
        p.wait_for_timeout(1200)
        self.shot("15-guard-session", guard, until=guard.locator("pre").last)

        # 10. Integrate: endpoint list
        self.goto("integrate")
        self.clear_toast()
        self.shot(
            "16-api-endpoints",
            self.panel(self.t("API エンドポイント一覧", "API endpoints")),
        )

        # 7. Swagger UI (language independent, but captured per folder for simplicity)
        p.goto(f"{self.base}/docs")
        p.wait_for_load_state("networkidle")
        p.wait_for_timeout(1500)
        self.shot("17-swagger")

        total = sum(s["bytes"] for s in self.shots)
        print(f"{len(self.shots)} screenshots, {total / 1024 / 1024:.2f} MB total")


def doc_rect(loc: Locator) -> dict[str, float]:
    """Element rectangle in document coordinates (for full-page clips)."""
    return loc.evaluate(
        "(el) => { const r = el.getBoundingClientRect();"
        " return {x: r.left + scrollX, y: r.top + scrollY, width: r.width, height: r.height}; }"
    )


def optimize_png(data: bytes) -> bytes:
    """Quantize to a 256-color palette (UI screenshots stay crisp) and recompress."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    for colors in (256, 128, 64):
        q = img.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        buf = io.BytesIO()
        q.save(buf, format="PNG", optimize=True)
        if buf.tell() <= MAX_PNG_BYTES:
            break
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8090")
    ap.add_argument("--workspace", required=True, help="workspace dir the GUI was started with")
    ap.add_argument("--lang", choices=["ja", "en"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=not args.headed)
        ctx = browser.new_context(
            viewport=VIEWPORT,
            device_scale_factor=1,
            locale="ja-JP" if args.lang == "ja" else "en-US",
        )
        page = ctx.new_page()
        try:
            Capture(page, args).run()
        finally:
            browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
