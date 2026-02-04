#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _has_non_cjk(s: str) -> bool:
    if not s:
        return False
    for ch in s:
        if ch.isspace():
            continue
        if not _CJK_RE.match(ch):
            return True
    return False


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"invalid JSONL at {path}:{i}: {e}") from e
        if not isinstance(obj, dict):
            continue
        rows.append(obj)
    return rows


def _safe_json_for_script_tag(obj: Any) -> str:
    s = json.dumps(obj, ensure_ascii=False)
    return s.replace("</script>", "<\\/script>")


@dataclass(frozen=True)
class ReportStats:
    disagreements: int
    unique_prefixes: int
    unique_candidates: int
    non_cjk_candidates: int
    by_prefix: List[Tuple[str, int]]
    by_iteration: List[Tuple[int, int]]
    models: List[str]
    empty_norm_by_model: List[Tuple[str, int]]


def _compute_stats(rows: List[Dict[str, Any]]) -> ReportStats:
    disagreements = len(rows)
    prefixes = [str(r.get("prefix", "")) for r in rows]
    candidates = [str(r.get("candidate", "")) for r in rows]

    by_prefix = Counter(p for p in prefixes if p)
    by_iteration = Counter(int(r.get("iteration", 0) or 0) for r in rows)

    model_set = set()
    empty_norm = Counter()
    for r in rows:
        votes = r.get("votes")
        if not isinstance(votes, list):
            continue
        for v in votes:
            if not isinstance(v, dict):
                continue
            m = v.get("model")
            if isinstance(m, str) and m:
                model_set.add(m)
                norm = v.get("norm")
                if isinstance(norm, str) and norm.strip() == "":
                    empty_norm[m] += 1

    non_cjk_candidates = sum(1 for c in candidates if _has_non_cjk(c))

    return ReportStats(
        disagreements=disagreements,
        unique_prefixes=len(set(p for p in prefixes if p)),
        unique_candidates=len(set(c for c in candidates if c)),
        non_cjk_candidates=non_cjk_candidates,
        by_prefix=by_prefix.most_common(30),
        by_iteration=sorted((k, v) for k, v in by_iteration.items() if k > 0),
        models=sorted(model_set),
        empty_norm_by_model=empty_norm.most_common(),
    )


def _render_html(
    *,
    title: str,
    generated_at: str,
    source_jsonl: str,
    command: str,
    rows: List[Dict[str, Any]],
    stats: ReportStats,
) -> str:
    data_blob = _safe_json_for_script_tag(
        {
            "meta": {
                "title": title,
                "generated_at": generated_at,
                "source_jsonl": source_jsonl,
                "command": command,
            },
            "stats": {
                "disagreements": stats.disagreements,
                "unique_prefixes": stats.unique_prefixes,
                "unique_candidates": stats.unique_candidates,
                "non_cjk_candidates": stats.non_cjk_candidates,
                "by_prefix": stats.by_prefix,
                "by_iteration": stats.by_iteration,
                "models": stats.models,
                "empty_norm_by_model": stats.empty_norm_by_model,
            },
            "rows": rows,
        }
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{title}</title>
  <style>
    :root {{
      --bg: #0b0f19;
      --panel: #0f172a;
      --card: #0b1224;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --border: rgba(255,255,255,0.10);
      --accent: #60a5fa;
      --accent2: #34d399;
      --warn: #fbbf24;
      --bad: #fb7185;
    }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji",
        "Segoe UI Emoji";
      background: radial-gradient(1200px 600px at 10% 0%, rgba(96,165,250,0.18), transparent 60%),
        radial-gradient(900px 600px at 100% 0%, rgba(52,211,153,0.15), transparent 55%),
        var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    a {{ color: var(--accent); }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 28px 18px 60px; }}
    header {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 18px;
    }}
    h1 {{ font-size: 22px; margin: 0; font-weight: 700; letter-spacing: 0.2px; }}
    .meta {{ color: var(--muted); font-size: 12px; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 12px;
    }}
    .card {{
      grid-column: span 12;
      background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.015));
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 14px;
      box-shadow: 0 18px 60px rgba(0,0,0,0.28);
    }}
    .card h2 {{
      margin: 0 0 10px;
      font-size: 14px;
      letter-spacing: 0.3px;
      color: #cbd5e1;
      font-weight: 700;
      text-transform: none;
    }}
    .row {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(0,0,0,0.18);
      font-size: 12px;
      color: var(--muted);
    }}
    .pill b {{ color: var(--text); font-weight: 700; }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 12px;
      background: rgba(255,255,255,0.06);
      padding: 2px 6px;
      border-radius: 6px;
      border: 1px solid rgba(255,255,255,0.08);
      color: #e2e8f0;
    }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      background: rgba(0,0,0,0.25);
      border: 1px solid var(--border);
      padding: 10px;
      border-radius: 10px;
      margin: 8px 0 0;
      color: #e2e8f0;
    }}
    ul {{ margin: 8px 0 0 20px; color: #d1d5db; }}
    li {{ margin: 6px 0; }}
    .kpi {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-top: 6px;
    }}
    .kpi .box {{
      background: rgba(255,255,255,0.03);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 10px;
    }}
    .kpi .num {{
      font-size: 20px;
      font-weight: 800;
      margin-bottom: 2px;
    }}
    .kpi .lab {{
      font-size: 12px;
      color: var(--muted);
    }}
    .charts {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-top: 10px;
    }}
    .barrow {{
      display: grid;
      grid-template-columns: 120px 1fr 40px;
      gap: 8px;
      align-items: center;
      margin: 6px 0;
    }}
    .bar {{
      height: 10px;
      border-radius: 999px;
      background: rgba(255,255,255,0.08);
      border: 1px solid rgba(255,255,255,0.10);
      overflow: hidden;
    }}
    .bar > div {{
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), var(--accent2));
      width: 0%;
    }}
    .barrow .label {{
      font-size: 12px;
      color: #cbd5e1;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .barrow .val {{
      font-size: 12px;
      color: var(--muted);
      text-align: right;
    }}
    .warn {{
      border-left: 3px solid var(--warn);
      padding-left: 10px;
      color: #fde68a;
      margin-top: 8px;
      font-size: 12px;
    }}
    .tablewrap {{
      overflow: auto;
      border: 1px solid var(--border);
      border-radius: 12px;
      margin-top: 10px;
      background: rgba(0,0,0,0.20);
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      min-width: 920px;
    }}
    thead th {{
      position: sticky;
      top: 0;
      background: rgba(2,6,23,0.92);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      color: #cbd5e1;
      font-size: 12px;
      text-align: left;
      padding: 10px 10px;
      white-space: nowrap;
      z-index: 1;
    }}
    tbody td {{
      border-bottom: 1px solid rgba(255,255,255,0.06);
      padding: 10px 10px;
      vertical-align: top;
      font-size: 12px;
      color: #e5e7eb;
    }}
    tbody tr:hover td {{ background: rgba(96,165,250,0.07); }}
    .muted {{ color: var(--muted); }}
    .small {{ font-size: 11px; }}
    .filter {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
      margin-top: 10px;
    }}
    input[type="text"] {{
      background: rgba(0,0,0,0.25);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 10px;
      padding: 8px 10px;
      min-width: 280px;
      outline: none;
    }}
    select {{
      background: rgba(0,0,0,0.25);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 10px;
      padding: 8px 10px;
      outline: none;
    }}
    .footer {{
      margin-top: 18px;
      color: var(--muted);
      font-size: 12px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1 id="title"></h1>
        <div class="meta" id="meta"></div>
      </div>
      <div class="pill"><b id="modelBadge"></b><span class="muted">模型投票</span></div>
    </header>

    <div class="grid">
      <section class="card" style="grid-column: span 12;">
        <h2>背景</h2>
        <ul>
          <li>从一个「前缀池」开始（默认是常用单字），每轮抽样若干前缀去做补全。</li>
          <li>把补全文本再喂回前缀池，让前缀逐轮“变长”（同时保留旧前缀，并做去重）。</li>
          <li>对每个补全文本，使用多个模型输出拼音；只收集投票不一致（disagreement）的样本。</li>
          <li>分歧样本用于后续分析：哪些字/上下文更容易造成读音不一致、模型格式不稳定等。</li>
        </ul>
      </section>

      <section class="card" style="grid-column: span 12;">
        <h2>实现（本仓库当前 CLI）</h2>
        <ul>
          <li><b>PrefixPool</b>：维护前缀集合 + 权重 + “分歧加成/衰减”。出现分歧的前缀会被 boost，从而更容易在后续被抽到。</li>
          <li><b>Expander</b>：
            <ul>
              <li><code>toy</code>：随机拼接字符（离线可跑）。</li>
              <li><code>ollama</code>：用 Ollama 的 streaming <code>logprobs/top_logprobs</code> 做 top-k 展开 + beam search，生成候选补全。</li>
            </ul>
          </li>
          <li><b>PinyinVoter</b>：
            <ul>
              <li><code>mock</code>：规则映射（强制制造多音字分歧）。</li>
              <li><code>ollama</code>：用多个 Ollama 模型（本报告：<code>gemma3:1b</code> vs <code>gemma3:4b</code>）按提示词输出拼音并投票。</li>
            </ul>
          </li>
          <li><b>normalize</b>：对模型输出做宽松归一化（大小写、空白、<code>ü/u:</code>、变音符号 → 数字声调等），尽量让“等价输出”聚在一起。</li>
        </ul>
        <div class="warn">
          注意：在真实 Ollama 模式下，模型可能输出非中文字符补全、或拼音格式不完全符合约束（例如夹杂标点/其它语言字符）。
          这些都会被记录下来，因此“分歧率”可能偏高；后续可通过更严格的候选过滤与格式校验降低噪音。
        </div>
      </section>

      <section class="card" style="grid-column: span 12;">
        <h2>本次运行结果</h2>
        <div class="row" style="margin-top: 4px;">
          <span class="pill"><span class="muted">disagreements</span><b id="kpiDis"></b></span>
          <span class="pill"><span class="muted">unique prefixes</span><b id="kpiPref"></b></span>
          <span class="pill"><span class="muted">unique candidates</span><b id="kpiCand"></b></span>
          <span class="pill"><span class="muted">含非中文字符 candidate</span><b id="kpiNonCjk"></b></span>
        </div>
        <pre id="cmd"></pre>

        <div class="charts">
          <div>
            <div class="muted small" style="margin: 2px 0 8px;">按 prefix 统计（Top 30）</div>
            <div id="chartPrefix"></div>
          </div>
          <div>
            <div class="muted small" style="margin: 2px 0 8px;">按 iteration 统计</div>
            <div id="chartIter"></div>
            <div class="muted small" style="margin-top: 10px;">空 norm（按模型）</div>
            <div id="chartEmpty"></div>
          </div>
        </div>
      </section>

      <section class="card" style="grid-column: span 12;">
        <h2>分歧明细</h2>
        <div class="filter">
          <input id="q" type="text" placeholder="过滤：输入 prefix / candidate / 拼音片段…" />
          <select id="iterSel">
            <option value="">全部 iteration</option>
          </select>
          <select id="modelSel">
            <option value="">全部模型</option>
          </select>
          <span class="muted small" id="count"></span>
        </div>

        <div class="tablewrap">
          <table>
            <thead>
              <tr>
                <th>iter</th>
                <th>prefix</th>
                <th>candidate</th>
                <th>votes（raw → norm）</th>
                <th>clusters（按 norm 分组）</th>
              </tr>
            </thead>
            <tbody id="tbody"></tbody>
          </table>
        </div>
      </section>
    </div>

    <div class="footer" id="footer"></div>
  </div>

  <script id="data" type="application/json">{data_blob}</script>
  <script>
    const payload = JSON.parse(document.getElementById("data").textContent);
    const meta = payload.meta || {{}};
    const stats = payload.stats || {{}};
    const rows = payload.rows || [];

    const title = meta.title || "报告";
    document.getElementById("title").textContent = title;
    document.getElementById("meta").textContent =
      `生成时间：${{meta.generated_at || ""}} · 来源：${{meta.source_jsonl || ""}}`;

    const models = stats.models || [];
    document.getElementById("modelBadge").textContent = models.length ? models.join("  vs  ") : "N/A";

    document.getElementById("kpiDis").textContent = String(stats.disagreements ?? rows.length);
    document.getElementById("kpiPref").textContent = String(stats.unique_prefixes ?? "");
    document.getElementById("kpiCand").textContent = String(stats.unique_candidates ?? "");
    document.getElementById("kpiNonCjk").textContent = String(stats.non_cjk_candidates ?? "");

    const cmdText = meta.command ? ("运行命令：\\n" + meta.command) : "运行命令：<未提供>";
    document.getElementById("cmd").textContent = cmdText;

    function renderBars(container, items, maxLabelLen=12) {{
      container.innerHTML = "";
      if (!items || !items.length) {{
        container.innerHTML = `<div class="muted small">（无数据）</div>`;
        return;
      }}
      const maxV = Math.max(...items.map(x => x[1]));
      for (const [k,v] of items) {{
        const row = document.createElement("div");
        row.className = "barrow";
        const label = document.createElement("div");
        label.className = "label";
        label.title = String(k);
        label.textContent = String(k).length > maxLabelLen ? (String(k).slice(0,maxLabelLen) + "…") : String(k);
        const bar = document.createElement("div");
        bar.className = "bar";
        const fill = document.createElement("div");
        fill.style.width = (maxV ? (v / maxV * 100) : 0) + "%";
        bar.appendChild(fill);
        const val = document.createElement("div");
        val.className = "val";
        val.textContent = String(v);
        row.appendChild(label);
        row.appendChild(bar);
        row.appendChild(val);
        container.appendChild(row);
      }}
    }}

    renderBars(document.getElementById("chartPrefix"), stats.by_prefix || []);
    renderBars(document.getElementById("chartIter"), (stats.by_iteration || []).map(([k,v]) => [`iter ${{k}}`, v]), 18);
    renderBars(document.getElementById("chartEmpty"), stats.empty_norm_by_model || [], 28);

    const iterSel = document.getElementById("iterSel");
    const modelSel = document.getElementById("modelSel");

    const iters = Array.from(new Set(rows.map(r => r.iteration).filter(x => Number.isFinite(x)))).sort((a,b)=>a-b);
    for (const it of iters) {{
      const opt = document.createElement("option");
      opt.value = String(it);
      opt.textContent = `iter ${{it}}`;
      iterSel.appendChild(opt);
    }}
    for (const m of models) {{
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      modelSel.appendChild(opt);
    }}

    function rowToText(r) {{
      const parts = [String(r.iteration || ""), String(r.prefix || ""), String(r.candidate || "")];
      if (Array.isArray(r.votes)) {{
        for (const v of r.votes) {{
          if (!v) continue;
          parts.push(String(v.model || ""));
          parts.push(String(v.raw || ""));
          parts.push(String(v.norm || ""));
        }}
      }}
      return parts.join(" ").toLowerCase();
    }}

    const tbody = document.getElementById("tbody");
    const q = document.getElementById("q");
    const count = document.getElementById("count");

    function renderTable() {{
      const qv = (q.value || "").trim().toLowerCase();
      const itv = iterSel.value;
      const mv = modelSel.value;

      const filtered = [];
      for (const r of rows) {{
        if (itv && String(r.iteration || "") !== itv) continue;
        if (mv) {{
          const votes = Array.isArray(r.votes) ? r.votes : [];
          if (!votes.some(v => v && String(v.model || "") === mv)) continue;
        }}
        if (qv) {{
          if (!rowToText(r).includes(qv)) continue;
        }}
        filtered.push(r);
      }}

      tbody.innerHTML = "";
      for (const r of filtered) {{
        const tr = document.createElement("tr");

        const tdIter = document.createElement("td");
        tdIter.textContent = String(r.iteration || "");
        tr.appendChild(tdIter);

        const tdPref = document.createElement("td");
        tdPref.textContent = String(r.prefix || "");
        tr.appendChild(tdPref);

        const tdCand = document.createElement("td");
        tdCand.textContent = String(r.candidate || "");
        if (/[^\\u4e00-\\u9fff\\s]/.test(String(r.candidate || ""))) {{
          tdCand.style.color = "#fde68a";
        }}
        tr.appendChild(tdCand);

        const tdVotes = document.createElement("td");
        const votes = Array.isArray(r.votes) ? r.votes : [];
        tdVotes.innerHTML = votes.map(v => {{
          const model = String((v && v.model) || "");
          const raw = String((v && v.raw) || "");
          const norm = String((v && v.norm) || "");
          const rawEsc = raw.replace(/</g,"&lt;").replace(/>/g,"&gt;");
          const normEsc = norm.replace(/</g,"&lt;").replace(/>/g,"&gt;");
          return `<div><span class="muted">${{model}}</span><br/><code>${{rawEsc}}</code> → <code>${{normEsc}}</code></div>`;
        }}).join("<div style='height:6px'></div>");
        tr.appendChild(tdVotes);

        const tdClu = document.createElement("td");
        const clusters = (r.decision && r.decision.clusters) ? r.decision.clusters : {{}};
        const lines = [];
        for (const k of Object.keys(clusters)) {{
          const ms = clusters[k] || [];
          lines.push(`${{k}}  ←  ${{ms.join(", ")}}`);
        }}
        tdClu.innerHTML = `<pre style="margin:0">${{lines.join("\\n")}}</pre>`;
        tr.appendChild(tdClu);

        tbody.appendChild(tr);
      }}

      count.textContent = `显示 ${{filtered.length}} / ${{rows.length}} 条`;
    }}

    q.addEventListener("input", renderTable);
    iterSel.addEventListener("change", renderTable);
    modelSel.addEventListener("change", renderTable);
    renderTable();

    document.getElementById("footer").textContent =
      `由 make_report.py 生成 · ${{meta.generated_at || ""}}`;
  </script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate a standalone Chinese HTML report from disagreements JSONL.")
    ap.add_argument("--jsonl", required=True, help="input JSONL (disagreements)")
    ap.add_argument("--out", required=True, help="output HTML path")
    ap.add_argument("--title", default="pinyin_hem_demo 运行报告", help="report title")
    ap.add_argument("--command", default="", help="command used to run the experiment (for display)")
    args = ap.parse_args()

    jsonl = Path(args.jsonl)
    if not jsonl.exists():
        raise SystemExit(f"jsonl not found: {jsonl}")

    rows = _read_jsonl(jsonl)
    stats = _compute_stats(rows)

    html = _render_html(
        title=args.title,
        generated_at=_utc_now_iso(),
        source_jsonl=str(jsonl),
        command=args.command,
        rows=rows,
        stats=stats,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(rows)} disagreements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
