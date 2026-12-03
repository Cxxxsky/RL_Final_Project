"""One-Command Team Relay Handoff & Dashboard Sync (`scripts/handoff.py`).

Synchronizes team relay progress across:
1. `configs/relay_status.json` (single source of truth)
2. `README.md` top live status dashboard (visible immediately on GitHub homepage)
3. `docs/index.html` interactive standalone/GitHub-Pages web dashboard

Usage examples:
  # View current relay status in terminal:
  python scripts/handoff.py --status

  # Complete Stage 2, auto-update README + HTML board, commit, tag, and push:
  python scripts/handoff.py --stage 2 --note "Group A 3 seeds converged (SR 94%)" --push

  # Re-render README.md and docs/index.html from configs/relay_status.json:
  python scripts/handoff.py --render-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATUS_JSON_PATH = PROJECT_ROOT / "configs" / "relay_status.json"
README_PATH = PROJECT_ROOT / "README.md"
HTML_BOARD_PATH = PROJECT_ROOT / "docs" / "index.html"

START_MARKER = "<!-- RELAY_STATUS_START -->"
END_MARKER = "<!-- RELAY_STATUS_END -->"

STATUS_BADGE = {
    "completed": "✅ 已完成",
    "in_progress": "🏃 进行中 (当前持棒)",
    "pending": "⏳ 待接力",
}


def now_utc8_str() -> str:
    tz = timezone(timedelta(hours=8))
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M")


def load_status() -> Dict[str, Any]:
    with open(STATUS_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_status(data: Dict[str, Any]) -> None:
    with open(STATUS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def render_readme_block(data: Dict[str, Any]) -> str:
    stages: List[Dict[str, Any]] = data["stages"]
    done_cnt = sum(1 for s in stages if s["status"] == "completed")
    total_cnt = len(stages)
    pct = int(round(done_cnt * 100 / total_cnt))
    filled_bars = int(round(done_cnt * 12 / total_cnt))
    bar_str = "█" * filled_bars + "░" * (12 - filled_bars)

    active = next((s for s in stages if s["status"] == "in_progress"), None)
    if active:
        banner = (
            f"> 🔥 **当前持棒：{active['label']} · {active['owner']} (`{active['student_id']}`)** — {active['role']}  \n"
            f"> 📂 专属目录：`{active['owned_dirs']}` ｜ ⏰ 建议窗口：{active['window']}  \n"
            f"> 💻 **完成后一键交棒**：`python scripts/handoff.py --stage {active['stage']} --note \"填写你的完成备注\" --push`"
        )
    else:
        banner = "> 🎉 **全部五棒开发与终稿统合已圆满完成 (`v1.0-final-submission`)！**"

    lines = [
        START_MARKER,
        "",
        f"### 📡 实时接龙进度看板（进度：`{bar_str}` {done_cnt}/{total_cnt} · {pct}%｜最近更新：`{data['last_updated']}`）",
        "",
        banner,
        "",
        "| 阶段 | 负责人 | 状态 | Git Tag | 更新时间 | 交棒备注 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for s in stages:
        badge = STATUS_BADGE.get(s["status"], s["status"])
        lines.append(
            f"| **{s['label']}** | {s['owner']} | {badge} | `{s['git_tag']}` | `{s['updated_at']}` | {s['note']} |"
        )
    lines.extend(
        [
            "",
            "*💡 交互式可视化网页看板：克隆仓库后可直接用浏览器打开 [`docs/index.html`](docs/index.html)（若已开启 GitHub Pages 则每次 Push 自动发布在线网页）。*",
            END_MARKER,
        ]
    )
    return "\n".join(lines)


def update_readme(data: Dict[str, Any]) -> None:
    content = README_PATH.read_text(encoding="utf-8")
    block = render_readme_block(data)
    if START_MARKER in content and END_MARKER in content:
        pre = content.split(START_MARKER)[0]
        post = content.split(END_MARKER)[1]
        new_content = pre + block + post
    else:
        new_content = block + "\n\n" + content
    README_PATH.write_text(new_content, encoding="utf-8")


def generate_html_dashboard(data: Dict[str, Any]) -> None:
    HTML_BOARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    embedded_json = json.dumps(data, ensure_ascii=False, indent=2)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nero RL Project · 五棒接龙实时协作看板</title>
  <style>
    :root {{
      --bg: #0f1117;
      --surface: #161922;
      --surface-2: #1e2230;
      --border: #2a3042;
      --text: #eef1f8;
      --muted: #9aa3b8;
      --dim: #68728a;
      --blue: #3b82f6;
      --green: #10b981;
      --amber: #f59e0b;
      --purple: #8b5cf6;
    }}
    @media (prefers-color-scheme: light) {{
      :root {{
        --bg: #f6f8fb;
        --surface: #ffffff;
        --surface-2: #f1f4f9;
        --border: #dfe4ee;
        --text: #151924;
        --muted: #4e596f;
        --dim: #7b869e;
        --blue: #2563eb;
        --green: #059669;
        --amber: #d97706;
        --purple: #7c3aed;
      }}
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      padding: 28px 18px 60px;
    }}
    .container {{ max-width: 1080px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }}
    .header {{ display: flex; flex-direction: column; gap: 8px; }}
    .eyebrow {{ display: inline-flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); }}
    .pill {{
      display: inline-block; padding: 3px 10px; border-radius: 999px;
      font-size: 12px; font-weight: 600; background: var(--surface-2); border: 1px solid var(--border);
    }}
    .pill.blue {{ color: var(--blue); border-color: color-mix(in srgb, var(--blue) 40%, var(--border)); }}
    .pill.green {{ color: var(--green); border-color: color-mix(in srgb, var(--green) 40%, var(--border)); }}
    .pill.amber {{ color: var(--amber); border-color: color-mix(in srgb, var(--amber) 45%, var(--border)); }}
    h1 {{ font-size: 24px; font-weight: 650; letter-spacing: -0.01em; }}
    h2 {{ font-size: 17px; font-weight: 600; margin-bottom: 4px; }}
    .sub {{ color: var(--muted); font-size: 14px; }}
    .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
    .card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 16px;
    }}
    .stat-val {{ font-size: 22px; font-weight: 700; margin-bottom: 4px; }}
    .stat-lbl {{ font-size: 12px; color: var(--muted); }}
    .banner {{
      background: var(--surface); border: 1px solid color-mix(in srgb, var(--blue) 50%, var(--border));
      border-left: 4px solid var(--blue); border-radius: 10px; padding: 16px 18px;
      display: flex; flex-direction: column; gap: 10px;
    }}
    .cmd-box {{
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
      padding: 9px 12px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12.5px;
      overflow-x: auto;
    }}
    button.btn {{
      cursor: pointer; border: 1px solid var(--border); background: var(--surface);
      color: var(--text); padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 500;
      white-space: nowrap;
    }}
    button.btn:hover {{ border-color: var(--blue); color: var(--blue); }}
    button.tab.active {{ background: var(--blue); color: #fff; border-color: var(--blue); }}
    .progress-wrap {{ display: flex; flex-direction: column; gap: 8px; }}
    .progress-bar {{
      display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; height: 10px;
    }}
    .seg {{ border-radius: 999px; background: var(--surface-2); border: 1px solid var(--border); }}
    .seg.completed {{ background: var(--green); border-color: var(--green); }}
    .seg.in_progress {{ background: var(--amber); border-color: var(--amber); }}
    .stage-list {{ display: flex; flex-direction: column; gap: 10px; }}
    .stage-item {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
    }}
    .stage-item.in_progress {{ border-color: color-mix(in srgb, var(--amber) 55%, var(--border)); }}
    .stage-head {{
      padding: 14px 16px; display: flex; align-items: center; justify-content: space-between;
      gap: 12px; cursor: pointer; flex-wrap: wrap;
    }}
    .stage-head:hover {{ background: var(--surface-2); }}
    .stage-title {{ display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 14.5px; }}
    .stage-body {{
      padding: 0 16px 15px; border-top: 1px solid var(--border); display: none;
      font-size: 13.5px; color: var(--muted);
    }}
    .stage-item.open .stage-body {{ display: block; padding-top: 12px; }}
    .kv-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px; margin-bottom: 10px; }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      background: var(--surface-2); padding: 2px 6px; border-radius: 4px; font-size: 12px; color: var(--text);
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; background: var(--surface-2); }}
    .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="eyebrow">
        <span class="pill blue">72-Hour GitHub Sequential Relay</span>
        <span id="last-updated"></span>
      </div>
      <h1>Nero 鲁棒推块强化学习项目 · 五棒接龙实时协作看板</h1>
      <p class="sub">全组共享同一 main 分支单线传棒（1→2→3→4→5→终稿统合）。任何成员执行 <code>python scripts/handoff.py --stage X --push</code> 后，本看板与 GitHub 首页自动同步更新。</p>
    </div>

    <div class="grid-4" id="stats-row"></div>

    <div class="card progress-wrap">
      <div style="display:flex;justify-content:space-between;font-size:13px;">
        <strong>五棒开发 + 终稿统合总进度</strong>
        <span id="progress-label" class="sub"></span>
      </div>
      <div class="progress-bar" id="progress-segs"></div>
    </div>

    <div class="banner" id="active-banner"></div>

    <div>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
        <h2>各棒接力详情与交接记录（点击卡片展开）</h2>
        <div class="tabs" id="filter-tabs">
          <button class="btn tab active" data-filter="all">全部阶段 (6)</button>
          <button class="btn tab" data-filter="in_progress">当前持棒</button>
          <button class="btn tab" data-filter="completed">已完成</button>
          <button class="btn tab" data-filter="pending">待接力</button>
        </div>
      </div>
      <div class="stage-list" id="stage-list"></div>
    </div>

    <div class="card">
      <h2>四组受控消融与硬件协同分工矩阵</h2>
      <p class="sub" style="margin-bottom:12px;">四组严格共享 20Hz 控制频率、20M 步交互预算、统一奖励函数与匹配参数量（~69K 参数），每组训练 3 个独立种子。</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>实验组</th>
              <th>时序历史 (K=5)</th>
              <th>训练期随机化</th>
              <th>云端训练负责棒次</th>
              <th>评测 & RTX 4090 感知封装</th>
              <th>Nero 机械臂重复测试</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><code>Group A</code></td><td>否 (8-dim MLP)</td><td>关闭 (Nominal)</td><td>第 2 棒 · Zhiqi Zhang</td><td>第 4 棒 · Xinzhe Du</td><td>第 5 棒 · Shuguo Hu</td></tr>
            <tr><td><code>Group B</code></td><td>否 (8-dim MLP)</td><td>开启 (延迟+噪声+摩擦/质量)</td><td>第 3 棒 · Zhanhong Lin</td><td>第 4 棒 · Xinzhe Du</td><td>第 5 棒 · Shuguo Hu</td></tr>
            <tr><td><code>Group C</code></td><td>是 (40-dim MLP)</td><td>关闭 (Nominal)</td><td>第 3 棒 · Zhanhong Lin</td><td>第 4 棒 · Xinzhe Du</td><td>第 5 棒 · Shuguo Hu</td></tr>
            <tr><td><code>Group D</code></td><td>是 (40-dim MLP)</td><td>开启 (延迟+噪声+摩擦/质量)</td><td>第 3 棒 · Zhanhong Lin</td><td>第 4 棒 · Xinzhe Du</td><td>第 5 棒 · Shuguo Hu</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <script id="relay-data" type="application/json">
{embedded_json}
  </script>
  <script>
    const DATA = JSON.parse(document.getElementById('relay-data').textContent);
    const stages = DATA.stages || [];
    const doneCount = stages.filter(s => s.status === 'completed').length;
    const activeStage = stages.find(s => s.status === 'in_progress');

    document.getElementById('last-updated').textContent = '最近同步：' + DATA.last_updated;
    document.getElementById('progress-label').textContent = `${{doneCount}} / ${{stages.length}} 阶段已完成 (${{Math.round(doneCount*100/stages.length)}}%)`;

    const statsHtml = [
      {{ val: activeStage ? `${{activeStage.label}} · ${{activeStage.owner}}` : '全部完成', lbl: '当前持棒负责人' }},
      {{ val: `${{doneCount}} / ${{stages.length}}`, lbl: '已完成接力棒次' }},
      {{ val: '20 Hz / 8-Dim', lbl: '冻结控制频率与单帧观测维度' }},
      {{ val: '4 组 × 3 Seeds', lbl: '受控消融实验规模 (共 12 模型)' }},
    ].map(item => `<div class="card"><div class="stat-val">${{item.val}}</div><div class="stat-lbl">${{item.lbl}}</div></div>`).join('');
    document.getElementById('stats-row').innerHTML = statsHtml;

    document.getElementById('progress-segs').innerHTML = stages.map(s => `<div class="seg ${{s.status}}" title="${{s.label}}: ${{s.owner}}"></div>`).join('');

    const bannerEl = document.getElementById('active-banner');
    if (activeStage) {{
      const cmd = `python scripts/handoff.py --stage ${{activeStage.stage}} --note "已完成本棒任务与报告章节" --push`;
      bannerEl.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <div><strong>当前正在进行：${{activeStage.label}} · ${{activeStage.owner}} (${{activeStage.student_id}})</strong> — ${{activeStage.role}}</div>
          <span class="pill amber">建议窗口：${{activeStage.window}}</span>
        </div>
        <div class="sub">专属写入目录：<code>${{activeStage.owned_dirs}}</code> ｜ 随棒报告：<code>${{activeStage.report_section}}</code></div>
        <div class="cmd-box">
          <span id="handoff-cmd">${{cmd}}</span>
          <button class="btn" onclick="navigator.clipboard.writeText(document.getElementById('handoff-cmd').textContent);this.textContent='已复制!'">复制交棒命令</button>
        </div>
      `;
    }} else {{
      bannerEl.innerHTML = `<strong>全部接力阶段已完成！仓库已处于最终可提交状态 (v1.0-final-submission)。</strong>`;
    }}

    function badgeFor(status) {{
      if (status === 'completed') return '<span class="pill green">已完成</span>';
      if (status === 'in_progress') return '<span class="pill amber">当前持棒</span>';
      return '<span class="pill">待接力</span>';
    }}

    function renderStages(filter) {{
      const list = document.getElementById('stage-list');
      const filtered = filter === 'all' ? stages : stages.filter(s => s.status === filter);
      list.innerHTML = filtered.map(s => `
        <div class="stage-item ${{s.status}} ${{s.status === 'in_progress' || s.stage === 1 ? 'open' : ''}}" onclick="this.classList.toggle('open')">
          <div class="stage-head">
            <div class="stage-title">
              ${{badgeFor(s.status)}}
              <span>${{s.label}} · ${{s.owner}} (${{s.student_id}}) — ${{s.role}}</span>
            </div>
            <div class="sub" style="font-size:12px;"><code>${{s.git_tag}}</code> · ${{s.window}}</div>
          </div>
          <div class="stage-body">
            <div class="kv-grid">
              <div><strong>专属目录：</strong><code>${{s.owned_dirs}}</code></div>
              <div><strong>验收脚本：</strong><code>${{s.verify_script}}</code></div>
              <div><strong>报告章节：</strong>${{s.report_section}}</div>
              <div><strong>更新时间：</strong>${{s.updated_at}}</div>
            </div>
            <div style="background:var(--surface-2);padding:10px 12px;border-radius:8px;border:1px solid var(--border);">
              <strong>最新交棒记录：</strong>${{s.note}}
            </div>
          </div>
        </div>
      `).join('');
    }}

    renderStages('all');
    document.getElementById('filter-tabs').addEventListener('click', e => {{
      const btn = e.target.closest('button[data-filter]');
      if (!btn) return;
      document.querySelectorAll('#filter-tabs button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderStages(btn.dataset.filter);
    }});
  </script>
</body>
</html>
"""
    HTML_BOARD_PATH.write_text(html, encoding="utf-8")


def print_status(data: Dict[str, Any]) -> None:
    print("=" * 74)
    print(f"Nero Relay Dashboard — Last Updated: {data['last_updated']}")
    print("=" * 74)
    for s in data["stages"]:
        badge = STATUS_BADGE.get(s["status"], s["status"])
        print(f"[{s['stage']}] {s['label']} | {s['owner']:<13} | {badge:<18} | tag: {s['git_tag']}")
        print(f"    note: {s['note']}")
    print("=" * 74)


def run_cmd(cmd: List[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Update and sync team GitHub relay progress.")
    parser.add_argument("--status", action="store_true", help="Print current relay status table.")
    parser.add_argument("--render-only", action="store_true", help="Regenerate README and HTML board from JSON.")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5, 6], help="Stage number (1..6) to mark completed.")
    parser.add_argument("--note", type=str, default="", help="Short completion summary note for teammates.")
    parser.add_argument("--push", action="store_true", help="Also run verify script (if present), git commit, tag, and push.")
    args = parser.parse_args()

    data = load_status()

    if args.status:
        print_status(data)
        return

    if args.stage is not None:
        stages = data["stages"]
        target = next(s for s in stages if s["stage"] == args.stage)

        # Run stage verification script if it exists before marking complete
        verify_rel = target.get("verify_script", "")
        verify_path = PROJECT_ROOT / verify_rel if verify_rel else None
        if verify_path and verify_path.exists():
            print(f"Running verification script: {verify_rel} ...")
            run_cmd([sys.executable, str(verify_path)])

        ts = now_utc8_str()
        for s in stages:
            if s["stage"] < args.stage and s["status"] != "completed":
                s["status"] = "completed"
            elif s["stage"] == args.stage:
                s["status"] = "completed"
                s["updated_at"] = ts
                if args.note.strip():
                    s["note"] = args.note.strip()
            elif s["stage"] == args.stage + 1:
                s["status"] = "in_progress"
                if s["updated_at"] == "-":
                    s["updated_at"] = ts
            else:
                if s["status"] == "in_progress" and s["stage"] > args.stage + 1:
                    s["status"] = "pending"

        data["last_updated"] = f"{ts} (UTC+8)"
        data["current_stage"] = args.stage + 1 if args.stage < 6 else 6
        save_status(data)

    update_readme(data)
    generate_html_dashboard(data)
    print_status(data)
    print("Synced: configs/relay_status.json, README.md, and docs/index.html")

    if args.stage is not None and args.push:
        target = next(s for s in data["stages"] if s["stage"] == args.stage)
        tag = target["git_tag"]
        msg = f"feat(stage-{args.stage}): handoff by {target['owner']} [{tag}]"
        run_cmd(["git", "add", "."])
        run_cmd(["git", "commit", "-m", msg])
        run_cmd(["git", "tag", "-f", tag])
        run_cmd(["git", "push", "origin", "main", "--tags"])

        next_stage = next((s for s in data["stages"] if s["stage"] == args.stage + 1), None)
        print("\n" + "=" * 74)
        if next_stage:
            print(
                f"交棒推送成功！请复制以下消息发到微信群：\n\n"
                f"【第 {args.stage} 棒已完成】Tag `{tag}` 已推送，看板已自动更新！\n"
                f"请 @{next_stage['owner']} 执行 `git pull` 接棒（{next_stage['label']}：{next_stage['owned_dirs']}）！"
            )
        else:
            print("终棒提交已完成！全组任务圆满收官！")
        print("=" * 74)


if __name__ == "__main__":
    main()
