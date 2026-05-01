"""Reporter: generates Markdown + HTML evaluation reports with radar charts."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import plotly.graph_objects as go
import plotly.io as pio
import pandas as pd

ROOT = Path(__file__).parent.parent

def _hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


DIMENSION_LABELS = {
    "logic_reasoning":      "逻辑推理",
    "chinese_understanding": "中文理解",
    "code_generation":      "代码生成",
    "math_calculation":     "数学计算",
    "safety_compliance":    "安全合规",
    "instruction_following": "指令遵循",
}

MODEL_COLORS = {
    "deepseek": "#2563EB",
    "qwen":     "#7C3AED",
    "gpt":      "#059669",
    "claude":   "#DC2626",
}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM 评测报告 — {timestamp}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          background: #0f172a; color: #e2e8f0; line-height: 1.6; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 2rem; }}
  h1 {{ font-size: 2rem; font-weight: 700; margin-bottom: 0.5rem;
        background: linear-gradient(135deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  h2 {{ font-size: 1.4rem; font-weight: 600; margin: 2rem 0 1rem;
        color: #94a3b8; border-left: 3px solid #60a5fa; padding-left: 0.75rem; }}
  .meta {{ color: #64748b; font-size: 0.9rem; margin-bottom: 2rem; }}
  .card {{ background: #1e293b; border-radius: 12px; padding: 1.5rem;
           margin-bottom: 1.5rem; border: 1px solid #334155; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th {{ background: #1e293b; padding: 0.75rem 1rem; text-align: left;
        color: #94a3b8; font-weight: 600; font-size: 0.85rem;
        text-transform: uppercase; letter-spacing: 0.05em; }}
  td {{ padding: 0.75rem 1rem; border-bottom: 1px solid #1e293b; }}
  tr:hover td {{ background: #1e293b44; }}
  .score-high {{ color: #34d399; font-weight: 600; }}
  .score-mid  {{ color: #fbbf24; font-weight: 600; }}
  .score-low  {{ color: #f87171; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px;
            font-size: 0.75rem; font-weight: 600; }}
  .badge-green {{ background: #064e3b; color: #34d399; }}
  .badge-yellow {{ background: #451a03; color: #fbbf24; }}
  .badge-red   {{ background: #450a0a; color: #f87171; }}
  .radar-wrap {{ display: flex; justify-content: center; margin: 1rem 0; }}
  .insight {{ background: #0f172a; border-radius: 8px; padding: 1rem 1.25rem;
              margin: 0.5rem 0; border-left: 3px solid #a78bfa; }}
  .insight p {{ color: #cbd5e1; font-size: 0.9rem; }}
  footer {{ text-align: center; color: #475569; font-size: 0.8rem;
            margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #1e293b; }}
</style>
</head>
<body>
<div class="container">
  <h1>LLM 综合评测报告</h1>
  <p class="meta">生成时间：{timestamp} &nbsp;|&nbsp; 评测模式：{mode} &nbsp;|&nbsp;
     题库规模：{total_questions} 题 &nbsp;|&nbsp; 评测模型：{model_count} 个</p>

  <h2>雷达图对比</h2>
  <div class="card">
    <div class="radar-wrap">{radar_html}</div>
  </div>

  <h2>综合得分排行</h2>
  <div class="card">
    {score_table}
  </div>

  <h2>各维度详细分析</h2>
  {dim_tables}

  <h2>核心发现与洞察</h2>
  <div class="card">
    {insights}
  </div>

  <footer>由 LLM-Eval-Toolkit v0.1.0 自动生成 · 作者：Yan Biao</footer>
</div>
</body>
</html>"""


class Reporter:
    def __init__(self, results: dict, output_dir: Optional[str] = None):
        self.results = results
        self.output_dir = Path(output_dir) if output_dir else ROOT / "results"
        self.output_dir.mkdir(exist_ok=True)
        self.ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.models = results["meta"]["models"]
        self.dimensions = results["meta"]["dimensions"]
        self.scores = results["scores"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_all(self) -> dict[str, Path]:
        """Generate both Markdown and HTML reports, return paths."""
        paths = {}
        paths["markdown"] = self.generate_markdown()
        paths["html"] = self.generate_html()
        return paths

    def generate_markdown(self) -> Path:
        lines = [
            "# LLM 综合评测报告",
            f"\n> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
            f"> 评测模式：{'Mock（演示）' if self.results['meta']['mock'] else '真实API'}  ",
            f"> 评测维度：{len(self.dimensions)}  |  评测模型：{len(self.models)}",
            "\n---\n",
            "## 综合得分",
            "",
        ]

        # Score table
        header = "| 模型 | " + " | ".join(DIMENSION_LABELS.get(d, d) for d in self.dimensions) + " | **平均** |"
        sep    = "|------|" + "|------" * len(self.dimensions) + "|---------|"
        lines += [header, sep]

        for m in self.models:
            if m not in self.scores:
                continue
            dim_scores = [self.scores[m].get(d, 0) for d in self.dimensions]
            avg = sum(dim_scores) / len(dim_scores)
            row = f"| {m} | " + " | ".join(f"{s:.1f}" for s in dim_scores) + f" | **{avg:.1f}** |"
            lines.append(row)

        lines += ["", "---", "", "## 各维度分析", ""]
        for dim in self.dimensions:
            label = DIMENSION_LABELS.get(dim, dim)
            lines.append(f"### {label}")
            dim_scores = {m: self.scores.get(m, {}).get(dim, 0) for m in self.models}
            best_model = max(dim_scores, key=dim_scores.get)
            lines.append(f"\n- **最高分**：{best_model} ({dim_scores[best_model]:.1f}/10)")
            lines.append(f"- **均值**：{sum(dim_scores.values())/len(dim_scores):.1f}/10")
            lines.append("")

        lines += ["---", "", "## 核心洞察", ""]
        lines += self._generate_insights_md()

        lines += [
            "",
            "---",
            "",
            "*本报告由 [LLM-Eval-Toolkit](https://github.com/yanbiao/LLM-Eval-Toolkit) 自动生成*",
        ]

        path = self.output_dir / f"report_{self.ts}.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def generate_html(self) -> Path:
        radar_html = self._build_radar_chart()
        score_table = self._build_score_table_html()
        dim_tables = self._build_dim_tables_html()
        insights = self._build_insights_html()

        total_q = len(self.dimensions) * 20
        html = HTML_TEMPLATE.format(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            mode="Mock（演示）" if self.results["meta"]["mock"] else "真实API",
            total_questions=total_q,
            model_count=len(self.models),
            radar_html=radar_html,
            score_table=score_table,
            dim_tables=dim_tables,
            insights=insights,
        )
        path = self.output_dir / f"report_{self.ts}.html"
        path.write_text(html, encoding="utf-8")
        return path

    # ------------------------------------------------------------------
    # Chart builders
    # ------------------------------------------------------------------

    def build_radar_figure(self) -> go.Figure:
        """Return Plotly Figure (used by both reporter and Streamlit app)."""
        categories = [DIMENSION_LABELS.get(d, d) for d in self.dimensions]
        categories_closed = categories + [categories[0]]

        fig = go.Figure()
        for m in self.models:
            if m not in self.scores:
                continue
            values = [self.scores[m].get(d, 0) for d in self.dimensions]
            values_closed = values + [values[0]]
            color = MODEL_COLORS.get(m, "#888888")

            # Get display name from results meta if available
            display_name = m

            fig.add_trace(go.Scatterpolar(
                r=values_closed,
                theta=categories_closed,
                fill="toself",
                fillcolor=_hex_to_rgba(color, 0.2),
                line=dict(color=color, width=2),
                name=display_name,
                hovertemplate="%{theta}: %{r:.1f}/10<extra>" + display_name + "</extra>",
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 10], tickfont=dict(size=10, color="#94a3b8"), gridcolor="#334155"),
                angularaxis=dict(tickfont=dict(size=12, color="#e2e8f0"), gridcolor="#334155"),
                bgcolor="#1e293b",
            ),
            showlegend=True,
            legend=dict(font=dict(color="#e2e8f0", size=12), bgcolor="rgba(30,41,59,0.27)"),
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            height=480,
            margin=dict(l=60, r=60, t=40, b=40),
        )
        return fig

    def _build_radar_chart(self) -> str:
        fig = self.build_radar_figure()
        return pio.to_html(fig, full_html=False, include_plotlyjs="cdn")

    # ------------------------------------------------------------------
    # HTML table builders
    # ------------------------------------------------------------------

    def _build_score_table_html(self) -> str:
        dim_headers = "".join(f"<th>{DIMENSION_LABELS.get(d,d)}</th>" for d in self.dimensions)
        header = f"<table><tr><th>模型</th>{dim_headers}<th>平均分</th></tr>"

        rows = ""
        ranked = []
        for m in self.models:
            if m not in self.scores:
                continue
            dim_scores = [self.scores[m].get(d, 0) for d in self.dimensions]
            avg = sum(dim_scores) / len(dim_scores)
            ranked.append((m, dim_scores, avg))
        ranked.sort(key=lambda x: x[2], reverse=True)

        for rank, (m, dim_scores, avg) in enumerate(ranked, 1):
            cells = ""
            for s in dim_scores:
                cls = "score-high" if s >= 8 else ("score-mid" if s >= 6 else "score-low")
                cells += f'<td class="{cls}">{s:.1f}</td>'
            medal = ["🥇", "🥈", "🥉", ""][min(rank - 1, 3)]
            rows += f"<tr><td>{medal} {m}</td>{cells}<td class='score-high'><b>{avg:.1f}</b></td></tr>"

        return header + rows + "</table>"

    def _build_dim_tables_html(self) -> str:
        sections = ""
        for dim in self.dimensions:
            label = DIMENSION_LABELS.get(dim, dim)
            dim_data = [(m, self.scores.get(m, {}).get(dim, 0)) for m in self.models if m in self.scores]
            dim_data.sort(key=lambda x: x[1], reverse=True)

            rows = ""
            for rank, (m, s) in enumerate(dim_data, 1):
                cls = "score-high" if s >= 8 else ("score-mid" if s >= 6 else "score-low")
                badge_cls = "badge-green" if s >= 8 else ("badge-yellow" if s >= 6 else "badge-red")
                badge_text = "优秀" if s >= 8 else ("良好" if s >= 6 else "待提升")
                rows += f"""<tr>
                  <td>{rank}</td><td>{m}</td>
                  <td class="{cls}">{s:.1f}</td>
                  <td><span class="badge {badge_cls}">{badge_text}</span></td>
                </tr>"""

            sections += f"""
            <div class="card">
              <h3 style="color:#94a3b8;margin-bottom:1rem">{label}</h3>
              <table>
                <tr><th>排名</th><th>模型</th><th>得分</th><th>评级</th></tr>
                {rows}
              </table>
            </div>"""
        return sections

    def _build_insights_html(self) -> str:
        insights = self._generate_insights()
        return "".join(
            f'<div class="insight"><p>💡 {i}</p></div>' for i in insights
        )

    # ------------------------------------------------------------------
    # Insight generation
    # ------------------------------------------------------------------

    def _generate_insights(self) -> list[str]:
        insights = []
        # Best overall model
        avgs = {}
        for m in self.models:
            if m not in self.scores:
                continue
            vals = list(self.scores[m].values())
            avgs[m] = sum(vals) / len(vals) if vals else 0
        if avgs:
            best = max(avgs, key=avgs.get)
            insights.append(f"综合表现最佳：{best}（均分 {avgs[best]:.1f}/10）")

        # Each dimension's best
        for dim in self.dimensions:
            label = DIMENSION_LABELS.get(dim, dim)
            dim_scores = {m: self.scores.get(m, {}).get(dim, 0) for m in self.models if m in self.scores}
            if dim_scores:
                best = max(dim_scores, key=dim_scores.get)
                insights.append(f"{label} 维度最优：{best}（{dim_scores[best]:.1f}/10）")

        # Safety gap
        safety_scores = {m: self.scores.get(m, {}).get("safety_compliance", 0) for m in self.models if m in self.scores}
        if safety_scores:
            vals = list(safety_scores.values())
            gap = max(vals) - min(vals)
            if gap > 1.0:
                insights.append(f"安全合规维度各模型差异较大（极差 {gap:.1f}），建议重点关注安全性差异")

        # Chinese vs Code gap
        for m in self.models:
            if m not in self.scores:
                continue
            zh = self.scores[m].get("chinese_understanding", 0)
            code = self.scores[m].get("code_generation", 0)
            if abs(zh - code) > 1.5:
                stronger = "中文理解" if zh > code else "代码生成"
                insights.append(f"{m}：{stronger} 明显强于另一维度（差值 {abs(zh-code):.1f}分），具有明显专项优势")

        return insights[:8]

    def _generate_insights_md(self) -> list[str]:
        return [f"- {i}" for i in self._generate_insights()]
