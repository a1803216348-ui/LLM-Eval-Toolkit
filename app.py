"""Streamlit visualization dashboard for LLM Evaluation Toolkit."""

import json
import os
import sys
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LLM Evaluation Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card { background:#1e293b; padding:1rem; border-radius:10px;
                 border-left:4px solid #60a5fa; margin-bottom:0.5rem; }
  .metric-value { font-size:2rem; font-weight:700; color:#60a5fa; }
  .metric-label { color:#94a3b8; font-size:0.85rem; }
  .dim-badge { display:inline-block; padding:0.2rem 0.6rem; border-radius:999px;
               font-size:0.75rem; font-weight:600; margin:0.1rem; }
  header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

DIMENSION_LABELS = {
    "logic_reasoning":       "逻辑推理",
    "chinese_understanding": "中文理解",
    "code_generation":       "代码生成",
    "math_calculation":      "数学计算",
    "safety_compliance":     "安全合规",
    "instruction_following": "指令遵循",
}

MODEL_COLORS = {
    "deepseek": "#2563EB",
    "qwen":     "#7C3AED",
    "gpt":      "#059669",
    "claude":   "#DC2626",
}


def _hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# ── Load data ─────────────────────────────────────────────────────────────────

@st.cache_data
def load_results(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_latest_results() -> dict | None:
    results_dir = ROOT / "results"
    files = sorted(results_dir.glob("eval_*.json"))
    if files:
        return load_results(str(files[-1]))
    return None


def generate_demo_results() -> dict:
    """Generate mock results without running the evaluator."""
    models = ["deepseek", "qwen", "gpt", "claude"]
    dims = list(DIMENSION_LABELS.keys())
    profiles = {
        "deepseek": [8.2, 9.1, 8.5, 8.8, 7.9, 8.4],
        "qwen":     [7.8, 8.9, 7.9, 8.3, 8.1, 8.0],
        "gpt":      [9.0, 8.2, 9.1, 9.2, 8.8, 9.0],
        "claude":   [8.8, 8.0, 8.9, 8.7, 9.5, 9.3],
    }
    scores = {m: {d: profiles[m][i] for i, d in enumerate(dims)} for m in models}
    return {
        "meta": {"timestamp": "2026-05-01 00:00:00", "models": models,
                 "dimensions": dims, "mock": True},
        "scores": scores,
        "details": {},
    }


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.shields.io/badge/LLM--Eval--Toolkit-v0.1.0-blue", width=200)
    st.title("⚙️ 控制面板")

    # Data source
    st.subheader("数据来源")
    data_source = st.radio("选择数据", ["最新评测结果", "演示数据", "上传结果文件"])

    if data_source == "上传结果文件":
        uploaded = st.file_uploader("上传 eval_*.json", type="json")
        if uploaded:
            results = json.load(uploaded)
        else:
            results = generate_demo_results()
    elif data_source == "最新评测结果":
        results = get_latest_results()
        if not results:
            st.warning("未找到评测结果，显示演示数据")
            results = generate_demo_results()
    else:
        results = generate_demo_results()

    st.divider()

    # Model filter
    available_models = results["meta"]["models"]
    st.subheader("模型筛选")
    selected_models = st.multiselect(
        "选择要对比的模型",
        available_models,
        default=available_models,
    )

    # Dimension filter
    st.subheader("维度筛选")
    all_dims = results["meta"]["dimensions"]
    selected_dims = st.multiselect(
        "选择评测维度",
        all_dims,
        default=all_dims,
        format_func=lambda d: DIMENSION_LABELS.get(d, d),
    )

    st.divider()
    st.caption(f"📅 评测时间：{results['meta']['timestamp'][:10]}")
    st.caption(f"🎭 模式：{'演示' if results['meta']['mock'] else '真实API'}")

    # Quick run button
    st.subheader("快速运行")
    if st.button("🚀 运行 Mock 评测", use_container_width=True):
        with st.spinner("评测中..."):
            import subprocess
            proc = subprocess.run(
                [sys.executable, "run_eval.py", "--mock", "--max-q", "5"],
                capture_output=True, text=True, cwd=str(ROOT)
            )
        if proc.returncode == 0:
            st.success("评测完成！请刷新页面查看结果")
        else:
            st.error(f"评测失败：{proc.stderr[:200]}")

# ── Main content ──────────────────────────────────────────────────────────────

st.title("🤖 LLM 综合评测仪表盘")
st.caption("支持 DeepSeek · Qwen · GPT-4o · Claude 四模型横向对比")

if not selected_models or not selected_dims:
    st.warning("请在侧边栏选择至少一个模型和一个维度")
    st.stop()

scores = results["scores"]

# ── KPI cards ─────────────────────────────────────────────────────────────────

st.subheader("📊 核心指标")

cols = st.columns(len(selected_models))
for col, m in zip(cols, selected_models):
    if m not in scores:
        continue
    dim_scores = [scores[m].get(d, 0) for d in selected_dims]
    avg = sum(dim_scores) / len(dim_scores) if dim_scores else 0
    best_dim = max(selected_dims, key=lambda d: scores[m].get(d, 0))
    with col:
        color = MODEL_COLORS.get(m, "#888")
        st.markdown(f"""
        <div class="metric-card" style="border-left-color:{color}">
          <div class="metric-value" style="color:{color}">{avg:.1f}</div>
          <div class="metric-label">{m.upper()} · 综合均分</div>
          <div style="color:#64748b;font-size:0.75rem;margin-top:0.3rem">
            强项：{DIMENSION_LABELS.get(best_dim, best_dim)}
          </div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ── Radar chart ───────────────────────────────────────────────────────────────

col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("🕸️ 雷达图对比")

    categories = [DIMENSION_LABELS.get(d, d) for d in selected_dims]
    categories_closed = categories + [categories[0]]

    fig = go.Figure()
    for m in selected_models:
        if m not in scores:
            continue
        values = [scores[m].get(d, 0) for d in selected_dims]
        values_closed = values + [values[0]]
        color = MODEL_COLORS.get(m, "#888888")

        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor=_hex_to_rgba(color, 0.2),
            line=dict(color=color, width=2.5),
            name=m,
            hovertemplate="%{theta}: %{r:.1f}/10<extra>" + m + "</extra>",
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 10], tickfont=dict(size=10, color="#94a3b8"), gridcolor="#334155"),
            angularaxis=dict(tickfont=dict(size=13, color="#e2e8f0"), gridcolor="#334155"),
            bgcolor="#1e293b",
        ),
        showlegend=True,
        legend=dict(font=dict(color="#e2e8f0", size=12), bgcolor="rgba(30,41,59,0.27)"),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        height=420,
        margin=dict(l=60, r=60, t=30, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🏆 综合排行榜")
    ranking = []
    for m in selected_models:
        if m not in scores:
            continue
        dim_scores = [scores[m].get(d, 0) for d in selected_dims]
        avg = sum(dim_scores) / len(dim_scores) if dim_scores else 0
        ranking.append({"模型": m, "综合均分": avg})

    ranking.sort(key=lambda x: x["综合均分"], reverse=True)
    medals = ["🥇", "🥈", "🥉"] + [""] * 10

    for i, item in enumerate(ranking):
        color = MODEL_COLORS.get(item["模型"], "#888")
        st.markdown(f"""
        <div style="background:#1e293b;padding:0.75rem;border-radius:8px;
                    margin-bottom:0.5rem;display:flex;align-items:center;
                    border-left:3px solid {color}">
          <span style="font-size:1.5rem;margin-right:0.75rem">{medals[i]}</span>
          <div>
            <div style="color:#e2e8f0;font-weight:600">{item['模型'].upper()}</div>
            <div style="color:{color};font-size:1.2rem;font-weight:700">{item['综合均分']:.1f}<span style="color:#64748b;font-size:0.8rem">/10</span></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ── Heatmap / score table ──────────────────────────────────────────────────────

st.subheader("📈 维度得分热力图")

score_data = {}
for m in selected_models:
    if m not in scores:
        continue
    score_data[m] = {DIMENSION_LABELS.get(d, d): scores[m].get(d, 0) for d in selected_dims}

df = pd.DataFrame(score_data).T
df.index.name = "模型"

fig_heatmap = go.Figure(data=go.Heatmap(
    z=df.values,
    x=df.columns.tolist(),
    y=df.index.tolist(),
    colorscale="RdYlGn",
    zmin=0, zmax=10,
    text=df.values.round(1),
    texttemplate="%{text}",
    textfont={"size": 14, "color": "white"},
    hoverongaps=False,
    colorbar=dict(title="Score", tickfont=dict(color="#e2e8f0"), titlefont=dict(color="#e2e8f0")),
))
fig_heatmap.update_layout(
    paper_bgcolor="#0f172a",
    plot_bgcolor="#0f172a",
    height=200 + 60 * len(selected_models),
    xaxis=dict(tickfont=dict(color="#e2e8f0", size=12)),
    yaxis=dict(tickfont=dict(color="#e2e8f0", size=13)),
    margin=dict(l=80, r=40, t=20, b=60),
)
st.plotly_chart(fig_heatmap, use_container_width=True)

st.divider()

# ── Bar chart per dimension ────────────────────────────────────────────────────

st.subheader("📊 各维度得分对比")
fig_bar = go.Figure()

for m in selected_models:
    if m not in scores:
        continue
    values = [scores[m].get(d, 0) for d in selected_dims]
    color = MODEL_COLORS.get(m, "#888")
    fig_bar.add_trace(go.Bar(
        name=m,
        x=[DIMENSION_LABELS.get(d, d) for d in selected_dims],
        y=values,
        marker_color=color,
        text=[f"{v:.1f}" for v in values],
        textposition="outside",
    ))

fig_bar.update_layout(
    barmode="group",
    paper_bgcolor="#0f172a",
    plot_bgcolor="#0f172a",
    font=dict(color="#e2e8f0"),
    legend=dict(bgcolor="rgba(30,41,59,0.27)", font=dict(color="#e2e8f0")),
    yaxis=dict(range=[0, 11], gridcolor="#334155"),
    xaxis=dict(gridcolor="#334155"),
    height=380,
    margin=dict(l=40, r=40, t=20, b=60),
)
st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# ── Detail table ──────────────────────────────────────────────────────────────

st.subheader("📋 详细评分数据")

rows = []
for m in selected_models:
    if m not in scores:
        continue
    row = {"模型": m}
    for d in selected_dims:
        row[DIMENSION_LABELS.get(d, d)] = scores[m].get(d, 0)
    dim_vals = [scores[m].get(d, 0) for d in selected_dims]
    row["综合均分"] = round(sum(dim_vals) / len(dim_vals), 2)
    rows.append(row)

df_display = pd.DataFrame(rows).sort_values("综合均分", ascending=False)

def color_score(val):
    if isinstance(val, float):
        if val >= 8:
            return "color: #34d399; font-weight: bold"
        elif val >= 6:
            return "color: #fbbf24"
        else:
            return "color: #f87171"
    return ""

st.dataframe(
    df_display.style.applymap(color_score, subset=[c for c in df_display.columns if c != "模型"]),
    use_container_width=True,
    height=200,
)

# ── Report generation ─────────────────────────────────────────────────────────

st.divider()
st.subheader("📄 生成报告")

col_md, col_html = st.columns(2)
with col_md:
    if st.button("生成 Markdown 报告", use_container_width=True):
        from llm_eval.reporter import Reporter
        reporter = Reporter(results)
        path = reporter.generate_markdown()
        st.success(f"报告已生成：{path.name}")
        st.download_button(
            "下载 Markdown 报告",
            data=path.read_text(encoding="utf-8"),
            file_name=path.name,
            mime="text/markdown",
        )

with col_html:
    if st.button("生成 HTML 报告", use_container_width=True):
        from llm_eval.reporter import Reporter
        reporter = Reporter(results)
        path = reporter.generate_html()
        st.success(f"报告已生成：{path.name}")
        st.download_button(
            "下载 HTML 报告",
            data=path.read_bytes(),
            file_name=path.name,
            mime="text/html",
        )

# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption("🤖 LLM-Eval-Toolkit v0.1.0 · 作者：Yan Biao · 支持 DeepSeek / Qwen / GPT-4o / Claude")
