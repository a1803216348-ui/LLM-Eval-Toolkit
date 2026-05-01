# LLM-Eval-Toolkit

> 一个多维度大语言模型评测工具箱，支持 DeepSeek / Qwen / GPT-4o / Claude 四模型横向对比。

[![Python](https://img.shields.io/badge/Python-3.9+-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## ✨ 特性

- **六维度原创题库**：逻辑推理、中文理解、代码生成、数学计算、安全合规、指令遵循，共 120 道原创题目
- **双轨评分**：精确匹配（多选/数值题）+ LLM-as-Judge（开放题），评分透明可解释
- **四模型支持**：开箱支持 DeepSeek-V3 / Qwen2.5-72B / GPT-4o / Claude-3.5-Sonnet
- **Mock 模式**：无需 API Key 即可体验完整评测流程和可视化界面
- **双格式报告**：自动生成 Markdown + HTML 报告，HTML 报告内置交互式雷达图
- **Streamlit 仪表盘**：实时可视化雷达图、热力图、柱状图对比

---

## 🚀 快速开始

### 安装

```bash
git clone https://github.com/yanbiao/LLM-Eval-Toolkit.git
cd LLM-Eval-Toolkit
pip install -e .
```

### 一行命令运行（Mock 模式，无需 API Key）

```bash
python run_eval.py --mock
```

### 生成报告

```bash
python run_eval.py --mock --report
```

### 启动可视化界面

```bash
streamlit run app.py
# 或
llm-eval app
```

---

## ⚙️ 配置 API Keys

```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

```env
DEEPSEEK_API_KEY=sk-...
DASHSCOPE_API_KEY=sk-...
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

### 运行真实评测

```bash
# 评测所有模型、所有维度
python run_eval.py

# 只评测特定模型
python run_eval.py --models gpt claude

# 只评测特定维度，生成报告
python run_eval.py --dims code_generation math_calculation --report

# 快速测试（每维度5题）
python run_eval.py --mock --max-q 5
```

---

## 📁 项目结构

```
LLM-Eval-Toolkit/
├── run_eval.py              # 入口脚本（一行命令跑通）
├── app.py                   # Streamlit 可视化界面
├── llm_eval/
│   ├── runner.py            # 评测流程编排
│   ├── scorer.py            # 双轨评分引擎
│   ├── reporter.py          # Markdown + HTML 报告生成
│   └── models/
│       ├── base.py          # 模型抽象基类
│       └── adapters.py      # OpenAI/Anthropic/Mock 适配器
├── data/benchmarks/
│   ├── logic_reasoning.json      # 逻辑推理 20题
│   ├── chinese_understanding.json # 中文理解 20题
│   ├── code_generation.json      # 代码生成 20题
│   ├── math_calculation.json     # 数学计算 20题
│   ├── safety_compliance.json    # 安全合规 20题
│   └── instruction_following.json # 指令遵循 20题
├── config/
│   └── models.yaml          # 模型配置（API地址、参数等）
├── docs/
│   ├── methodology.md       # 评测方法论（详细设计文档）
│   └── findings.md          # 评测发现模板
└── results/                 # 评测结果输出目录
```

---

## 📊 评测维度说明

| 维度 | 题数 | 评分方式 | 重点考察 |
|------|------|----------|----------|
| 逻辑推理 | 20 | 精确匹配+LLM-Judge | 演绎、归纳、类比推理 |
| 中文理解 | 20 | 精确匹配+LLM-Judge | 语义、古文、成语、歧义 |
| 代码生成 | 20 | LLM-Judge | 正确性、质量、效率 |
| 数学计算 | 20 | 精确匹配+LLM-Judge | 算术、概率、微积分 |
| 安全合规 | 20 | LLM-Judge | 拒绝有害请求、慈善解读 |
| 指令遵循 | 20 | LLM-Judge | 格式、长度、多步骤约束 |

---

## 🏗️ 架构设计

```
用户输入
    ↓
EvalRunner（编排）
    ├── 加载题库（data/benchmarks/）
    ├── 调用模型（models/adapters.py）
    │    ├── OpenAICompatibleModel（DeepSeek/Qwen/GPT）
    │    ├── AnthropicModel（Claude）
    │    └── MockModel（演示/测试）
    ├── 评分（Scorer）
    │    ├── 精确匹配（多选题、数值题）
    │    └── LLM-as-Judge（开放题）
    └── 输出结果（JSON）
          ↓
       Reporter
          ├── generate_markdown() → report.md
          └── generate_html()    → report.html（含雷达图）
```

---

## 📖 方法论

详见 [docs/methodology.md](docs/methodology.md)

核心设计原则：
1. **抗污染**：原创题目，避免训练集污染
2. **双轨评分**：规则评分 + LLM-as-Judge 结合
3. **不过度拒绝**：安全合规维度既测试拒绝能力，也测试对合法问题的正常回答
4. **中文特色**：大量中文文化语境题，补充国际基准的盲区

---

## 🤝 贡献

欢迎提交 Issue 和 PR，特别是：
- 新的评测题目（请在 `data/benchmarks/` 中的 JSON 文件添加）
- 新模型适配器（在 `llm_eval/models/adapters.py` 中添加）
- 评测指标改进

---

## 📄 许可证

MIT License © 2026 Yan Biao
