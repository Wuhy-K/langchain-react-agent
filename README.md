# 招聘 JD 知识库问答与分析报告 Agent

基于 [LangChain-ReAct-Agent](https://github.com/lhh737/LangChain-ReAct-Agent) 改造的个人求职方向项目：把原来的“扫地机器人客服”替换为 **招聘 JD 知识库问答 / 技能匹配 / 岗位对比 / 分析报告 Agent**。

项目面向 AI 应用 / 大模型应用 / RAG 实习岗位，强调 **本地 CPU 可运行、离线可演示、引用可追溯、评测可复现**。

作者 GitHub：[Wuhy-K](https://github.com/Wuhy-K) ｜ 仓库地址：[Wuhy-K/langchain-react-agent](https://github.com/Wuhy-K/langchain-react-agent)

## 核心亮点

- **个人真实数据**：13 条真实招聘 JD（2026-12-20 采集快照，方向分布：数据分析 5 / 数据开发 2 / AI 5 / BI 1）+ 3 份个人求职文档，切片为 87 个带来源 ID 的知识片段。
- **离线优先的混合检索**：中文 TF-IDF 字符 n-gram 关键词检索；配置 OpenAI 兼容 Embedding 后启用向量检索 + RRF 融合；岗位编号、章节、方向、技能等轻量规则重排。
- **LangChain ReAct Agent**：规则意图路由（知识问答 / 匹配分析 / 岗位对比 / 分析报告）+ `create_agent` + `dynamic_prompt` 动态切换提示词 + 工具调用监控。
- **引用溯源**：检索与工具结果统一携带 `[来源: JD-R23#1]` / `[来源: DOC-xxx#1]`，回答生成后校验引用 ID、剔除编造来源并补来源清单；前端可展开查看原文片段、得分与规则加分。
- **报告数字有依据**：技能覆盖率、出勤统计、个人匹配度、待补齐技能等由 Python 工具计算，LLM 只负责组织和表达，避免编造数字。
- **DeepSeek / OpenAI 兼容 + 离线回退**：配置 API Key 使用大模型；未配置或调用失败时自动回退到抽取式回答与规则报告。
- **最小评测与测试**：17 条检索评测问题计算 Hit@K、MRR，并支持规则重排消融；pytest 覆盖数据、检索、引用、路由、离线/在线 Agent 与异常回退。

## 界面展示

以下截图来自真实 DeepSeek 在线模式运行结果：

<table>
  <tr>
    <td width="50%"><img src="assets/demo_qa_sources.png" alt="知识库问答与引用来源" /><br /><sub>知识库问答：意图识别、回答内容与引用来源列表</sub></td>
    <td width="50%"><img src="assets/demo_match_analysis.png" alt="R23 匹配分析" /><br /><sub>匹配分析：匹配度、已具备 / 待补齐技能与风险提示</sub></td>
  </tr>
  <tr>
    <td><img src="assets/demo_match_sources.png" alt="引用来源明细" /><br /><sub>引用来源明细：每条结论可展开核对原始 JD 片段</sub></td>
    <td><img src="assets/demo_agent_trace.png" alt="Agent 执行轨迹" /><br /><sub>Agent 执行轨迹：展示意图路由、工具调用与引用校验结果</sub></td>
  </tr>
</table>

## 技术架构

```mermaid
flowchart TD
    U["Streamlit 界面"] --> R["规则意图路由<br/>qa / match / compare / report"]
    R --> P["dynamic_prompt<br/>动态切换提示词"]
    P --> A["LangChain ReAct Agent"]
    A --> T["工具集<br/>检索 / 岗位详情 / 匹配 / 对比 / 报告统计"]
    T --> KB["JD 知识库<br/>13 条真实 JD + 3 份求职文档 → 87 个片段"]
    KB --> S["TF-IDF 关键词检索"]
    KB --> D["可选 Embedding 向量检索"]
    S --> F["RRF 融合 + 规则重排"]
    D --> F
    F --> C["引用校验与来源清单"]
    A -->|无 Key / 调用失败| O["离线回退：抽取式回答 + 规则报告"]
    O --> C
    C --> U
```

## 数据与切片

- `data/jobs.csv`：13 条真实 JD，字段包含岗位编号、方向、出勤、学历、岗位职责、任职要求、风险提示。
- `data/knowledge/`：个人求职定位与项目规划、长沙 JD 技能词频报告、BOSS 油猴脚本说明。
- 每个 JD 按“岗位职责 / 任职要求”分节切片，片段 ID 形如 `JD-R23#4`；每个片段自带岗位标题、方向、出勤、风险提示等头部信息，便于独立检索和引用。
- 求职文档按段落切片，片段 ID 形如 `DOC-长沙JD词频报告#1`。

## Agent 与工具

| 意图 | 触发示例 | 提示词 | 主要工具 |
| --- | --- | --- | --- |
| `qa` 知识库问答 | “AI 方向岗位需要哪些能力？” | `prompts/qa_prompt.txt` | `search_jd_knowledge` |
| `match` 匹配分析 | “R23 我还差什么？” | `prompts/analyze_prompt.txt` | `analyze_job_match`、`search_jd_knowledge` |
| `compare` 岗位对比 | “对比 R23 和 R18” | `prompts/analyze_prompt.txt` | `compare_jobs` |
| `report` 分析报告 | “生成长沙数据类实习 JD 分析报告” | `prompts/report_prompt.txt` | `build_market_report_data`、`search_jd_knowledge` |

工具列表：

- `search_jd_knowledge(query, top_k)`：检索知识库并返回带来源 ID 的片段。
- `get_job_detail(job_id)`：按编号返回 JD 详情与来源。
- `analyze_job_match(job_id)`：基于 29 项技能规则计算匹配度、已具备、待补齐。
- `compare_jobs(job_id_a, job_id_b)`：对比两个岗位的共同要求与差异要求。
- `build_market_report_data(direction, top_n)`：计算技能排行、方向重点、出勤统计、个人匹配度、待补齐技能与风险岗位。

离线回退不依赖大模型：路由后直接调用相同底层函数，返回带引用的抽取式回答或规则报告。

## 快速开始

环境要求：Python 3.10+，本地 CPU 即可。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 可选：配置大模型；不配置也可离线运行
copy .env.example .env

# 启动 Streamlit Demo
python -m streamlit run app.py
```

> 如果 `streamlit run app.py` 报 `ModuleNotFoundError: No module named 'streamlit.cli'`，说明本机存在旧版入口脚本，直接使用 `python -m streamlit run app.py` 即可。

### 配置并验证 API

1. 复制模板并编辑 `.env`：

```powershell
Copy-Item .env.example .env
notepad .env
```

2. 在 `.env` 中只填写自己的 Key，例如 `DEEPSEEK_API_KEY=sk-你的真实Key`，保存。不要把 Key 写进代码或发到聊天里。
3. 运行连接检查：

```powershell
python scripts/check_api.py
# 可选：同时验证模型是否支持工具调用（ReAct Agent 必需）
python scripts/check_api.py --tool-check
```

成功时输出类似：

```text
API 配置：deepseek / deepseek-chat / https://api.deepseek.com/v1
连接成功（850 ms）：API连接成功
```

验证通过后重启 `streamlit run app.py`，侧边栏“生成模式”应显示 `deepseek:deepseek-chat`。

启动后可直接点击侧边栏示例问题，或输入：

- `AI 方向岗位需要哪些能力？`
- `R23 我还差什么？`
- `对比 R23 和 R18`
- `生成长沙数据类实习 JD 分析报告`

### 评测与测试

```bash
python evaluation/evaluate_retrieval.py --ablation
python -m pytest -q
```

## 模型配置

编辑 `.env`（参考 `.env.example`）：

| 场景 | 需要配置 | 默认模型 / 地址 |
| --- | --- | --- |
| DeepSeek（推荐，低成本） | `DEEPSEEK_API_KEY` | `deepseek-chat` / `https://api.deepseek.com/v1` |
| OpenAI | `OPENAI_API_KEY`，建议同时设置 `LLM_PROVIDER=openai` | `gpt-4o-mini` / `https://api.openai.com/v1` |
| 其他 OpenAI 兼容接口 | `LLM_PROVIDER=openai_compatible`、`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` | 按配置 |
| 可选向量检索 | `EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL` | `text-embedding-3-small` |

说明：

- 未设置任何 LLM Key，或 Agent 调用异常时，自动回退到离线模式，页面会显示当前模式。
- DeepSeek Key 只用于对话模型；向量检索默认关闭，仅使用 TF-IDF。配置 Embedding 后自动变为 `hybrid` 混合检索。
- 不要把真实 Key 提交到仓库，`.env` 已在 `.gitignore` 中。

## 评测结果

当前离线配置：13 条 JD + 3 份文档，87 个片段，17 条人工评测问题；使用 `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), sublinear_tf=True)`。

| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR |
| --- | --- | --- | --- | --- |
| 仅关键词检索（关闭规则重排） | 70.6% | 94.1% | 100.0% | 0.838 |
| 关键词检索 + 规则重排 | **94.1%** | **100.0%** | **100.0%** | **0.971** |

- 测试：`python -m pytest -q` → `18 passed`。
- 说明：评测集规模较小、语料仅 13 条 JD，结果用于验证链路与改造效果，不代表真实线上效果；规则重排通过岗位编号精确匹配、章节匹配、方向匹配和技能重合实现。

## 目录结构

```text
langchain-react-agent/
├── app.py                         # Streamlit 交互 Demo
├── agent/
│   ├── react_agent.py             # ReAct Agent、引用校验、异常回退
│   ├── router.py                  # 规则意图路由
│   ├── offline.py                 # 离线抽取式回答与规则报告
│   ├── analysis.py                # 匹配 / 对比 / 报告统计底层逻辑
│   └── tools/
│       ├── agent_tools.py         # LangChain 工具定义
│       └── middleware.py          # 工具日志、动态提示词切换
├── rag/
│   ├── loader.py                  # JD / 文档加载与切片
│   ├── retriever.py               # TF-IDF + 可选向量 + RRF + 规则重排
│   ├── citations.py               # 引用提取、校验与来源排序
│   ├── skills.py                  # 29 项技能规则与匹配逻辑
│   └── rag_service.py             # 检索、上下文格式化、抽取式回答
├── model/
│   ├── factory.py                 # DeepSeek / OpenAI 兼容模型工厂
│   ├── api_client.py              # call_llm / 连接检查封装
│   └── embedding_client.py        # 可选 Embedding 客户端
├── scripts/
│   └── check_api.py               # API 连通性与工具调用检查脚本
├── prompts/                       # QA / 分析 / 报告提示词
├── config/                        # 模型、检索、画像、提示词配置
├── data/                          # 个人 JD 与求职文档
├── assets/                        # README 使用的真实运行截图
├── evaluation/                    # 评测集与评测脚本
├── tests/                         # pytest 测试
├── requirements.txt
└── README.md
```

## 面试可讲点

1. **为什么去掉 Chroma / DashScope**：原项目依赖较重的向量库和绑定厂商的模型；13 条 JD 的规模下，TF-IDF + 可选向量接口 + 规则重排更轻、更易本地复现，也保留升级为向量检索的接口。
2. **为什么不是“全交给大模型”**：检索、匹配度、技能覆盖率、出勤统计由确定性代码完成，LLM 只做归纳表达，引用和数字都能回溯到片段。
3. **如何验证有效**：17 条评测问题计算 Hit@K / MRR，并做规则重排消融；pytest 覆盖离线与在线工具调用链路，在线链路用脚本化假模型验证，避免测试依赖真实 API。
4. **如何防止编造引用**：回答生成后只保留工具实际返回过的来源 ID，剔除未知引用，并补全来源清单。
5. **离线与在线一致性**：意图路由、工具底层函数、引用格式在在线与离线模式共用，离线不是另一个 Demo，而是同一链路的降级路径。

## 已知限制

- 语料是 13 条 JD 快照，结论只代表小样本；真实投递前需人工核对届别、出勤和岗位是否仍开放。
- 技能匹配是关键词规则，同义表述可能漏判；匹配度不代表真实录用概率。
- TF-IDF 对同义改写能力有限；配置 Embedding 后可改善，但本仓库未附带真实 Embedding Key 的线上评测结果。
- 真实 DeepSeek / OpenAI 接口需要在 `.env` 中填写自己的 Key 后验证；仓库只提供配置、脚本化假模型测试与失败回退机制。

## License

MIT，保留原作者版权声明，见 [LICENSE](./LICENSE)。
