"""Streamlit demo for the JD knowledge-base QA and analysis report agent."""

import json

import streamlit as st

from agent.react_agent import ReactAgent

st.set_page_config(page_title="JD 智析 · 招聘 JD 知识库 Agent", layout="wide")

EXAMPLES = [
    "AI 方向岗位需要哪些能力？",
    "R23 我还差什么？",
    "对比 R23 和 R18",
    "生成长沙数据类实习 JD 分析报告",
    "R22 AI后端开发实习生对 LangChain、RAG 和 Docker 有什么要求？",
]


@st.cache_resource
def get_agent() -> ReactAgent:
    return ReactAgent()


def render_sources(result: dict) -> None:
    sources = result.get("sources") or []
    if not sources:
        return
    cited_ids = set(result.get("cited_ids") or [])
    cited_count = sum(1 for source in sources if source.get("id") in cited_ids)
    with st.expander(f"引用来源（共 {len(sources)} 条，已引用 {cited_count} 条）", expanded=False):
        for source in sources:
            is_cited = source.get("id") in cited_ids
            score = source.get("score")
            score_text = f"综合分 {score:.3f}" if isinstance(score, (int, float)) else "精确/规则匹配"
            boosts = "、".join(source.get("boosts") or []) or "无"
            label = "已引用" if is_cited else "候选"
            title = f"**{source['id']}** · {source.get('title', '')}"
            if source.get("section"):
                title += f" · {source['section']}"
            st.markdown(f"{title}  \n`{label}` · `{source.get('kind', '')}` · {score_text} · 规则加分：{boosts}")
            text = source.get("text", "")
            st.write(text[:420] + ("…" if len(text) > 420 else ""))


def render_trace(result: dict) -> None:
    trace = result.get("trace") or []
    if not trace:
        return
    with st.expander("Agent 执行轨迹", expanded=False):
        for step in trace:
            step_type = step.get("type")
            if step_type == "route":
                st.markdown(
                    f"**意图路由**：`{step.get('intent_label', step.get('intent'))}`"
                    f" ｜ 方向：`{step.get('direction') or '全部'}`"
                    f" ｜ 岗位编号：`{', '.join(step.get('job_ids') or []) or '无'}`"
                )
            elif step_type == "tool_call":
                args = json.dumps(step.get("args", {}), ensure_ascii=False)
                st.code(f"{step.get('name')}({args})", language="text")
            elif step_type == "tool_result":
                st.caption(f"↳ {step.get('name', 'tool')} 返回来源 {step.get('source_count', 0)} 个")
            elif step_type == "llm_error":
                st.warning(f"LLM 调用失败，已回退离线模式：{step.get('error')}")
            elif step_type == "final":
                st.caption(f"引用校验完成：有效引用 {len(step.get('cited_ids') or [])} 个")


def render_assistant(content: str, result: dict | None) -> None:
    if not result:
        st.markdown(content)
        return
    st.caption(
        f"意图：{result.get('intent_label', result.get('intent'))} ｜ "
        f"模式：{result.get('mode')} ｜ 耗时：{result.get('elapsed_ms', 0)} ms"
    )
    st.markdown(content)
    render_sources(result)
    render_trace(result)


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None

    agent = get_agent()
    stats = agent.service.stats()

    with st.sidebar:
        st.header("运行状态")
        st.markdown(f"**生成模式**：`{agent.mode}`")
        if agent.mode == "offline":
            st.info("当前未配置 LLM Key，使用离线检索与规则报告。复制 .env.example 为 .env 并填写 DEEPSEEK_API_KEY 后可启用 ReAct Agent。")
        st.caption(f"检索后端：{stats['retrieval_backend']}（未配置 Embedding Key 时使用 TF-IDF）")

        st.divider()
        st.subheader("知识库")
        col_a, col_b = st.columns(2)
        col_a.metric("真实 JD", stats["jobs"])
        col_b.metric("知识片段", stats["chunks"])
        col_a.metric("求职文档", stats["documents"])
        col_b.metric("技能规则", stats["skills"])
        direction_text = " / ".join(f"{name} {count}" for name, count in stats["directions"].items())
        st.caption(f"方向分布：{direction_text}")

        st.divider()
        st.subheader("示例问题")
        for index, example in enumerate(EXAMPLES):
            if st.button(example, use_container_width=True, key=f"example_{index}"):
                st.session_state["pending_prompt"] = example

        st.divider()
        if st.button("清空对话", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["pending_prompt"] = None

    st.title("JD 智析 · 招聘 JD 知识库问答与分析报告 Agent")
    st.caption(
        "LangChain ReAct Agent ｜ 意图路由 + 动态提示词 ｜ 混合检索与规则重排 ｜ 引用溯源 ｜ DeepSeek / OpenAI 兼容接口 ｜ 离线可演示"
    )

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_assistant(message["content"], message.get("result"))
            else:
                st.markdown(message["content"])

    typed_prompt = st.chat_input("输入问题：JD 要求 / 技能匹配 / 岗位对比 / 生成分析报告")
    pending_prompt = st.session_state.pop("pending_prompt", None)
    prompt = typed_prompt or pending_prompt

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Agent 正在检索资料并组织答案..."):
                result = agent.ask(prompt)
            result_dict = result.to_dict()
            render_assistant(result.answer, result_dict)

        st.session_state["messages"].append({
            "role": "assistant",
            "content": result.answer,
            "result": result_dict,
        })


if __name__ == "__main__":
    main()
