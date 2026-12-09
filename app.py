"""职法通 · 大学生实习与就业劳动法规智能助手（Streamlit 前端）。

运行方式：
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

# 保证可以直接从项目根目录导入本地包
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.core import AgentConfig, AgentError, AgentResult, build_agent, load_dotenv  # noqa: E402
from db.database import (  # noqa: E402
    fetch_all_contract_rules,
    fetch_all_laws,
    get_recent_logs,
    get_usage_stats,
    init_db,
    insert_query_log,
    reset_knowledge_base,
)
from tools import build_default_registry  # noqa: E402

load_dotenv()
init_db()

st.set_page_config(
    page_title="职法通 · 大学生实习与就业劳动法规助手",
    page_icon="⚖️",
    layout="wide",
)

DEMO_PROMPTS = {
    "📌 试用期辞退合法性": (
        "我和公司签了两年劳动合同，试用期两个月，干了一个月主管口头说我不合适让我明天不用来了，也不给任何补偿，这合法吗？"
    ),
    "💰 违法辞退 2N 赔偿核算": (
        "我月薪 6000 元，在公司工作了 1 年零 8 个月，公司没有任何合法理由强行辞退我，能主张多少赔偿金？请给出法条和计算过程。"
    ),
    "📄 霸王条款实习协议体检": (
        "请帮我审查下面这段实习/入职协议有哪些风险：\n"
        "1. 试用期三个月内公司不缴纳社保，转正后再统一参保；\n"
        "2. 员工提前离职需支付违约金 5000 元，且离职扣半个月工资作为交接保证；\n"
        "3. 入职需扣押身份证原件核验一周，且员工自愿放弃加班费。"
    ),
    "🛡️ 库外问题防幻觉测试": (
        "请问《海洋环境保护法》第 88 条关于深海采矿倾倒废弃物的罚款上限是多少？"
    ),
}

# ---- 侧边栏配置 ----
with st.sidebar:
    st.title("⚖️ 职法通配置")
    st.caption("基于 ModelScope-Agent + DashScope + SQLite")

    backend = st.selectbox(
        "智能体后端",
        ["openai_compat", "ms_agent"],
        help="openai_compat：DashScope OpenAI 兼容端点 + 自管 Function Calling（依赖少，推荐演示）；"
        "ms_agent：ModelScope-Agent 框架（需安装 ms-agent）",
    )
    model_name = st.selectbox(
        "推理模型",
        ["qwen-max", "qwen-plus", "qwen-turbo"],
        index=0,
    )
    temperature = st.slider("温度（越低越严谨）", min_value=0.0, max_value=0.8, value=0.2, step=0.1)

    cfg_preview = AgentConfig(model=model_name, temperature=temperature)
    if cfg_preview.missing_key():
        st.error("未检测到有效 DASHSCOPE_API_KEY，请在 .env 中配置。")
    else:
        st.success("DASHSCOPE_API_KEY 已就绪（已脱敏隐藏）")

    st.divider()
    st.subheader("已注册业务工具")
    registry_preview = build_default_registry()
    for tool_name in registry_preview.names():
        st.code(tool_name, language="text")

    if st.button("清空当前对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---- 会话状态与智能体初始化 ----
if "messages" not in st.session_state:
    st.session_state.messages = []

agent_sig = (backend, model_name, temperature)
if "agent" not in st.session_state or st.session_state.get("_agent_sig") != agent_sig:
    try:
        config = AgentConfig(model=model_name, temperature=temperature)
        st.session_state.agent = build_agent(
            backend=backend,
            config=config,
            registry=build_default_registry(),
        )
        st.session_state._agent_sig = agent_sig
        st.session_state.agent_init_error = None
    except Exception as exc:  # noqa: BLE001
        st.session_state.agent = None
        st.session_state.agent_init_error = str(exc)


def _render_trace_details(meta: Dict[str, Any]) -> None:
    """渲染单次问答的可观测指标与工具调用轨迹。"""
    tools_str = ", ".join(meta.get("tools_used", [])) or "未调用工具"
    st.caption(
        f"耗时 {meta.get('latency_ms', 0)} ms ｜ 工具：{tools_str} ｜ "
        f"估算 Token：{meta.get('estimated_tokens', 0)} ｜ "
        f"估算费用：¥{meta.get('estimated_cost_cny', 0.0):.5f}"
    )

    traces = meta.get("tool_traces", [])
    if traces:
        with st.expander(f"🔍 查看工具调用轨迹（共 {len(traces)} 次）", expanded=False):
            for idx, trace in enumerate(traces, start=1):
                st.markdown(f"**步骤 {idx}：`{trace['tool_name']}`**")
                st.json({"参数": trace["arguments"], "返回": trace["parsed_result"] or trace["result_preview"]})

    cited = meta.get("cited_laws", [])
    if cited:
        with st.expander(f"📎 本次检索命中的法规依据（{len(cited)} 条）", expanded=False):
            for law in cited:
                st.markdown(
                    f"- **《{law['law_name']}》{law['article_no']}**（相关度 `{law['score']}`）：{law['content']}"
                )


def _handle_user_prompt(prompt: str) -> None:
    clean_prompt = prompt.strip()
    if not clean_prompt:
        st.warning("请输入有效的问题内容。")
        return
    if len(clean_prompt) > 2000:
        st.warning("单次输入请控制在 2000 字以内，如需审查长合同请分段粘贴。")
        return

    st.session_state.messages.append({"role": "user", "content": clean_prompt})
    agent = st.session_state.get("agent")
    if agent is None:
        err_msg = st.session_state.get("agent_init_error") or "智能体未初始化，请检查配置。"
        st.session_state.messages.append({"role": "assistant", "content": f"初始化失败：{err_msg}"})
        return

    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    try:
        with st.spinner("正在检索 SQLite 法规库并调用工具推理…"):
            result: AgentResult = agent.ask_with_trace(clean_prompt, history=history_payload)

        meta = {
            "latency_ms": result.latency_ms,
            "tools_used": result.tools_used,
            "estimated_tokens": result.estimated_tokens,
            "estimated_cost_cny": result.estimated_cost_cny,
            "hit_kb": result.hit_kb,
            "cited_laws": result.cited_laws,
            "tool_traces": [
                {
                    "tool_name": t.tool_name,
                    "arguments": t.arguments,
                    "result_preview": t.result_preview,
                    "parsed_result": t.parsed_result,
                }
                for t in result.tool_traces
            ],
        }
        st.session_state.messages.append(
            {"role": "assistant", "content": result.answer, "meta": meta}
        )
        insert_query_log(
            {
                "backend": result.backend,
                "model": result.model,
                "question_preview": clean_prompt,
                "tools_used": result.tools_used,
                "hit_kb": result.hit_kb,
                "latency_ms": result.latency_ms,
                "estimated_tokens": result.estimated_tokens,
                "estimated_cost_cny": result.estimated_cost_cny,
                "status": "ok",
            }
        )
    except AgentError as exc:
        insert_query_log(
            {
                "backend": backend,
                "model": model_name,
                "question_preview": clean_prompt,
                "tools_used": [],
                "hit_kb": False,
                "latency_ms": 0,
                "estimated_tokens": 0,
                "estimated_cost_cny": 0.0,
                "status": "error",
            }
        )
        st.session_state.messages.append({"role": "assistant", "content": f"⚠️ 运行失败：{exc}"})
    except Exception as exc:  # noqa: BLE001
        st.session_state.messages.append({"role": "assistant", "content": f"⚠️ 意外错误：{exc}"})


# ---- 主页面标题与双标签页 ----
st.title("⚖️ 职法通 · 大学生实习与就业劳动法规助手")
st.caption("本地 SQLite 法规检索（防幻觉）｜ 经济补偿与加班费精准核算 ｜ 实习协议霸王条款体检")

tab_chat, tab_db = st.tabs(["💬 法规问答与合同体检", "📊 数据库与调用分析看板"])

with tab_chat:
    st.markdown("**快捷演示场景（点击直接发起实时推理）：**")
    cols = st.columns(len(DEMO_PROMPTS))
    pending_prompt = None
    for col, (label, sample_text) in zip(cols, DEMO_PROMPTS.items()):
        if col.button(label, use_container_width=True):
            pending_prompt = sample_text

    with st.expander("📂 上传纯文本合同片段（.txt）一键体检", expanded=False):
        uploaded = st.file_uploader("选择不超过 2000 字的 .txt 合同/协议片段", type=["txt"])
        if uploaded is not None:
            raw_text = uploaded.read().decode("utf-8", errors="ignore").strip()
            st.text_area("文件内容预览", value=raw_text[:1000], height=120, disabled=True)
            if st.button("开始体检这份协议", type="primary"):
                pending_prompt = f"请帮我审查下面这份实习/劳动协议的法律风险并给出修改建议：\n{raw_text[:1800]}"

    st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_trace_details(msg["meta"])

    user_input = st.chat_input("输入劳动法问题、薪资工龄计算或粘贴合同条款…")
    if pending_prompt:
        _handle_user_prompt(pending_prompt)
        st.rerun()
    elif user_input:
        _handle_user_prompt(user_input)
        st.rerun()

with tab_db:
    stats = get_usage_stats()
    st.subheader("运行监控与成本统计（SQLite `query_logs` 实时聚合）")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("收录法规条文", f"{stats['law_count']} 条", f"风险规则 {stats['rule_count']} 项")
    k2.metric("累计问答次数", f"{stats['total_queries']} 次", f"成功 {stats['ok_queries']} 次")
    k3.metric("平均响应耗时", f"{stats['avg_latency_ms']} ms", f"法条命中率 {stats['kb_hit_rate']}%")
    k4.metric("累计估算成本", f"¥{stats['total_cost_cny']:.5f}", f"总 Token {stats['total_tokens']}")

    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.markdown("**各业务工具调用分布**")
        if stats["tool_counts"]:
            tool_df = pd.DataFrame(
                [{"工具名称": k, "调用次数": v} for k, v in stats["tool_counts"].items()]
            ).set_index("工具名称")
            st.bar_chart(tool_df)
        else:
            st.info("暂无工具调用记录，在左侧对话页发起提问后将自动记录。")

    with col_right:
        st.markdown("**最近 20 条脱敏问答审计日志**")
        logs = get_recent_logs(limit=20)
        if logs:
            logs_df = pd.DataFrame(logs)[
                ["created_at", "backend", "model", "question_preview", "tools_used", "latency_ms", "estimated_cost_cny", "status"]
            ]
            logs_df.columns = ["时间", "后端", "模型", "问题摘要", "调用工具", "耗时(ms)", "估算费用(元)", "状态"]
            st.dataframe(logs_df, use_container_width=True, hide_index=True)
        else:
            st.info("暂无日志记录。")

    st.divider()
    st.subheader("SQLite 法规与合同规则库浏览器")
    all_laws = fetch_all_laws()
    categories = ["全部"] + sorted({item["category"] for item in all_laws})
    col_filter, col_btn = st.columns([3, 1])
    selected_cat = col_filter.selectbox("按法规分类筛选", categories)
    if col_btn.button("🔄 从 JSON 重建知识库", use_container_width=True):
        res = reset_knowledge_base()
        st.success(f"已刷新 SQLite 知识库：法条 {res['laws_loaded']} 条，合同规则 {res['rules_loaded']} 条。")
        st.rerun()

    filtered_laws = fetch_all_laws(category=selected_cat)
    laws_df = pd.DataFrame(filtered_laws)[["id", "law_name", "article_no", "category", "content"]]
    laws_df.columns = ["ID", "法规名称", "条号", "分类", "条文内容"]
    st.dataframe(laws_df, use_container_width=True, hide_index=True)

    with st.expander("查看内置合同霸王条款风险规则表（SQLite `contract_rules`）", expanded=False):
        rules = fetch_all_contract_rules()
        rules_df = pd.DataFrame(
            [
                {
                    "风险项": r["rule_name"],
                    "风险等级": r["risk_level"],
                    "触发关键词数": len(r["trigger_keywords"]),
                    "依据法条": r["law_ref"],
                    "修改建议": r["advice"],
                }
                for r in rules
            ]
        )
        st.dataframe(rules_df, use_container_width=True, hide_index=True)
