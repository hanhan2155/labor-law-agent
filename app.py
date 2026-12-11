"""职法通 · 大学生实习与就业劳动法规智能助手（Streamlit 前端）。

运行方式：
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import time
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
from tools.rights_toolkit import (  # noqa: E402
    build_document_context,
    export_plan_markdown,
    generate_rights_plan,
    list_dispute_types,
    render_document,
    to_plain_text,
)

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
    "🧭 维权清单与文书生成": (
        "我月薪 6000 元，2024 年 8 月入职，2026 年 10 月被公司无故辞退，只有主管口头通知、没有任何书面文件，"
        "也没给补偿。请帮我算清赔偿，再生成维权行动清单、证据清单和仲裁申请书草稿。"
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
st.caption(
    "本地 SQLite 法规检索（防幻觉）｜ 经济补偿与加班费精准核算 ｜ 实习协议霸王条款体检 ｜ 维权清单与文书草稿"
)

tab_chat, tab_rights, tab_db = st.tabs(
    ["💬 法规问答与合同体检", "🧭 维权行动落地", "📊 数据库与调用分析看板"]
)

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

# ---- 标签页 3：维权行动落地（第 4 个业务工具，纯本地规则引擎）----
with tab_rights:
    st.subheader("🧭 维权行动清单与文书草稿生成")
    st.caption(
        "输入纠纷类型即可生成「证据清单 + 维权步骤时间线 + 文书草稿」。"
        "本页由本地规则引擎 `generate_rights_plan` 计算，不调用大模型、不消耗 API 额度，断网也能演示。"
    )

    dispute_options = {item["name"]: item for item in list_dispute_types()}

    with st.form("rights_plan_form"):
        col_a, col_b = st.columns(2)
        dispute_name = col_a.selectbox(
            "① 纠纷类型", list(dispute_options.keys()), help="支持无故辞退、拖欠工资、试用期不交社保、未签合同、加班费、实习协议、押金扣押证件等"
        )
        city = col_b.text_input("所在城市（可选）", placeholder="如：南京，用于提示当地仲裁机构")
        applicant = col_a.text_input("你的姓名（可选，写入文书）", placeholder="如：方昊阳")
        company = col_b.text_input("公司 / 单位全称（可选）", placeholder="如：某某科技有限公司")
        position = col_b.text_input("岗位名称（可选）", placeholder="如：运营专员")
        salary = col_a.number_input("月工资（元，可选）", min_value=0.0, step=500.0, value=6000.0)
        claim_amount = col_b.number_input(
            "主张金额（元，可选）", min_value=0.0, step=500.0, help="可先在左侧对话页用赔偿计算器算出 2N，再填到这里；填写后会写入仲裁请求"
        )
        start_date = col_a.text_input(
            "入职日期（可选）", placeholder="如 2024-08-01（需手动输入，灰字仅为示例）"
        )
        end_date = col_b.text_input(
            "离职 / 纠纷发生日期（可选）", placeholder="如 2026-10-20（需手动输入，灰字仅为示例）"
        )
        facts = st.text_area(
            "事实经过（可选，填写后会替换文书中的通用表述）",
            height=90,
            placeholder="如：10 月 20 日主管口头通知我明天不用来上班，未出具书面通知，也未支付补偿。",
        )
        submitted = st.form_submit_button(
            "🚀 生成维权行动清单与文书草稿", type="primary", use_container_width=True
        )

    if submitted:
        started = time.perf_counter()
        try:
            plan = generate_rights_plan(
                {
                    "dispute_type": dispute_options[dispute_name]["id"],
                    "name": applicant,
                    "company": company,
                    "city": city,
                    "position": position,
                    "monthly_salary": salary or None,
                    "claim_amount": claim_amount or None,
                    "start_date": start_date,
                    "end_date": end_date,
                    "facts": facts,
                }
            )
            latency = round((time.perf_counter() - started) * 1000, 1)
            plan["_latency_ms"] = latency
            st.session_state.rights_plan = plan
            insert_query_log(
                {
                    "backend": "rule_engine",
                    "model": "rights_templates@1.0",
                    "question_preview": f"[维权清单] {dispute_name}",
                    "tools_used": ["generate_rights_plan"],
                    "hit_kb": True,
                    "latency_ms": int(round(latency)),
                    "estimated_tokens": 0,
                    "estimated_cost_cny": 0.0,
                    "status": "ok",
                }
            )
        except ValueError as exc:
            st.session_state.rights_plan = None
            st.error(f"生成失败：{exc}")

    plan = st.session_state.get("rights_plan")
    if plan:
        stats = plan["stats"]
        st.success(f"已生成「{plan['dispute_name']}」维权行动清单")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("证据条目", f"{stats['evidence_items']} 项", f"{stats['evidence_groups']} 个分组")
        k2.metric("维权步骤", f"{stats['timeline_steps']} 步", "协商 → 12333 → 仲裁 → 诉讼")
        k3.metric("可主张权利", f"{stats['claims']} 项", "含金额参考与法条依据")
        k4.metric("文书草稿", f"{stats['documents']} 份", ".md / .txt 可下载")
        st.caption(
            f"匹配方式：{plan['matched_by']}（{plan['matched_keyword']}）｜ "
            f"规则引擎耗时 {plan.get('_latency_ms', 0)} ms ｜ 大模型调用 0 次"
        )

        missing_labels = [
            label
            for key, label in (
                ("name", "姓名"),
                ("company", "单位全称"),
                ("start_date", "入职日期"),
                ("end_date", "离职 / 纠纷发生日期"),
                ("claim_amount", "主张金额"),
            )
            if not plan["profile"].get(key)
        ]
        if missing_labels:
            st.warning(
                "以下信息尚未填写，文书草稿中会以「（…）」占位，补齐后重新点一次「生成」即可自动写入："
                + "、".join(missing_labels)
            )

        st.markdown("#### ① 可以主张的权利")
        for idx, claim in enumerate(plan["claims"], start=1):
            st.markdown(f"{idx}. **{claim['item']}** ｜ 依据：{claim['basis']} ｜ 金额参考：{claim['amount_hint']}")

        st.markdown("#### ② 标准化证据清单（按分组逐项打勾收集）")
        for group in plan["evidence"]:
            with st.expander(
                f"【{group['priority']}】{group['group']}（{len(group['items'])} 项）", expanded=False
            ):
                for idx, item in enumerate(group["items"], start=1):
                    st.markdown(f"- [ ] {idx}. {item}")
                st.caption(f"为什么要收集：{group['why']}")

        st.markdown("#### ③ 维权步骤时间线")
        timeline_df = pd.DataFrame(
            [
                {
                    "步骤": step["step"],
                    "阶段": step["stage"],
                    "时间要求": step["timing"],
                    "对接渠道": step["channel"],
                    "关键动作": "；".join(step["actions"]),
                    "法律依据": step["law_ref"],
                    "阶段产出": step["output"],
                }
                for step in plan["timeline"]
            ]
        )
        st.dataframe(timeline_df, use_container_width=True, hide_index=True)

        col_law, col_tip = st.columns(2)
        with col_law:
            st.markdown("**核心法条**")
            for law in plan["key_laws"]:
                st.markdown(f"- **{law['law']}{law['article']}**：{law['point']}")
        with col_tip:
            st.markdown("**行动提示**")
            for tip in plan["tips"]:
                st.markdown(f"- {tip}")

        st.markdown("#### ④ 一键下载文书草稿（.md / .txt）")
        context = build_document_context(plan)
        if plan["documents"]:
            for doc in plan["documents"]:
                md_file = render_document(doc["doc_type"], context, fmt="md")
                txt_file = render_document(doc["doc_type"], context, fmt="txt")
                col_md, col_txt = st.columns(2)
                col_md.download_button(
                    f"⬇️ 下载《{doc['title']}》（.md）",
                    data=md_file["content"].encode("utf-8"),
                    file_name=md_file["filename"],
                    mime=md_file["mime"],
                    use_container_width=True,
                    key=f"dl_md_{doc['doc_type']}",
                )
                col_txt.download_button(
                    f"⬇️ 下载《{doc['title']}》（.txt）",
                    data=txt_file["content"].encode("utf-8"),
                    file_name=txt_file["filename"],
                    mime=txt_file["mime"],
                    use_container_width=True,
                    key=f"dl_txt_{doc['doc_type']}",
                )
        else:
            st.info(
                "该纠纷类型属于民事合同争议（在校实习一般不构成劳动关系），"
                "不生成劳动仲裁申请书，请下载下方完整方案用于与学校就业中心、单位协商或提起民事诉讼。"
            )

        plan_md = export_plan_markdown(plan)
        plan_txt = to_plain_text(plan_md["content"])
        col_plan_md, col_plan_txt = st.columns(2)
        col_plan_md.download_button(
            "📦 下载完整维权方案（.md）",
            data=plan_md["content"].encode("utf-8"),
            file_name=plan_md["filename"],
            mime=plan_md["mime"],
            use_container_width=True,
            key="dl_plan_md",
        )
        col_plan_txt.download_button(
            "📦 下载完整维权方案（.txt）",
            data=plan_txt.encode("utf-8"),
            file_name=plan_md["filename"].replace(".md", ".txt"),
            mime="text/plain; charset=utf-8",
            use_container_width=True,
            key="dl_plan_txt",
        )

        st.warning(plan["disclaimer"])
    else:
        st.info(
            "填写上方表单后点击生成：系统会输出标准化证据清单、协商→12333→劳动仲裁的步骤时间线，"
            "以及可直接编辑提交的《工资催告函》《劳动仲裁申请书》草稿。"
        )
