"""维权行动清单与文书草稿生成模块单元测试（纯本地规则引擎，无需真实 API Key）。

覆盖：工具注册、纠纷类型识别（id / 口语别名）、证据清单与时间线输出、
文书草稿 .md / .txt 渲染与占位符填充、模板库完整性、非法入参拦截。
"""

from __future__ import annotations

import json

import pytest

from tools import build_default_registry
from tools.rights_toolkit import (
    build_document_context,
    export_plan_markdown,
    generate_rights_plan,
    list_dispute_types,
    load_rights_templates,
    match_dispute,
    render_document,
    to_plain_text,
)


def test_registry_registers_rights_tool():
    registry = build_default_registry()
    assert "generate_rights_plan" in registry.names()
    schema = registry.get("generate_rights_plan").to_schema()["function"]
    assert schema["name"] == "generate_rights_plan"
    assert schema["parameters"]["required"] == ["dispute_type"]


def test_generate_plan_by_id():
    plan = generate_rights_plan({"dispute_type": "illegal_dismissal"})
    assert plan["dispute_id"] == "illegal_dismissal"
    assert plan["matched_by"] == "id"
    assert plan["stats"]["evidence_groups"] >= 4
    assert plan["stats"]["evidence_items"] >= 10
    assert plan["stats"]["timeline_steps"] >= 5
    assert [doc["title"] for doc in plan["documents"]] == ["工资催告函", "劳动仲裁申请书"]
    assert plan["key_laws"] and plan["tips"] and plan["next_action"]

    # 使用默认事实模板时，入职日期在事实段只应出现一次（避免“申请人于X入职…又于X入职”重复）
    plan2 = generate_rights_plan(
        {"dispute_type": "试用期不交社保", "name": "测试同学", "start_date": "2024-08-01"}
    )
    md2 = render_document("arbitration_application", build_document_context(plan2))["content"]
    fact_line = next(line for line in md2.splitlines() if line.startswith("申请人于"))
    assert fact_line.count("2024-08-01") == 1
    assert plan2["facts"].endswith("。")


def test_generate_plan_by_alias():
    cases = {
        "公司一直拖着不发工资，已经三个月了": "unpaid_wages",
        "公司说试用期不交社保，转正才给缴": "probation_no_social_insurance",
        "入职半年了公司还没签劳动合同": "no_written_contract",
        "天天996还不给加班费": "overtime_unpaid",
        "入职要交押金还扣押身份证": "deposit_and_id",
    }
    for text, expected in cases.items():
        plan = generate_rights_plan({"dispute_type": text})
        assert plan["dispute_id"] == expected, text
        assert plan["matched_by"] == "alias"


def test_unknown_dispute_raises_with_options():
    with pytest.raises(ValueError) as exc_info:
        match_dispute("公司不给我发年终奖")
    message = str(exc_info.value)
    assert "无法识别纠纷类型" in message
    assert "无故辞退" in message


def test_invalid_amount_rejected():
    with pytest.raises(ValueError):
        generate_rights_plan({"dispute_type": "拖欠工资", "monthly_salary": -100})
    with pytest.raises(ValueError):
        generate_rights_plan({"dispute_type": "拖欠工资", "claim_amount": "不是数字"})

    # 金额允许带千分位、￥符号与“元”后缀
    plan = generate_rights_plan({"dispute_type": "拖欠工资", "claim_amount": "￥12,500元"})
    assert plan["profile"]["claim_amount"] == "12,500.00"


def test_render_document_md_and_txt():
    plan = generate_rights_plan(
        {
            "dispute_type": "无故辞退",
            "name": "测试同学",
            "company": "某某科技有限公司",
            "city": "南京",
            "monthly_salary": 6000,
            "claim_amount": 24000,
            "start_date": "2024-08-01",
            "end_date": "2026-10-20",
            "today": "2026-12-11",
        }
    )
    context = build_document_context(plan)

    md = render_document("arbitration_application", context, fmt="md")
    assert md["filename"].endswith(".md")
    assert md["filename"].startswith("劳动仲裁申请书_测试同学_")
    assert "测试同学" in md["content"]
    assert "某某科技有限公司" in md["content"]
    assert "{" not in md["content"]
    assert "## 二、仲裁请求" in md["content"]
    # 用户填写的主张金额与入职/离职日期必须真实写入仲裁请求与事实段
    assert "金额：人民币 24,000.00 元" in md["content"]
    assert "2024-08-01" in md["content"]
    assert "2026-10-20" in md["content"]
    assert "（入职日期）" not in md["content"]
    assert "（离职或纠纷发生日期）" not in md["content"]
    # 城市未带“市”时应自动补全，保证仲裁机构名称规范
    assert "南京市劳动人事争议仲裁委员会" in md["content"]

    txt = render_document("arbitration_application", context, fmt="txt")
    assert txt["filename"].endswith(".txt")
    assert "##" not in txt["content"]
    assert "**" not in txt["content"]
    assert "劳动争议仲裁不收费" in txt["content"]

    # 未知文书类型应明确报错
    with pytest.raises(ValueError):
        render_document("not_exist_doc", context)


def test_plan_markdown_has_three_sections():
    plan = generate_rights_plan({"dispute_type": "试用期不交社保", "name": "测试同学"})
    md = export_plan_markdown(plan)["content"]
    assert "维权行动方案" in md
    assert "三、证据清单" in md
    assert "四、维权步骤与时间线" in md
    assert "五、核心法条" in md
    assert "12333" in md
    assert "{" not in md


def test_to_plain_text_strips_markup():
    plain = to_plain_text("# 标题\n\n## 小节\n\n- **要点**：内容\n\n> 提示")
    assert "#" not in plain
    assert "**" not in plain
    assert "要点：内容" in plain
    assert "标题" in plain


def test_templates_integrity():
    data = load_rights_templates()
    documents = data["documents"]
    disputes = data["disputes"]
    assert len(disputes) >= 7

    for dispute in disputes:
        assert len(dispute.get("aliases", [])) >= 3, dispute["id"]
        assert len(dispute.get("evidence", [])) >= 4, dispute["id"]
        assert len(dispute.get("timeline", [])) >= 5, dispute["id"]
        assert len(dispute.get("claims", [])) >= 3, dispute["id"]
        assert len(dispute.get("key_laws", [])) >= 3, dispute["id"]
        for doc_type in dispute.get("documents", []):
            assert doc_type in documents, f"{dispute['id']} 引用了不存在的文书 {doc_type}"

    # 在校实习不构成劳动关系，不应产出劳动仲裁申请书草稿
    internship = next(item for item in disputes if item["id"] == "internship_agreement")
    assert internship["documents"] == []
    assert list_dispute_types()  # 前端下拉框数据源可用


def test_registry_call_returns_json_and_friendly_error():
    registry = build_default_registry()
    raw = registry.call("generate_rights_plan", {"dispute_type": "拖欠工资", "name": "测试同学"})
    parsed = json.loads(raw)
    assert parsed["dispute_id"] == "unpaid_wages"
    assert parsed["stats"]["documents"] >= 1

    bad = json.loads(registry.call("generate_rights_plan", {"dispute_type": "外星人入侵"}))
    assert "error" in bad
    assert "无法识别纠纷类型" in bad["error"]
