"""业务工具与轻量 RAG 检索单元测试（无需真实 API Key）。"""

from __future__ import annotations

import json

import pytest

from tools import ToolError, build_default_registry
from tools.labor_tools import calc_compensation, check_contract_risk, search_law_kb


def test_registry_has_expected_tools():
    registry = build_default_registry()
    names = registry.names()
    assert "search_law_kb" in names
    assert "calc_compensation" in names
    assert "check_contract_risk" in names


def test_search_law_kb_hit_and_miss(tmp_path):
    db_file = str(tmp_path / "rag.db")
    hit_res = search_law_kb({"query": "月薪6000工作一年八个月无故辞退赔偿2N", "_db_path": db_file})
    assert hit_res["hit"] is True
    assert len(hit_res["matches"]) >= 1
    article_nos = [m["article_no"] for m in hit_res["matches"]]
    assert any(no in ("第四十七条", "第八十七条") for no in article_nos)

    # 库外冷门法律问题应返回 hit=False，触发防幻觉拒答
    miss_res = search_law_kb({"query": "深海采矿倾倒废弃物海洋环境保护法罚款上限", "_db_path": db_file})
    assert miss_res["hit"] is False
    assert miss_res["matches"] == []


def test_calc_compensation_severance():
    # 1 年 8 个月按 N=2 算，违法辞退 2N = 4 个月工资 = 24000
    res = calc_compensation(
        {
            "mode": "severance",
            "monthly_salary": 6000,
            "work_years": 1,
            "work_months": 8,
            "reason": "illegal_2n",
        }
    )
    assert res["n_factor"] == 2.0
    assert res["amount_cny"] == 24000.0

    # 不满半年按 0.5 算，N+1 = 1.5 个月
    res2 = calc_compensation(
        {
            "mode": "severance",
            "monthly_salary": 8000,
            "work_months": 4,
            "reason": "n_plus_1",
        }
    )
    assert res2["n_factor"] == 0.5
    assert res2["amount_cny"] == 12000.0


def test_calc_compensation_overtime_and_double_wage():
    ot = calc_compensation(
        {
            "mode": "overtime",
            "monthly_salary": 8700,  # 8700 / 21.75 / 8 = 50 元/小时
            "weekday_hours": 4,
            "weekend_hours": 8,
            "holiday_hours": 0,
        }
    )
    assert ot["hourly_wage"] == 50.0
    assert ot["amount_cny"] == 50 * 1.5 * 4 + 50 * 2.0 * 8

    dw = calc_compensation(
        {
            "mode": "double_wage",
            "monthly_salary": 5000,
            "unsigned_months": 6,
        }
    )
    assert dw["payable_months"] == 5.0
    assert dw["amount_cny"] == 25000.0


def test_calc_compensation_invalid_args():
    with pytest.raises(ValueError):
        calc_compensation({"mode": "severance", "monthly_salary": -100, "work_years": 1})

    registry = build_default_registry()
    raw = registry.call("calc_compensation", {"mode": "severance", "monthly_salary": 0})
    parsed = json.loads(raw)
    assert "error" in parsed


def test_check_contract_risk(tmp_path):
    db_file = str(tmp_path / "rules.db")
    risky_contract = (
        "甲方规定试用期不交社保，且乙方提前离职需支付违约金5000元，"
        "入职需扣押身份证原件，员工自愿放弃加班费。"
    )
    res = check_contract_risk({"contract_text": risky_contract, "_db_path": db_file})
    assert res["risk_count"] >= 4
    assert res["high_risk_count"] >= 4

    safe_contract = "双方依法签订劳动合同，按月足额发放工资并依法缴纳五险一金。"
    safe_res = check_contract_risk({"contract_text": safe_contract, "_db_path": db_file})
    assert safe_res["risk_count"] == 0


def test_registry_unknown_tool():
    registry = build_default_registry()
    raw = registry.call("not_exist_tool", {})
    parsed = json.loads(raw)
    assert "error" in parsed
