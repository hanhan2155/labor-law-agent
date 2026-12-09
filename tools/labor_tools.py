"""劳动法规垂直业务工具集。

包含三个确定性业务工具：
1. search_law_kb：检索本地 SQLite 劳动法规知识库
2. calc_compensation：精确计算离职经济补偿(N/N+1/2N)、加班费及未签合同双倍工资差额
3. check_contract_risk：扫描实习协议或劳动合同中的常见“霸王条款”并给出依据与建议
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from db.database import fetch_all_contract_rules
from tools.rag import search_laws


def _to_float(value: Any, field_name: str, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"参数 {field_name} 必须是有效数字") from exc
    if num < 0 or math.isnan(num) or math.isinf(num):
        raise ValueError(f"参数 {field_name} 不能为负数或非法数值")
    return num


def search_law_kb(args: Dict[str, Any]) -> Dict[str, Any]:
    """检索本地 SQLite 劳动法规知识库，返回真实法条原文与条号。"""
    query = str(args.get("query", "")).strip()
    if not query:
        raise ValueError("query 不能为空")
    top_k = int(args.get("top_k", 3) or 3)
    top_k = max(1, min(top_k, 5))
    category = args.get("category")
    db_path = args.get("_db_path")
    return search_laws(query=query, top_k=top_k, category=category, db_path=db_path)


def _calc_n_factor(total_months: float) -> float:
    """《劳动合同法》第 47 条工龄折算：满半年不满一年按 1，不满半年按 0.5。"""
    if total_months <= 0:
        return 0.0
    full_years = int(total_months // 12)
    rem_months = total_months - full_years * 12
    if rem_months == 0:
        return float(full_years)
    if rem_months < 6:
        return full_years + 0.5
    return float(full_years + 1)


def calc_compensation(args: Dict[str, Any]) -> Dict[str, Any]:
    """计算劳动法相关金额（离职补偿/赔偿金、加班费、未签书面合同双倍工资差额）。"""
    mode = str(args.get("mode", "severance")).strip().lower()
    monthly_salary = _to_float(args.get("monthly_salary"), "monthly_salary")
    if monthly_salary <= 0:
        raise ValueError("monthly_salary（月薪）必须大于 0")

    if mode == "severance":
        work_years = _to_float(args.get("work_years"), "work_years", 0.0)
        work_months = _to_float(args.get("work_months"), "work_months", 0.0)
        total_months = work_years * 12 + work_months
        if total_months <= 0:
            raise ValueError("请提供大于 0 的工作年限（work_years 或 work_months）")

        reason = str(args.get("reason", "normal_n")).strip().lower()
        n_factor = _calc_n_factor(total_months)

        if reason in ("normal_n", "n", "协商解除", "合法辞退"):
            amount = round(monthly_salary * n_factor, 2)
            formula = f"N × 月薪 = {n_factor} × {monthly_salary:.2f} = {amount:.2f} 元"
            law_ref = "《劳动合同法》第46条、第47条"
            label = "经济补偿金（N）"
        elif reason in ("n_plus_1", "n+1", "未提前30天通知"):
            amount = round(monthly_salary * (n_factor + 1), 2)
            formula = f"(N + 1) × 月薪 = ({n_factor} + 1) × {monthly_salary:.2f} = {amount:.2f} 元"
            law_ref = "《劳动合同法》第40条、第47条"
            label = "经济补偿金 + 代通知金（N+1）"
        elif reason in ("illegal_2n", "2n", "违法辞退", "无故辞退"):
            amount = round(monthly_salary * n_factor * 2, 2)
            formula = f"2N × 月薪 = 2 × {n_factor} × {monthly_salary:.2f} = {amount:.2f} 元"
            law_ref = "《劳动合同法》第47条、第87条"
            label = "违法解除赔偿金（2N）"
        else:
            raise ValueError("reason 仅支持 normal_n / n_plus_1 / illegal_2n")

        return {
            "mode": "severance",
            "label": label,
            "monthly_salary": monthly_salary,
            "total_months": round(total_months, 2),
            "n_factor": n_factor,
            "amount_cny": amount,
            "formula": formula,
            "law_ref": law_ref,
            "note": "若月薪高于当地上年度职工月平均工资三倍，法定补偿基数按三倍社平封顶且年限最高计12年。",
        }

    if mode == "overtime":
        weekday_h = _to_float(args.get("weekday_hours"), "weekday_hours", 0.0)
        weekend_h = _to_float(args.get("weekend_hours"), "weekend_hours", 0.0)
        holiday_h = _to_float(args.get("holiday_hours"), "holiday_hours", 0.0)
        if weekday_h + weekend_h + holiday_h <= 0:
            raise ValueError("请至少提供一项大于 0 的加班小时数")

        hourly_wage = monthly_salary / 21.75 / 8.0
        weekday_pay = round(hourly_wage * 1.5 * weekday_h, 2)
        weekend_pay = round(hourly_wage * 2.0 * weekend_h, 2)
        holiday_pay = round(hourly_wage * 3.0 * holiday_h, 2)
        total = round(weekday_pay + weekend_pay + holiday_pay, 2)
        return {
            "mode": "overtime",
            "label": "法定加班费",
            "monthly_salary": monthly_salary,
            "hourly_wage": round(hourly_wage, 2),
            "breakdown": {
                "平时加班(1.5倍)": weekday_pay,
                "周末加班(2倍)": weekend_pay,
                "法定节假日加班(3倍)": holiday_pay,
            },
            "amount_cny": total,
            "formula": f"时薪({hourly_wage:.2f})×(1.5×{weekday_h} + 2×{weekend_h} + 3×{holiday_h}) = {total:.2f} 元",
            "law_ref": "《劳动法》第44条（月计薪天数按 21.75 天折算）",
        }

    if mode == "double_wage":
        unsigned_months = _to_float(args.get("unsigned_months"), "unsigned_months", 0.0)
        if unsigned_months <= 1:
            return {
                "mode": "double_wage",
                "label": "未签书面劳动合同二倍工资差额",
                "payable_months": 0,
                "amount_cny": 0.0,
                "formula": "入职未满 1 个月仍在法定签约宽限期内，暂不产生二倍工资差额。",
                "law_ref": "《劳动合同法》第10条、第82条",
            }
        payable_months = min(11.0, round(unsigned_months - 1.0, 2))
        amount = round(monthly_salary * payable_months, 2)
        return {
            "mode": "double_wage",
            "label": "未签书面劳动合同二倍工资差额",
            "monthly_salary": monthly_salary,
            "unsigned_months": unsigned_months,
            "payable_months": payable_months,
            "amount_cny": amount,
            "formula": f"可主张差额月数({payable_months}个月，最多11个月) × 月薪({monthly_salary:.2f}) = {amount:.2f} 元",
            "law_ref": "《劳动合同法》第82条",
        }

    raise ValueError("不支持的 mode，请使用 severance / overtime / double_wage")


def check_contract_risk(args: Dict[str, Any]) -> Dict[str, Any]:
    """扫描实习协议或劳动合同文本，识别常见霸王条款与高危风险点。"""
    text = str(args.get("contract_text", "")).strip()
    if not text:
        raise ValueError("contract_text 不能为空")

    db_path = args.get("_db_path")
    rules = fetch_all_contract_rules(db_path=db_path)

    findings: List[Dict[str, Any]] = []
    for rule in rules:
        matched_keywords = [kw for kw in rule["trigger_keywords"] if kw in text]
        if matched_keywords:
            findings.append(
                {
                    "rule_name": rule["rule_name"],
                    "risk_level": rule["risk_level"],
                    "matched_keywords": matched_keywords,
                    "law_ref": rule["law_ref"],
                    "advice": rule["advice"],
                }
            )

    high_count = sum(1 for f in findings if f["risk_level"] == "高")
    medium_count = sum(1 for f in findings if f["risk_level"] == "中")

    return {
        "scanned_length": len(text),
        "risk_count": len(findings),
        "high_risk_count": high_count,
        "medium_risk_count": medium_count,
        "findings": findings,
        "summary": (
            f"共检出 {len(findings)} 项风险条款（高风险 {high_count} 项、中风险 {medium_count} 项）。"
            if findings
            else "未在给定片段中匹配到预设的常见高危霸王条款，建议结合完整合同上下文人工复核。"
        ),
    }
