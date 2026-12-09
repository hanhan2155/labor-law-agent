"""工具层注册表与默认业务工具组装。

保留课程项目骨架的 Tool / ToolRegistry / ToolError 接口，
在此基础上注册职法通三个垂直业务工具：
- search_law_kb：本地 SQLite 劳动法规检索
- calc_compensation：经济补偿 / 赔偿金 / 加班费 / 未签合同双倍工资计算
- check_contract_risk：实习协议与劳动合同霸王条款排查
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional


class ToolError(RuntimeError):
    """工具执行失败（参数不对、外部接口挂了等）。"""


class Tool:
    """一个可被智能体调用的工具。"""

    def __init__(
        self,
        func: Callable[[Dict[str, Any]], Any],
        name: str,
        description: str,
        parameters: Dict[str, Any],
    ) -> None:
        self.func = func
        self.name = name
        self.description = description
        self.parameters = parameters

    def __call__(self, args: Dict[str, Any]) -> Any:
        try:
            return self.func(args)
        except Exception as exc:  # 工具出错不应该让整个智能体崩
            raise ToolError(f"工具 {self.name} 执行失败：{exc}") from exc

    def to_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册表。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(
        self,
        func: Callable[[Dict[str, Any]], Any],
        name: Optional[str] = None,
        description: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> Callable:
        """注册一个工具。"""
        tool = Tool(
            func=func,
            name=name or func.__name__,
            description=description or (func.__doc__ or "").strip(),
            parameters=parameters or {"type": "object", "properties": {}},
        )
        self._tools[tool.name] = tool
        return func

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def all(self) -> List[Tool]:
        return list(self._tools.values())

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def call(self, name: str, args: Optional[Dict[str, Any]] = None) -> str:
        """调用工具，返回给模型看的 JSON 文本。"""
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps(
                {"error": f"工具 {name} 不存在", "available": self.names()},
                ensure_ascii=False,
            )
        try:
            result = tool(args or {})
        except ToolError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)


def build_default_registry() -> ToolRegistry:
    """构造默认业务工具注册表。"""
    from tools.labor_tools import calc_compensation, check_contract_risk, search_law_kb

    registry = ToolRegistry()

    registry.register(
        search_law_kb,
        name="search_law_kb",
        description=(
            "检索本地 SQLite 劳动法规知识库，获取《劳动法》《劳动合同法》及大学生实习规定的真实原文。"
            "凡涉及法律依据、辞退合法性、试用期、社保、加班、三方协议、实习权益时必须优先调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "用户的核心法律问题或关键词，例如 '试用期无故辞退'、'未签合同双倍工资'",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回最相关法条数量，默认 3，最大 5",
                },
                "category": {
                    "type": "string",
                    "description": "可选分类过滤，如 试用期 / 辞退解雇 / 经济补偿 / 加班与工时 / 在校实习",
                },
            },
            "required": ["query"],
        },
    )

    registry.register(
        calc_compensation,
        name="calc_compensation",
        description=(
            "精确计算劳动法相关金额。支持三种模式："
            "severance（离职补偿N/代通知金N+1/违法辞退赔偿2N）、"
            "overtime（平时1.5倍/周末2倍/节假日3倍加班费）、"
            "double_wage（未签书面劳动合同二倍工资差额）。凡涉及金额核算必须调用本工具，严禁口算。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["severance", "overtime", "double_wage"],
                    "description": "计算模式：severance / overtime / double_wage",
                },
                "monthly_salary": {
                    "type": "number",
                    "description": "月薪（人民币元），必须大于 0",
                },
                "work_years": {
                    "type": "number",
                    "description": "工作整年数（severance 模式可用，与 work_months 累加）",
                },
                "work_months": {
                    "type": "number",
                    "description": "工作月数（severance 模式可用，例如 1 年 8 个月可传 work_years=1, work_months=8）",
                },
                "reason": {
                    "type": "string",
                    "enum": ["normal_n", "n_plus_1", "illegal_2n"],
                    "description": "离职补偿类型：normal_n(经济补偿N)、n_plus_1(N+1)、illegal_2n(违法辞退2N)",
                },
                "weekday_hours": {
                    "type": "number",
                    "description": "平时加班小时数（overtime 模式）",
                },
                "weekend_hours": {
                    "type": "number",
                    "description": "周末未补休加班小时数（overtime 模式）",
                },
                "holiday_hours": {
                    "type": "number",
                    "description": "法定节假日加班小时数（overtime 模式）",
                },
                "unsigned_months": {
                    "type": "number",
                    "description": "入职后未签书面合同的总月数（double_wage 模式）",
                },
            },
            "required": ["mode", "monthly_salary"],
        },
    )

    registry.register(
        check_contract_risk,
        name="check_contract_risk",
        description=(
            "扫描用户粘贴的实习协议或劳动合同片段，基于 SQLite 风险规则库识别霸王条款（如试用期不交社保、"
            "离职扣工资、扣押身份证、滥用违约金等），返回风险等级、法律依据和修改建议。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "contract_text": {
                    "type": "string",
                    "description": "需要排查风险的实习协议或劳动合同原文片段",
                },
            },
            "required": ["contract_text"],
        },
    )

    return registry
