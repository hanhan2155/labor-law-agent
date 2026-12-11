"""维权行动清单与文书草稿生成模块（第 4 个业务工具）。

设计目标（与主链路完全解耦）：
- 只读取本地 `data/rights_templates.json`，不依赖任何外部网络或大模型，纯规则引擎即可出结果；
- 输入纠纷类型（如无故辞退、拖欠工资、试用期不交社保），输出三件事：
  1. 标准化证据清单（按“劳动关系 / 工资标准 / 事实证据 / 催告记录”分组，标注必需与加分）；
  2. 维权步骤时间线（书面协商 → 12333 / 劳动监察 → 劳动仲裁 → 诉讼与执行）；
  3. 可直接下载的《工资催告函》《劳动仲裁申请书》文书草稿（.md / .txt）。
- 与 `search_law_kb`（查法条）、`calc_compensation`（算金额）串联，形成
  “查 → 算 → 审 → 维权落地”的完整闭环。

作者：方昊阳（202408384206）
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_PATH = PROJECT_ROOT / "data" / "rights_templates.json"

# 占位符缺省值：用户没填也能生成一份可读草稿，把待补信息显式标出来
PLACEHOLDER_DEFAULTS: Dict[str, str] = {
    "name": "（申请人姓名）",
    "gender": "（性别）",
    "birth_date": "（出生日期）",
    "id_no": "（公民身份号码）",
    "address": "（联系地址）",
    "contact": "（联系电话）",
    "company": "（用人单位全称）",
    "company_code": "（统一社会信用代码）",
    "company_address": "（单位注册地址）",
    "company_phone": "（单位联系电话）",
    "legal_rep": "（法定代表人）",
    "position": "（岗位名称）",
    "salary": "（月工资）",
    "start_date": "（入职日期）",
    "end_date": "（离职或纠纷发生日期）",
    "period": "工资",
    "claim_amount": "（主张金额）",
    "claim_detail": "（请按月份列明欠付金额）",
    "bank_name": "（开户银行）",
    "bank_account": "（银行账号）",
    "city": "（所在城市）",
    "claim_1": "（仲裁请求一）",
    "claim_2": "（仲裁请求二）",
    "claim_3": "（仲裁请求三）",
    "claim_list": "（仲裁请求）",
    "evidence_list": "（证据清单）",
    "timeline_list": "（维权步骤）",
    "law_list": "（核心法条）",
    "tip_list": "（行动提示）",
    "dispute_facts": "（请补充事实经过：入职时间、岗位、工资、纠纷发生经过与沟通过程）",
    "dispute_name": "（纠纷类型）",
    "laws_short": "相关",
    "disclaimer": "本方案仅供普法参考，不构成正式法律意见。",
}

_CACHE: Dict[str, Any] = {}


# ---------------------------------------------------------------- 模板加载
def load_rights_templates(path: Optional[str] = None) -> Dict[str, Any]:
    """读取维权模板库（带进程内缓存，模板文件很小）。"""
    key = str(path or TEMPLATES_PATH)
    if key not in _CACHE:
        target = Path(key)
        if not target.exists():
            raise FileNotFoundError(f"未找到维权模板库：{target}")
        _CACHE[key] = json.loads(target.read_text(encoding="utf-8"))
    return _CACHE[key]


def list_dispute_types(path: Optional[str] = None) -> List[Dict[str, str]]:
    """返回可选的纠纷类型清单，供前端下拉框与错误提示使用。"""
    data = load_rights_templates(path)
    return [
        {"id": item["id"], "name": item["name"], "one_line": item.get("one_line", "")}
        for item in data.get("disputes", [])
    ]


# ---------------------------------------------------------------- 输入解析
def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _positive_number(value: Any, field_name: str) -> Optional[float]:
    """把月薪 / 金额等宽松输入转成正数；空值返回 None，非法值直接报错。"""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    else:
        raw = re.sub(r"[,\s，¥￥元]", "", str(value))
        try:
            num = float(raw)
        except ValueError as exc:
            raise ValueError(f"参数 {field_name} 必须是数字（如 6000 或 6000.00）") from exc
    if num <= 0:
        raise ValueError(f"参数 {field_name} 必须大于 0")
    return num


def _format_money(value: Optional[float]) -> str:
    return f"{value:,.2f}" if value is not None else PLACEHOLDER_DEFAULTS["claim_amount"]


def match_dispute(dispute_type: str, path: Optional[str] = None) -> Dict[str, Any]:
    """把用户口语化的纠纷描述匹配到模板；命中不了就抛出带选项的友好错误。"""
    text = _clean_text(dispute_type)
    data = load_rights_templates(path)
    disputes = data.get("disputes", [])
    if not text:
        raise ValueError(
            "dispute_type 不能为空，可选纠纷类型：" + "、".join(item["name"] for item in disputes)
        )

    lowered = text.lower()
    # 1) id / 名称精确命中
    for item in disputes:
        if lowered == item["id"].lower() or text == item["name"]:
            return {"template": item, "matched_by": "id", "matched_keyword": item["id"]}

    # 2) 别名包含匹配：取命中的最长别名，避免“辞退”这类短词抢占
    best: Optional[Dict[str, Any]] = None
    for item in disputes:
        for alias in item.get("aliases", []):
            if alias and alias in text:
                if best is None or len(alias) > len(best["matched_keyword"]):
                    best = {"template": item, "matched_by": "alias", "matched_keyword": alias}
    if best is not None:
        return best

    raise ValueError(
        f"无法识别纠纷类型「{text}」，当前支持：" + "、".join(item["name"] for item in disputes)
    )


# ---------------------------------------------------------------- 内容渲染
def _number_claims(claims: List[Dict[str, str]], claim_amount: Optional[float] = None) -> str:
    """编号渲染仲裁请求；带 amount_from=claim_amount 标记的请求会写入用户主张的具体金额。"""
    lines = []
    for idx, claim in enumerate(claims, start=1):
        notes = []
        if claim.get("basis"):
            notes.append(f"依据：{claim['basis']}")
        if claim.get("amount_from") == "claim_amount" and claim_amount:
            notes.append(f"金额：人民币 {claim_amount:,.2f} 元")
        elif claim.get("amount_hint"):
            notes.append(f"金额参考：{claim['amount_hint']}")
        suffix = f"（{'；'.join(notes)}）" if notes else ""
        lines.append(f"{idx}. {claim.get('item', '')}{suffix}")
    return "\n".join(lines)


def _format_salary(value: Optional[float]) -> str:
    """整数金额不带小数，非整数保留两位，读起来更接近真实文书。"""
    if value is None:
        return ""
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def _normalize_city(value: Any) -> str:
    """补全行政区划后缀，避免生成「南京劳动人事争议仲裁委员会」这类不规范机构名。"""
    city = _clean_text(value)
    if not city:
        return ""
    if city.endswith(("市", "省", "区", "县", "自治州", "盟", "旗")):
        return city
    return f"{city}市"


def _render_evidence(evidence: List[Dict[str, Any]]) -> str:
    blocks = []
    for group in evidence:
        items = "；".join(group.get("items", []))
        why = group.get("why", "")
        priority = group.get("priority", "必需")
        blocks.append(
            f"- **【{priority}】{group.get('group', '证据')}**：{items}\n"
            f"  - 为什么需要：{why}"
        )
    return "\n".join(blocks)


def _render_timeline(timeline: List[Dict[str, Any]]) -> str:
    blocks = []
    for step in timeline:
        actions = "；".join(step.get("actions", []))
        blocks.append(
            f"{step.get('step', 1)}. **{step.get('stage', '')}**（{step.get('timing', '')}，"
            f"渠道：{step.get('channel', '')}）\n"
            f"   - 关键动作：{actions}\n"
            f"   - 法律依据：{step.get('law_ref', '')}\n"
            f"   - 阶段产出：{step.get('output', '')}"
        )
    return "\n".join(blocks)


def _render_laws(laws: List[Dict[str, str]]) -> str:
    return "\n".join(
        f"- **{law.get('law', '')}{law.get('article', '')}**：{law.get('point', '')}" for law in laws
    )


def _render_tips(tips: List[str]) -> str:
    return "\n".join(f"- {tip}" for tip in tips) or "- （暂无）"


def _fill(text: str, context: Dict[str, str]) -> str:
    """把 {key} 占位符替换成真实值；未提供的键用缺省提示，保证草稿始终可读。"""
    def _replace(match: "re.Match[str]") -> str:
        key = match.group(1)
        value = context.get(key)
        if value is None or str(value).strip() == "":
            value = PLACEHOLDER_DEFAULTS.get(key, f"（{key}）")
        return str(value)

    return re.sub(r"\{(\w+)\}", _replace, text)


def build_document_context(plan: Dict[str, Any]) -> Dict[str, str]:
    """由方案结果构造文书渲染上下文（供工具与前端共用）。"""
    profile = plan.get("profile", {})
    context = {key: value for key, value in profile.items() if value not in (None, "")}
    context.update(
        {
            "dispute_name": plan.get("dispute_name", ""),
            "claim_list": _number_claims(plan.get("claims", []), plan.get("claim_amount_value")),
            "evidence_list": _render_evidence(plan.get("evidence", [])),
            "timeline_list": _render_timeline(plan.get("timeline", [])),
            "law_list": _render_laws(plan.get("key_laws", [])),
            "tip_list": _render_tips(plan.get("tips", [])),
            "disclaimer": plan.get("disclaimer", ""),
            "laws_short": plan.get("laws_short", ""),
            "dispute_facts": plan.get("facts", ""),
            "today": plan.get("generated_at", date.today().isoformat()),
        }
    )
    # 仲裁请求逐条单列，便于申请书正文直接引用
    claims = plan.get("claims", [])
    for idx, claim in enumerate(claims, start=1):
        context[f"claim_{idx}"] = claim.get("item", "")
    return context


def to_plain_text(text: str) -> str:
    """把轻量 Markdown 草稿转成纯文本（保留段落结构，去掉标记符号）。"""
    lines = []
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.lstrip()
        if stripped.startswith("# "):
            line = stripped[2:].strip()
        elif stripped.startswith("## "):
            line = stripped[3:].strip()
        elif stripped.startswith("> "):
            line = stripped[2:].strip()
        line = line.replace("**", "").replace("`", "")
        lines.append(line)
    return "\n".join(lines).strip() + "\n"


def _safe_filename_part(value: str) -> str:
    cleaned = unicodedata.normalize("NFKC", value)
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "", cleaned)
    return cleaned[:20]


def render_document(
    doc_type: str,
    context: Dict[str, str],
    fmt: str = "md",
    path: Optional[str] = None,
) -> Dict[str, str]:
    """渲染单份文书草稿，返回文件名、内容与 MIME，供 Streamlit 下载按钮直接使用。"""
    data = load_rights_templates(path)
    documents = data.get("documents", {})
    if doc_type not in documents:
        raise ValueError(f"未知文书类型：{doc_type}（可选：{'、'.join(documents.keys())}）")

    template = documents[doc_type]
    filled = _fill(template.get("body", ""), context)
    fmt = (fmt or "md").lower()
    if fmt == "txt":
        content, ext, mime = to_plain_text(filled), ".txt", "text/plain; charset=utf-8"
    else:
        content, ext, mime = filled.strip() + "\n", ".md", "text/markdown; charset=utf-8"

    name_part = _safe_filename_part(context.get("name", ""))
    theme_part = _safe_filename_part(context.get("dispute_name", ""))
    stamp = _safe_filename_part(context.get("today", ""))
    parts = [template.get("title", doc_type)]
    if name_part and not name_part.startswith("（"):
        parts.append(name_part)
    elif theme_part and doc_type == "rights_plan":
        parts.append(theme_part)
    if stamp:
        parts.append(stamp)
    return {
        "doc_type": doc_type,
        "title": template.get("title", doc_type),
        "law_ref": template.get("law_ref", ""),
        "format": fmt,
        "filename": "_".join(parts) + ext,
        "content": content,
        "mime": mime,
    }


# ---------------------------------------------------------------- 主工具
def generate_rights_plan(args: Dict[str, Any]) -> Dict[str, Any]:
    """生成维权行动清单、证据清单、时间线与文书草稿（纯本地规则引擎，无需大模型）。"""
    matched = match_dispute(_clean_text(args.get("dispute_type")), path=args.get("_templates_path"))
    template = matched["template"]

    today = _clean_text(args.get("today")) or date.today().isoformat()
    salary_value = _positive_number(args.get("monthly_salary"), "monthly_salary")
    claim_value = _positive_number(args.get("claim_amount"), "claim_amount")

    profile: Dict[str, str] = {
        "name": _clean_text(args.get("name")),
        "company": _clean_text(args.get("company")),
        "city": _normalize_city(args.get("city")) or "当地",
        "position": _clean_text(args.get("position")),
        "gender": _clean_text(args.get("gender")),
        "birth_date": _clean_text(args.get("birth_date")),
        "id_no": _clean_text(args.get("id_no")),
        "address": _clean_text(args.get("address")),
        "contact": _clean_text(args.get("contact")),
        "company_code": _clean_text(args.get("company_code")),
        "company_address": _clean_text(args.get("company_address")),
        "company_phone": _clean_text(args.get("company_phone")),
        "legal_rep": _clean_text(args.get("legal_rep")),
        "bank_name": _clean_text(args.get("bank_name")),
        "bank_account": _clean_text(args.get("bank_account")),
        "start_date": _clean_text(args.get("start_date")),
        "end_date": _clean_text(args.get("end_date")),
        "salary": _format_salary(salary_value),
        "claim_amount": _format_money(claim_value) if claim_value else "",
        "period": _clean_text(args.get("period")) or "工资及加班费",
    }
    profile = {key: value for key, value in profile.items() if value}

    claims = template.get("claims", [])
    facts = _clean_text(args.get("facts")) or template.get("facts_template", "")
    facts_text = _fill(facts, {**PLACEHOLDER_DEFAULTS, **profile, "today": today}).strip()
    if facts_text and facts_text[-1] not in "。！？.!?":
        facts_text += "。"
    plan: Dict[str, Any] = {
        "dispute_id": template["id"],
        "dispute_name": template["name"],
        "one_line": template.get("one_line", ""),
        "matched_by": matched["matched_by"],
        "matched_keyword": matched["matched_keyword"],
        "generated_at": today,
        "profile": profile,
        "claim_amount_value": claim_value,
        "claims": claims,
        "evidence": template.get("evidence", []),
        "timeline": template.get("timeline", []),
        "key_laws": template.get("key_laws", []),
        "tips": template.get("tips", []),
        "laws_short": template.get("laws_short", ""),
        "facts": facts_text,
        "disclaimer": load_rights_templates(args.get("_templates_path")).get("disclaimer", ""),
    }

    plan["stats"] = {
        "evidence_groups": len(plan["evidence"]),
        "evidence_items": sum(len(group.get("items", [])) for group in plan["evidence"]),
        "timeline_steps": len(plan["timeline"]),
        "claims": len(claims),
        "documents": len(template.get("documents", [])),
    }

    context = build_document_context(plan)
    plan["documents"] = [
        {
            "doc_type": doc_type,
            "title": load_rights_templates(args.get("_templates_path"))["documents"][doc_type]["title"],
            "format": "md",
            "content": _fill(
                load_rights_templates(args.get("_templates_path"))["documents"][doc_type]["body"],
                context,
            ).strip()
            + "\n",
        }
        for doc_type in template.get("documents", [])
    ]
    plan["plan_markdown"] = render_document(
        "rights_plan", context, fmt="md", path=args.get("_templates_path")
    )["content"]
    plan["next_action"] = (
        f"今天先做第 1 步：{plan['timeline'][0]['stage']}——"
        + "；".join(plan["timeline"][0].get("actions", [])[:2])
        if plan["timeline"]
        else ""
    )
    return plan


def export_plan_markdown(plan: Dict[str, Any]) -> Dict[str, str]:
    """把完整维权方案导出为 Markdown 文件信息（供前端“下载完整方案”按钮）。"""
    context = build_document_context(plan)
    return render_document("rights_plan", context, fmt="md")
