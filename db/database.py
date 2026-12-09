"""本地 SQLite 数据库管理模块。

负责三张核心表的初始化与读写：
- law_articles：精选劳动法规与实习就业条文知识库
- contract_rules：实习协议/劳动合同常见高危条款规则库
- query_logs：智能体问答与工具调用审计日志（用于数据看板与性能成本分析）
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = str(DATA_DIR / "labor_law.db")
DEFAULT_LAWS_JSON = DATA_DIR / "laws.json"
DEFAULT_RULES_JSON = DATA_DIR / "contract_rules.json"


@contextmanager
def _connect(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    target = Path(db_path or os.getenv("SQLITE_DB_PATH") or DEFAULT_DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> str:
    """初始化 SQLite 表结构，并在知识库表为空时自动导入种子语料。"""
    target = str(Path(db_path or os.getenv("SQLITE_DB_PATH") or DEFAULT_DB_PATH))
    with _connect(target) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS law_articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                law_name TEXT NOT NULL,
                article_no TEXT NOT NULL,
                category TEXT NOT NULL,
                keywords TEXT NOT NULL,
                content TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS contract_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_name TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                trigger_keywords TEXT NOT NULL,
                law_ref TEXT NOT NULL,
                advice TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                backend TEXT NOT NULL,
                model TEXT NOT NULL,
                question_preview TEXT NOT NULL,
                tools_used TEXT NOT NULL,
                hit_kb INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                estimated_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost_cny REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'ok'
            );

            CREATE INDEX IF NOT EXISTS idx_laws_category ON law_articles(category);
            CREATE INDEX IF NOT EXISTS idx_logs_created_at ON query_logs(created_at);
            """
        )

        law_count = conn.execute("SELECT COUNT(*) FROM law_articles").fetchone()[0]
        if law_count == 0:
            _seed_laws(conn)

        rule_count = conn.execute("SELECT COUNT(*) FROM contract_rules").fetchone()[0]
        if rule_count == 0:
            _seed_rules(conn)

        conn.commit()
    return target


def _seed_laws(conn: sqlite3.Connection) -> int:
    if not DEFAULT_LAWS_JSON.exists():
        return 0
    rows = json.loads(DEFAULT_LAWS_JSON.read_text(encoding="utf-8"))
    conn.executemany(
        """
        INSERT INTO law_articles (law_name, article_no, category, keywords, content)
        VALUES (:law_name, :article_no, :category, :keywords, :content)
        """,
        rows,
    )
    return len(rows)


def _seed_rules(conn: sqlite3.Connection) -> int:
    if not DEFAULT_RULES_JSON.exists():
        return 0
    rows = json.loads(DEFAULT_RULES_JSON.read_text(encoding="utf-8"))
    payload = [
        {
            "rule_name": item["rule_name"],
            "risk_level": item["risk_level"],
            "trigger_keywords": json.dumps(item["trigger_keywords"], ensure_ascii=False),
            "law_ref": item["law_ref"],
            "advice": item["advice"],
        }
        for item in rows
    ]
    conn.executemany(
        """
        INSERT INTO contract_rules (rule_name, risk_level, trigger_keywords, law_ref, advice)
        VALUES (:rule_name, :risk_level, :trigger_keywords, :law_ref, :advice)
        """,
        payload,
    )
    return len(payload)


def reset_knowledge_base(db_path: Optional[str] = None) -> Dict[str, int]:
    """幂等重建法规与合同风险规则表（不影响已有 query_logs 历史）。"""
    target = init_db(db_path)
    with _connect(target) as conn:
        conn.execute("DELETE FROM law_articles")
        conn.execute("DELETE FROM contract_rules")
        laws_loaded = _seed_laws(conn)
        rules_loaded = _seed_rules(conn)
        conn.commit()
    return {"laws_loaded": laws_loaded, "rules_loaded": rules_loaded}


def fetch_all_laws(
    db_path: Optional[str] = None,
    category: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """读取所有法条（可按分类筛选）。"""
    target = init_db(db_path)
    with _connect(target) as conn:
        if category and category != "全部":
            rows = conn.execute(
                "SELECT * FROM law_articles WHERE category = ? ORDER BY id ASC",
                (category,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM law_articles ORDER BY id ASC").fetchall()
    return [dict(row) for row in rows]


def fetch_all_contract_rules(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """读取全部合同风险扫描规则。"""
    target = init_db(db_path)
    with _connect(target) as conn:
        rows = conn.execute("SELECT * FROM contract_rules ORDER BY id ASC").fetchall()
    result: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["trigger_keywords"] = json.loads(item["trigger_keywords"])
        result.append(item)
    return result


def insert_query_log(record: Dict[str, Any], db_path: Optional[str] = None) -> int:
    """写入单次问答的脱敏审计日志。"""
    target = init_db(db_path)
    preview = str(record.get("question_preview", "")).strip().replace("\n", " ")[:80]
    tools_used = record.get("tools_used", [])
    if isinstance(tools_used, list):
        tools_str = ",".join(str(t) for t in tools_used)
    else:
        tools_str = str(tools_used)

    with _connect(target) as conn:
        cur = conn.execute(
            """
            INSERT INTO query_logs (
                created_at, backend, model, question_preview, tools_used,
                hit_kb, latency_ms, estimated_tokens, estimated_cost_cny, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                str(record.get("backend", "openai_compat")),
                str(record.get("model", "qwen-max")),
                preview,
                tools_str,
                1 if record.get("hit_kb") else 0,
                int(record.get("latency_ms", 0)),
                int(record.get("estimated_tokens", 0)),
                round(float(record.get("estimated_cost_cny", 0.0)), 6),
                str(record.get("status", "ok")),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_recent_logs(limit: int = 20, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """获取最近的问答审计日志。"""
    target = init_db(db_path)
    with _connect(target) as conn:
        rows = conn.execute(
            "SELECT * FROM query_logs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_usage_stats(db_path: Optional[str] = None) -> Dict[str, Any]:
    """聚合查询日志与知识库规模，供前端数据看板展示。"""
    target = init_db(db_path)
    with _connect(target) as conn:
        law_count = conn.execute("SELECT COUNT(*) FROM law_articles").fetchone()[0]
        rule_count = conn.execute("SELECT COUNT(*) FROM contract_rules").fetchone()[0]
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_queries,
                COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                COALESCE(SUM(estimated_tokens), 0) AS total_tokens,
                COALESCE(SUM(estimated_cost_cny), 0.0) AS total_cost_cny,
                COALESCE(SUM(CASE WHEN hit_kb = 1 THEN 1 ELSE 0 END), 0) AS kb_hits,
                COALESCE(SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END), 0) AS ok_queries
            FROM query_logs
            """
        ).fetchone()
        tool_rows = conn.execute("SELECT tools_used FROM query_logs WHERE tools_used != ''").fetchall()

    tool_counts: Dict[str, int] = {}
    for row in tool_rows:
        for name in str(row["tools_used"]).split(","):
            clean = name.strip()
            if clean:
                tool_counts[clean] = tool_counts.get(clean, 0) + 1

    total_queries = int(summary["total_queries"])
    kb_hits = int(summary["kb_hits"])
    ok_queries = int(summary["ok_queries"])

    return {
        "law_count": int(law_count),
        "rule_count": int(rule_count),
        "total_queries": total_queries,
        "ok_queries": ok_queries,
        "avg_latency_ms": round(float(summary["avg_latency_ms"]), 1),
        "total_tokens": int(summary["total_tokens"]),
        "total_cost_cny": round(float(summary["total_cost_cny"]), 5),
        "kb_hit_rate": round((kb_hits / total_queries) * 100, 1) if total_queries else 0.0,
        "tool_counts": tool_counts,
    }
