"""数据库层单元测试（使用临时 SQLite 文件，不污染正式库）。"""

from __future__ import annotations

from db.database import (
    fetch_all_contract_rules,
    fetch_all_laws,
    get_recent_logs,
    get_usage_stats,
    init_db,
    insert_query_log,
    reset_knowledge_base,
)


def test_init_and_seed_idempotent(tmp_path):
    db_file = str(tmp_path / "test_labor.db")
    init_db(db_file)
    laws_first = fetch_all_laws(db_file)
    rules_first = fetch_all_contract_rules(db_file)

    assert len(laws_first) >= 25
    assert len(rules_first) >= 8

    # 重复初始化不应重复插入数据
    init_db(db_file)
    assert len(fetch_all_laws(db_file)) == len(laws_first)


def test_category_filter_and_reset(tmp_path):
    db_file = str(tmp_path / "test_filter.db")
    init_db(db_file)
    probation_laws = fetch_all_laws(db_file, category="试用期")
    assert len(probation_laws) >= 2
    assert all(item["category"] == "试用期" for item in probation_laws)

    res = reset_knowledge_base(db_file)
    assert res["laws_loaded"] >= 25
    assert res["rules_loaded"] >= 8


def test_query_logs_and_stats(tmp_path):
    db_file = str(tmp_path / "test_logs.db")
    init_db(db_file)

    log_id = insert_query_log(
        {
            "backend": "openai_compat",
            "model": "qwen-max",
            "question_preview": "试用期被无故辞退合法吗？",
            "tools_used": ["search_law_kb", "calc_compensation"],
            "hit_kb": True,
            "latency_ms": 2350,
            "estimated_tokens": 900,
            "estimated_cost_cny": 0.0042,
            "status": "ok",
        },
        db_path=db_file,
    )
    assert log_id > 0

    logs = get_recent_logs(limit=5, db_path=db_file)
    assert len(logs) == 1
    assert logs[0]["question_preview"] == "试用期被无故辞退合法吗？"

    stats = get_usage_stats(db_file)
    assert stats["total_queries"] == 1
    assert stats["kb_hit_rate"] == 100.0
    assert stats["tool_counts"]["search_law_kb"] == 1
    assert stats["tool_counts"]["calc_compensation"] == 1
