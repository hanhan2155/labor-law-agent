"""数据库层包初始化。"""

from .database import (
    DEFAULT_DB_PATH,
    fetch_all_contract_rules,
    fetch_all_laws,
    get_recent_logs,
    get_usage_stats,
    init_db,
    insert_query_log,
    reset_knowledge_base,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "init_db",
    "reset_knowledge_base",
    "fetch_all_laws",
    "fetch_all_contract_rules",
    "insert_query_log",
    "get_usage_stats",
    "get_recent_logs",
]
