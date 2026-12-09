"""轻量级中文法规混合检索器。

不依赖外部向量数据库或 C++ 编译扩展，纯 Python 实现：
1. 关键词与口语同义词精确匹配（权重 0.55）
2. 字符 2-gram TF-IDF 余弦相似度（权重 0.45）

当最高得分低于阈值 min_score 时判定为「未命中」，供上层智能体触发防幻觉拒答。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from db.database import fetch_all_laws

_PUNCT_RE = re.compile(r"[\s，。！？、；：“”‘’（）()《》【】\[\],.!?;:\-_\"']+")


def _normalize(text: str) -> str:
    return _PUNCT_RE.sub("", text.lower())


def _char_bigrams(text: str) -> Counter:
    clean = _normalize(text)
    if len(clean) < 2:
        return Counter([clean]) if clean else Counter()
    return Counter(clean[i : i + 2] for i in range(len(clean) - 1))


def _keyword_score(query: str, law: Dict[str, Any]) -> float:
    """计算查询句与法条关键词/条号/分类的匹配得分（0~1）。"""
    q_norm = _normalize(query)
    if not q_norm:
        return 0.0

    score = 0.0
    # 条号精确命中直接给高分（如“第四十七条”“47条”）
    article_no = _normalize(str(law.get("article_no", "")))
    if article_no and article_no in q_norm:
        score += 0.65

    # 口语同义词与主题词命中
    raw_keywords = str(law.get("keywords", "")).split()
    matched = 0
    for kw in raw_keywords:
        kw_norm = _normalize(kw)
        if not kw_norm:
            continue
        if kw_norm in q_norm:
            matched += 1
        elif len(kw_norm) >= 2 and any(
            kw_norm[i : i + 2] in q_norm for i in range(len(kw_norm) - 1)
        ):
            matched += 0.35

    if raw_keywords:
        score += min(1.0, matched / 2.2)

    category = _normalize(str(law.get("category", "")))
    if category and category in q_norm:
        score += 0.25

    return min(1.0, score)


def search_laws(
    query: str,
    top_k: int = 3,
    min_score: float = 0.22,
    category: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """在 SQLite 法规库中检索最相关的 Top-K 法条。"""
    query = (query or "").strip()
    if not query:
        return {"query": "", "hit": False, "matches": [], "message": "检索关键词不能为空"}

    laws = fetch_all_laws(db_path=db_path, category=category)
    if not laws:
        return {"query": query, "hit": False, "matches": [], "message": "法规知识库为空"}

    # 构造字符 2-gram IDF
    doc_grams: List[Counter] = []
    df: Counter = Counter()
    for law in laws:
        doc_text = f"{law['law_name']} {law['article_no']} {law['category']} {law['keywords']} {law['content']}"
        grams = _char_bigrams(doc_text)
        doc_grams.append(grams)
        for token in grams.keys():
            df[token] += 1

    total_docs = len(laws)
    q_grams = _char_bigrams(query)

    def _tfidf_vec(grams: Counter) -> Dict[str, float]:
        vec: Dict[str, float] = {}
        for token, tf in grams.items():
            idf = math.log((total_docs + 1) / (df.get(token, 0) + 1)) + 1.0
            vec[token] = tf * idf
        return vec

    q_vec = _tfidf_vec(q_grams)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored: List[Dict[str, Any]] = []
    for law, grams in zip(laws, doc_grams):
        d_vec = _tfidf_vec(grams)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        cosine = dot / (q_norm * d_norm)

        kw = _keyword_score(query, law)
        final_score = round(0.55 * kw + 0.45 * cosine, 4)
        if final_score >= min_score:
            scored.append(
                {
                    "law_name": law["law_name"],
                    "article_no": law["article_no"],
                    "category": law["category"],
                    "score": final_score,
                    "content": law["content"],
                }
            )

    scored.sort(key=lambda item: item["score"], reverse=True)
    top_matches = scored[: max(1, int(top_k))]

    if not top_matches:
        return {
            "query": query,
            "hit": False,
            "matches": [],
            "message": "未在本地劳动法规库中检索到与该问题直接相关的条款，请勿编造法条。",
        }

    return {
        "query": query,
        "hit": True,
        "matches": top_matches,
        "message": f"共命中 {len(top_matches)} 条相关法规。",
    }
