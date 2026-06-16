"""
语义检索节点 - 两级混合检索（ChromaDB metadata过滤 + 语义搜索 + 关键词调分 + RRF融合）
公司名匹配改为 ChromaDB metadata $contains 过滤，放弃内容识别和文件映射表。
"""
import os
import re
import json
import logging
from typing import List, Dict, Any, Optional
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import SemanticSearchInput, SemanticSearchOutput
from storage.vector_store import VectorStoreFactory
from storage.embedding import EmbeddingFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==================== RRF融合算法 ====================

def reciprocal_rank_fusion(
    result_lists: List[List[Dict[str, Any]]],
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    RRF（倒数排名融合）算法

    将多个排序列表合并为一个最终排序列表。
    RRF分数计算公式: score(d) = Σ 1/(k + rank_i(d))
    """
    doc_scores: Dict[str, Dict[str, Any]] = {}

    for result_list in result_lists:
        for rank, result in enumerate(result_list, start=1):
            content = result.get("content", "")
            content_key = hash(content[:500]) if content else hash(str(result))
            doc_key = f"{result.get('doc_id', '')}_{content_key}"

            rrf_score = 1.0 / (k + rank)

            if doc_key not in doc_scores:
                doc_scores[doc_key] = {
                    "content": content,
                    "score": result.get("score", 0),
                    "doc_id": result.get("doc_id", ""),
                    "source_file": result.get("source_file", ""),
                    "hierarchy_path": result.get("hierarchy_path", ""),
                    "heading_title": result.get("heading_title", ""),
                    "query": result.get("query", ""),
                    "rrf_score": 0.0,
                    "rank_sources": []
                }

            doc_scores[doc_key]["rrf_score"] += rrf_score
            doc_scores[doc_key]["rank_sources"].append({
                "rank": rank,
                "original_score": result.get("score", 0)
            })

    sorted_results = sorted(
        doc_scores.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    for result in sorted_results:
        result.pop("rank_sources", None)

    return sorted_results


# ==================== 公司 → 源文件过滤映射 ====================
# 查询中提取到公司名后，用 file_keywords 构建 ChromaDB metadata $contains 过滤条件

COMPANY_FILE_FILTERS: Dict[str, List[str]] = {
    "腾讯": ["腾讯"],
    "中兴": ["中兴通讯"],
    "小米": ["小米科技"],
    "阿里巴巴": ["阿里巴巴"],
    "东方财富": ["东方财富"],
    "国海证券": ["国海证券"],
    "海尔": ["海尔集团", "海尔智家"],
    "泸州老窖": ["泸州老窖"],
    "艾森": ["艾森"],
    "信诺维": ["信诺维"],
}


def extract_companies_from_query(query: str) -> List[str]:
    """
    从查询中提取所有目标公司标识，支持多公司匹配。
    
    按名称长度降序匹配，避免短名误匹配（如"阿里"优先于"阿里巴巴"）。
    匹配到的公司名从query中移除，防止重复匹配别名。
    """
    found: List[str] = []
    remaining = query

    # 先匹配标准名（长的优先）
    for company_name in sorted(COMPANY_FILE_FILTERS.keys(), key=len, reverse=True):
        if company_name in remaining:
            found.append(company_name)
            remaining = remaining.replace(company_name, "", 1)

    # 再匹配别名（长的优先），从剩余文本中找
    alias_map = {
        "腾讯控股": "腾讯",
        "中兴通讯": "中兴",
        "小米科技": "小米",
        "阿里": "阿里巴巴",
        "国海": "国海证券",
        "老窖": "泸州老窖",
        "艾森半导体": "艾森",
    }
    for alias, company_name in sorted(alias_map.items(), key=lambda x: len(x[0]), reverse=True):
        if alias in remaining and company_name not in found:
            found.append(company_name)
            remaining = remaining.replace(alias, "", 1)

    return found


def build_source_filter(target_companies: List[str]) -> Optional[Dict[str, Any]]:
    """
    根据多个目标公司名构建 ChromaDB metadata 过滤条件。

    多公司之间使用 OR 逻辑，每个公司内的关键词也使用 OR 逻辑。
    例如：["腾讯", "海尔"] → {
        "$or": [
            {"source_keywords": {"$contains": "腾讯"}},
            {"$or": [
                {"source_keywords": {"$contains": "海尔集团"}},
                {"source_keywords": {"$contains": "海尔智家"}}
            ]}
        ]
    }

    Args:
        target_companies: COMPANY_FILE_FILTERS 中的 key 列表

    Returns:
        ChromaDB where 字典；如果公司名不在映射表中，返回 None
    """
    if not target_companies:
        return None

    company_filters: List[Dict[str, Any]] = []
    for company in target_companies:
        file_keywords = COMPANY_FILE_FILTERS.get(company, [])
        if not file_keywords:
            continue
        if len(file_keywords) == 1:
            company_filters.append({"source_keywords": {"$contains": file_keywords[0]}})
        else:
            company_filters.append({
                "$or": [{"source_keywords": {"$contains": kw}} for kw in file_keywords]
            })

    if not company_filters:
        return None
    if len(company_filters) == 1:
        return company_filters[0]
    return {"$or": company_filters}


# ==================== 财务术语提取 ====================

FINANCIAL_TERMS = {
    "净利润": ["净利润", "归母净利润", "净亏损", "期内盈利", "本公司权益持有人应占盈利",
              "淨利潤", "淨虧損", "本公司權益持有人應佔盈利"],
    "营收": ["营业收入", "收入", "营收", "总收入", "營業收入"],
    "毛利": ["毛利", "毛利率", "毛利润"],
    "总资产": ["总资产", "资产总额", "資產總額"],
    "负债": ["总负债", "负债总额", "負債總額"],
    "现金流": ["经营现金流", "现金流量", "现金流", "經營現金流"],
    "研发": ["研发费用", "研发投入", "研发支出", "研發費用"],
    "分红": ["分红", "派息", "股息", "分红比例"],
}


def extract_financial_terms(query: str) -> List[str]:
    """从查询中提取财务术语关键词"""
    terms: List[str] = []
    for category, synonyms in FINANCIAL_TERMS.items():
        for syn in synonyms:
            if syn in query:
                for s in synonyms:
                    if s not in terms:
                        terms.append(s)
                break
    return terms


# ==================== 关键词匹配评分 ====================

def keyword_match_score(content: str, keywords: List[str]) -> float:
    """计算内容与关键词的匹配分数"""
    if not keywords or not content:
        return 0.0

    content_lower = content.lower()
    match_count = 0
    total_weight = 0.0

    for keyword in keywords:
        keyword_lower = keyword.lower()
        weight = len(keyword) / 10.0

        count = content_lower.count(keyword_lower)
        if count > 0:
            match_count += 1
            total_weight += weight * (count / (1 + count))

    if match_count == 0:
        return 0.0

    match_ratio = match_count / len(keywords)
    return match_ratio * (total_weight / match_count)


# ==================== 主节点函数 ====================

def semantic_search_node(
    state: SemanticSearchInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> SemanticSearchOutput:
    """
    title: 两级混合检索
    desc: 先从查询提取公司名构建 ChromaDB metadata 过滤条件，再通过语义搜索+RRF融合+关键词调分完成检索
    integrations: 本地向量库 (Chroma) + metadata 过滤
    """
    ctx = runtime.context

    dataset_name = state.dataset_name
    original_query = state.original_query
    top_k = state.top_k
    min_score = state.min_score

    logger.info(
        f"两级混合检索开始: query='{original_query}', "
        f"dataset={dataset_name}, top_k={top_k}"
    )

    # 初始化 embedding 和向量库
    embeddings = EmbeddingFactory.create()
    vector_store = VectorStoreFactory.create(
        collection_name=dataset_name,
        embedding_function=embeddings,
    )

    # ========== 第一步：提取公司名和财务术语 ==========
    target_companies = extract_companies_from_query(original_query)
    financial_terms = extract_financial_terms(original_query)

    logger.info(f"目标公司: {target_companies}, 财务术语: {financial_terms}")

    # ========== 第二步：构建 ChromaDB metadata 过滤条件 ==========
    source_filter = None
    if target_companies:
        source_filter = build_source_filter(target_companies)
        if source_filter:
            logger.info(
                f"ChromaDB metadata filter: {json_dumps_safe(source_filter)}"
            )

    # ========== 第三步：构建搜索查询列表 ==========
    search_queries: List[str] = []

    rewritten = state.rewritten_queries or []
    if rewritten:
        search_queries.extend(rewritten)
    else:
        search_queries.append(original_query)

    if financial_terms:
        # 为每个公司都生成"公司名+财务术语"的查询
        if target_companies:
            for company_name in target_companies:
                for tq in financial_terms[:3]:
                    combined = f"{company_name}{tq}"
                    if combined not in search_queries:
                        search_queries.append(combined)
        else:
            for tq in financial_terms[:3]:
                if tq not in search_queries:
                    search_queries.append(tq)
        logger.info(
            f"添加财务术语查询: {search_queries[len(rewritten):]}"
        )

    # ========== 第四步：执行向量库搜索（带 metadata 过滤）==========
    # 根据匹配公司数量调整top_k：公司越多，需要检索越多结果
    company_multiplier = len(target_companies) if target_companies else 1
    adjusted_top_k = top_k * company_multiplier
    query_top_k = min(adjusted_top_k * 5, 50 * company_multiplier)

    all_results: List[List[Dict[str, Any]]] = []
    seen_queries: List[str] = []

    search_queries = search_queries[:5]

    for query_text in search_queries:
        if query_text in seen_queries:
            continue
        seen_queries.append(query_text)

        try:
            # 语义检索 + ChromaDB metadata 过滤
            search_kwargs = {"k": query_top_k}
            if source_filter:
                search_kwargs["filter"] = source_filter

            chroma_results = vector_store.similarity_search_with_score(
                query=query_text,
                **search_kwargs,
            )

            query_results: List[Dict[str, Any]] = []
            for doc, score in chroma_results:
                query_results.append({
                    "content": doc.page_content,
                    "score": float(score),
                    "doc_id": doc.metadata.get("chunk_id", ""),
                    "source_file": doc.metadata.get("source_file", ""),
                    "hierarchy_path": doc.metadata.get("hierarchy_path", ""),
                    "heading_title": doc.metadata.get("heading_title", ""),
                    "query": query_text
                })

            logger.info(
                f"查询 '{query_text}' 返回 {len(query_results)} 条结果 "
                f"(top_k={query_top_k}, filter={'on' if source_filter else 'off'})"
            )
            all_results.append(query_results)

        except Exception as e:
            logger.warning(f"查询 '{query_text}' 失败: {e}")

    if not all_results:
        logger.warning("所有搜索查询均无结果")
        return SemanticSearchOutput(
            search_results=[],
            rewritten_queries=search_queries,
            search_mode="hybrid",
            original_query=original_query
        )

    # ========== 第五步：RRF融合 ==========
    merged_results = reciprocal_rank_fusion(all_results)
    logger.info(f"RRF融合后共 {len(merged_results)} 条唯一结果")

    # ========== 第六步：关键词加分 ==========
    # 注意：公司名过滤已由 ChromaDB metadata filter 在检索阶段完成，无需后处理
    query_keywords = re.findall(r'[一-龥]{2,8}', original_query)
    for result in merged_results:
        content = result.get("content", "")
        kw_score = keyword_match_score(content, query_keywords)
        result["final_score"] = result.get("rrf_score", 0) * (1 + kw_score)

    # 按final_score重新排序
    merged_results.sort(key=lambda x: x.get("final_score", 0), reverse=True)

    # ========== 第七步：截取结果（按公司数量倍增）==========
    final_results = merged_results[:adjusted_top_k * 2]

    # ========== 第八步：构建输出结果 ==========
    # source_file/hierarchy_path 直接来自 Document.metadata，无需查询映射表
    output_results: List[Dict[str, Any]] = []
    for result in final_results:
        output_results.append({
            "content": result.get("content", ""),
            "score": result.get("score", 0),
            "doc_id": result.get("doc_id", ""),
            "final_score": result.get("final_score", 0),
            "search_mode": "hybrid",
            "source_file": result.get("source_file", ""),
            "hierarchy_path": result.get("hierarchy_path", ""),
            "heading_title": result.get("heading_title", ""),
            "content_enriched": bool(result.get("source_file", "")),
        })

    logger.info(
        f"混合检索完成，返回 {len(output_results)} 条结果，"
        f"目标公司: {target_companies}, "
        f"过滤方式: {'ChromaDB metadata $contains' if source_filter else '无过滤'}"
    )

    return SemanticSearchOutput(
        search_results=output_results,
        rewritten_queries=seen_queries,
        search_mode="hybrid",
        original_query=original_query,
        adjusted_top_k=adjusted_top_k
    )


def json_dumps_safe(obj: Any) -> str:
    """安全的 JSON 序列化，用于日志输出"""
    return json.dumps(obj, ensure_ascii=False, default=str)
