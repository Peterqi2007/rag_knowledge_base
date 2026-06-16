"""
结果重排序节点 - 使用LLM对检索结果进行相关性重排序
"""
import os
import json
import re
import logging
from typing import List, Dict, Any
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from coze_coding_dev_sdk import LLMClient
from langchain_core.messages import SystemMessage, HumanMessage
from graphs.state import RerankInput, RerankOutput

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def rerank_node(
    state: RerankInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> RerankOutput:
    """
    title: 结果重排序
    desc: 使用大模型对检索结果进行语义相关性打分和重排序，提升结果质量
    integrations: 大语言模型
    """
    ctx = runtime.context
    
    # 获取参数
    original_query = state.original_query
    search_results = state.search_results if state.search_results else []
    top_k = state.top_k
    effective_top_k = state.adjusted_top_k if state.adjusted_top_k > 0 else top_k
    
    # 如果结果数量较少，直接返回
    if len(search_results) <= effective_top_k:
        return RerankOutput(
            reranked_results=search_results,
            success=True,
            message="结果数量较少，无需重排序"
        )
    
    # 从配置文件读取提示词
    cfg_path = os.path.join(
        os.getenv("COZE_WORKSPACE_PATH", ""),
        "config/rerank_llm_cfg.json"
    )
    
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        llm_config = cfg.get("config", {})
        sp = cfg.get("sp", "")
        up = cfg.get("up", "")
    except Exception as e:
        logger.error(f"读取配置文件失败: {e}")
        llm_config = {"model": "doubao-seed-2-0-lite-260215", "temperature": 0.1}
        sp = "你是一个搜索结果排序专家，根据用户问题对搜索结果进行相关性打分。"
        up = "请根据问题对以下搜索结果进行相关性打分(0-10分)，并按分数从高到低排序。输出JSON数组格式。"
    
    # 初始化LLM客户端
    client = LLMClient(ctx=ctx)
    
    # 构建搜索结果摘要（限制长度避免token过多）
    results_summary: List[Dict[str, Any]] = []
    for idx, result in enumerate(search_results[:effective_top_k * 2]):  # 按公司数量倍增
        content = result.get("content", "")
        # 截取前300字符作为摘要
        summary = content[:300] + "..." if len(content) > 300 else content
        results_summary.append({
            "id": idx,
            "summary": summary,
            "original_score": result.get("score", 0)
        })
    
    # 构建用户提示
    results_json = json.dumps(results_summary, ensure_ascii=False, indent=2)
    user_prompt = f"""
用户问题: {original_query}

搜索结果:
{results_json}

请对每个结果打分(0-10分)，并按分数从高到低返回结果ID列表。
输出格式: {{"ranked_ids": [id1, id2, ...], "scores": {{"id1": score1, "id2": score2, ...}}}}
"""
    
    messages = [
        SystemMessage(content=sp),
        HumanMessage(content=user_prompt)
    ]
    
    try:
        # 调用LLM
        response = client.invoke(
            messages=messages,
            model=llm_config.get("model", "doubao-seed-2-0-lite-260215"),
            temperature=llm_config.get("temperature", 0.1),
            max_completion_tokens=1024
        )
        
        # 解析响应
        content = response.content
        if isinstance(content, str):
            response_text = content.strip()
        elif isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
            response_text = " ".join(text_parts).strip()
        else:
            response_text = str(content).strip()
        
        # 解析JSON
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            ranked_ids = parsed.get("ranked_ids", [])
            scores = parsed.get("scores", {})
            
            # 根据排序结果重排
            reranked_results: List[Dict[str, Any]] = []
            for rid in ranked_ids:
                if isinstance(rid, int) and 0 <= rid < len(search_results):
                    result = search_results[rid].copy()
                    # 更新分数
                    if str(rid) in scores:
                        result["rerank_score"] = scores[str(rid)]
                    reranked_results.append(result)
            
            # 添加未被LLM排序的结果（按原始分数）
            ranked_set = set(ranked_ids)
            for idx, result in enumerate(search_results):
                if idx not in ranked_set and len(reranked_results) < effective_top_k * 2:
                    reranked_results.append(result)
            
            # 限制数量
            final_results = reranked_results[:effective_top_k]
            
            logger.info(f"重排序完成，返回 {len(final_results)} 条结果")
            
            return RerankOutput(
                reranked_results=final_results,
                success=True,
                message=f"重排序完成，返回 {len(final_results)} 条结果"
            )
    except Exception as e:
        logger.warning(f"LLM重排序失败，使用原始排序: {e}")
    
    # 降级：按原始分数排序
    sorted_results = sorted(
        search_results,
        key=lambda x: x.get("score", 0),
        reverse=True
    )[:effective_top_k]
    
    return RerankOutput(
        reranked_results=sorted_results,
        success=True,
        message="使用原始排序"
    )
