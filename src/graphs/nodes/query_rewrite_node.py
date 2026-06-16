"""
问题改写节点 - 使用LLM改写用户问题，生成多个相关查询以提升召回率
"""
import os
import json
import re
import logging
from typing import List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from coze_coding_dev_sdk import LLMClient
from langchain_core.messages import SystemMessage, HumanMessage
from graphs.state import QueryRewriteInput, QueryRewriteOutput

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def query_rewrite_node(
    state: QueryRewriteInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> QueryRewriteOutput:
    """
    title: 问题改写
    desc: 使用大模型对用户问题进行改写，生成多个语义相关但表述不同的查询，提升检索召回率
    integrations: 大语言模型
    """
    ctx = runtime.context
    
    # 获取查询
    query = state.original_query
    
    # 从配置文件读取提示词
    cfg_path = os.path.join(
        os.getenv("COZE_WORKSPACE_PATH", ""),
        "config/query_rewrite_llm_cfg.json"
    )
    
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        llm_config = cfg.get("config", {})
        sp = cfg.get("sp", "")
        up = cfg.get("up", "")
    except Exception as e:
        logger.error(f"读取配置文件失败: {e}")
        # 使用默认配置
        llm_config = {"model": "doubao-seed-2-0-lite-260215", "temperature": 0.3}
        sp = "你是一个查询改写专家，帮助用户将问题改写为多个语义相关但表述不同的查询。"
        up = "请将以下问题改写为3个不同的查询，以便进行更全面的检索。每个查询应该从不同角度表达相同的信息需求。输出格式为JSON数组。问题：{{query}}"
    
    # 初始化LLM客户端
    client = LLMClient(ctx=ctx)
    
    # 构建消息
    user_prompt = up.replace("{{query}}", query)
    messages = [
        SystemMessage(content=sp),
        HumanMessage(content=user_prompt)
    ]
    
    try:
        # 调用LLM
        response = client.invoke(
            messages=messages,
            model=llm_config.get("model", "doubao-seed-2-0-lite-260215"),
            temperature=llm_config.get("temperature", 0.3),
            max_completion_tokens=1024
        )
        
        # 解析响应
        content = response.content
        if isinstance(content, str):
            response_text = content.strip()
        elif isinstance(content, list):
            # 处理列表类型的响应
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
            response_text = " ".join(text_parts).strip()
        else:
            response_text = str(content).strip()
        
        # 尝试解析JSON数组
        rewritten_queries: List[str] = []
        try:
            # 尝试直接解析
            if response_text.startswith("["):
                parsed = json.loads(response_text)
                if isinstance(parsed, list):
                    rewritten_queries = [str(q) for q in parsed if q]
            else:
                # 尝试从文本中提取JSON数组
                json_match = re.search(r'\[.*?\]', response_text, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group())
                    if isinstance(parsed, list):
                        rewritten_queries = [str(q) for q in parsed if q]
        except json.JSONDecodeError:
            # 如果JSON解析失败，按行分割
            lines = response_text.split("\n")
            rewritten_queries = [line.strip().strip("- ").strip('"\'') for line in lines if line.strip()]
        
        # 确保原始查询在列表中
        if query not in rewritten_queries:
            rewritten_queries.insert(0, query)
        
        # 去重并限制数量
        rewritten_queries = list(dict.fromkeys(rewritten_queries))[:5]
        
        logger.info(f"问题改写完成: {query} -> {rewritten_queries}")
        
        return QueryRewriteOutput(
            rewritten_queries=rewritten_queries,
            success=True
        )
        
    except Exception as e:
        logger.error(f"问题改写失败: {e}")
        # 失败时返回原始查询
        return QueryRewriteOutput(
            rewritten_queries=[query],
            success=False
        )
