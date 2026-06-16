"""
关键信息提取节点 - 根据用户问题从检索结果中提取关键信息
"""
import os
import json
import re
from typing import Any, Dict, List
from jinja2 import Template
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from coze_coding_dev_sdk import LLMClient
from graphs.state import KeyInfoExtractionInput, KeyInfoExtractionOutput


def key_info_extraction_node(
    state: KeyInfoExtractionInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> KeyInfoExtractionOutput:
    """
    title: 关键信息提取
    desc: 使用大模型从检索结果中提取关键信息，返回结构化回答
    integrations: 大语言模型
    """
    ctx = runtime.context

    # 获取配置文件路径
    cfg_file = os.path.join(
        os.getenv("COZE_WORKSPACE_PATH", ""),
        config.get("config", {}).get("metadata", {}).get("llm_cfg", "config/key_info_extraction_llm_cfg.json")
    )

    # 读取配置
    with open(cfg_file, "r", encoding="utf-8") as f:
        _cfg = json.load(f)

    llm_config = _cfg.get("config", {})
    sp = _cfg.get("sp", "")
    up = _cfg.get("up", "")

    # 构建上下文
    query = state.original_query
    results = state.reranked_results

    if not results:
        return KeyInfoExtractionOutput(
            extracted_answer="根据现有资料，无法找到相关信息",
            extracted_source="",
            success=True,
            message="无检索结果"
        )

    # 构建参考资料文本
    context_parts: List[str] = []
    source_docs: List[str] = []

    for i, result in enumerate(results[:5], 1):  # 最多使用前5个结果
        content = result.get("content", "")
        doc_id = result.get("doc_id", "")
        score = result.get("score", 0)

        # ==================== 使用注入的来源字段 ====================
        # 优先使用注入的source_file，其次使用hierarchy_path的第一段
        source_file = result.get("source_file", "")
        hierarchy_path = result.get("hierarchy_path", "")
        
        if source_file:
            doc_name = source_file
        elif hierarchy_path:
            # 取第一个路径段作为文档名
            parts = hierarchy_path.split(" > ")
            doc_name = parts[0].strip() if parts else "未知文档"
        else:
            doc_name = "未知文档"

        source_docs.append(doc_name)

        # 截取内容（避免过长）
        max_content_len = 1500
        if len(content) > max_content_len:
            content = content[:max_content_len] + "..."

        context_parts.append(f"【资料{i}】来源: {doc_name}")
        if hierarchy_path and hierarchy_path != doc_name:
            context_parts[-1] += f" | 章节: {hierarchy_path}"
        context_parts[-1] += f" | 相关度: {score:.3f}\n{content}\n"

    context_text = "\n".join(context_parts)

    # 去重来源文档
    unique_sources: List[str] = []
    for s in source_docs:
        if s not in unique_sources and s != "未知文档":
            unique_sources.append(s)

    # 渲染用户提示词
    up_tpl = Template(up)
    user_prompt = up_tpl.render({
        "query": query,
        "context": context_text
    })

    # 调用大模型
    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        client = LLMClient()
        messages = [
            SystemMessage(content=sp),
            HumanMessage(content=user_prompt)
        ]

        response = client.invoke(
            messages=messages,
            model=llm_config.get("model", "doubao-seed-2-0-pro-260215"),
            temperature=llm_config.get("temperature", 0.1),
            max_completion_tokens=llm_config.get("max_completion_tokens", 2048)
        )

        # 提取响应内容
        if hasattr(response, "content"):
            content = response.content
            if isinstance(content, list):
                # 处理多模态响应
                text_parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                    elif isinstance(item, str):
                        text_parts.append(item)
                content = " ".join(text_parts)
            else:
                content = str(content)
        else:
            content = str(response)

        # 解析JSON响应
        content = content.strip()

        # 移除可能的Markdown标记
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        # 解析JSON
        try:
            result_json = json.loads(content)
            answer = result_json.get("answer", "")
            source = result_json.get("source", "")
        except json.JSONDecodeError:
            # 如果不是有效JSON，直接使用响应内容
            answer = content
            source = "; ".join(unique_sources[:3]) if unique_sources else ""

        return KeyInfoExtractionOutput(
            extracted_answer=answer,
            extracted_source=source,
            success=True,
            message="关键信息提取成功"
        )

    except Exception as e:
        return KeyInfoExtractionOutput(
            extracted_answer=f"提取信息时发生错误: {str(e)}",
            extracted_source="",
            success=False,
            message=f"错误: {str(e)}"
        )
