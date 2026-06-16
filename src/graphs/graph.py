"""
RAG知识库工作流 - 主图编排
支持两种模式：
1. init模式：初始化知识库（文档读取 → 导入知识库）
2. search模式：检索查询（问题改写 → QA匹配 → 条件分支 → 检索/直接输出）
"""
import os
from typing import Literal
from langgraph.graph import StateGraph, END, START
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context

from graphs.state import (
    GlobalState,
    GraphInput,
    GraphOutput
)

# 导入节点函数
from graphs.nodes.doc_read_node import doc_read_node
from graphs.nodes.doc_convert_node import doc_convert_node
from graphs.nodes.doc_import_node import doc_import_node
from graphs.nodes.chunk_visualize_node import chunk_visualize_node
from graphs.nodes.query_rewrite_node import query_rewrite_node
from graphs.nodes.qa_match_node import qa_match_node
from graphs.nodes.direct_answer_node import direct_answer_node
from graphs.nodes.pass_through_node import pass_through_node
from graphs.nodes.semantic_search_node import semantic_search_node
from graphs.nodes.rerank_node import rerank_node


# ==================== 条件分支函数 ====================

def route_by_mode(state: GlobalState) -> str:
    """
    title: 模式路由
    desc: 根据工作模式决定执行初始化流程还是检索流程
    """
    if state.mode == "init":
        return "初始化流程"
    else:
        return "检索流程"


def route_by_qa_match(state: GlobalState) -> str:
    """
    title: QA匹配路由
    desc: 根据QA匹配结果决定直接输出答案还是进入知识库检索
    """
    if state.qa_match_result == "MATCH":
        return "MATCH"
    else:
        return "NO_MATCH"


# ==================== 构建工作流 ====================

def build_rag_workflow() -> StateGraph:
    """构建RAG知识库工作流"""
    
    builder = StateGraph(
        GlobalState,
        input_schema=GraphInput,
        output_schema=GraphOutput
    )
    
    # ==================== 添加节点 ====================
    
    # 初始化流程节点
    builder.add_node("doc_read", doc_read_node)
    builder.add_node("doc_convert", doc_convert_node)
    builder.add_node("doc_import", doc_import_node)
    builder.add_node("chunk_visualize", chunk_visualize_node)
    
    # 检索流程节点
    builder.add_node(
        "query_rewrite",
        query_rewrite_node,
        metadata={"type": "agent", "llm_cfg": "config/query_rewrite_llm_cfg.json"}
    )
    builder.add_node("qa_match", qa_match_node)
    builder.add_node("direct_answer", direct_answer_node)
    builder.add_node("pass_through", pass_through_node)
    builder.add_node("semantic_search", semantic_search_node)
    builder.add_node(
        "rerank",
        rerank_node,
        metadata={"type": "agent", "llm_cfg": "config/rerank_llm_cfg.json"}
    )
    
    # ==================== 设置入口和边 ====================
    
    # 条件分支：根据模式选择流程（从START开始）
    builder.add_conditional_edges(
        source=START,
        path=route_by_mode,
        path_map={
            "初始化流程": "doc_read",
            "检索流程": "query_rewrite"
        }
    )
    
    # 初始化流程边
    builder.add_edge("doc_read", "doc_convert")
    builder.add_edge("doc_convert", "doc_import")
    builder.add_edge("doc_import", "chunk_visualize")
    builder.add_edge("chunk_visualize", END)
    
    # 检索流程边
    # 问题改写 → QA匹配
    builder.add_edge("query_rewrite", "qa_match")
    
    # QA匹配 → 条件分支
    builder.add_conditional_edges(
        source="qa_match",
        path=route_by_qa_match,
        path_map={
            "MATCH": "direct_answer",
            "NO_MATCH": "pass_through"
        }
    )
    
    # MATCH分支：直接输出答案 → 结束
    builder.add_edge("direct_answer", END)
    
    # NO_MATCH分支：透传 → 知识库检索
    builder.add_edge("pass_through", "semantic_search")
    builder.add_edge("semantic_search", "rerank")
    builder.add_edge("rerank", END)
    
    return builder


# 编译主图
builder = build_rag_workflow()
main_graph = builder.compile()
