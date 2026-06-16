"""
文档读取节点 - 读取文档原始内容（Markdown格式）
"""
import os
import logging
from typing import List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from utils.file.file import File, FileOps
from graphs.state import DocReadInput, DocReadOutput

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def doc_read_node(
    state: DocReadInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> DocReadOutput:
    """
    title: 文档读取
    desc: 读取文档原始内容(Markdown格式)，不进行切分，保留完整结构信息
    integrations:
    """
    ctx = runtime.context
    
    documents = state.documents
    if not documents:
        return DocReadOutput(
            raw_contents=[],
            success=False,
            message="没有提供文档"
        )
    
    raw_contents: List[str] = []
    
    for doc in documents:
        try:
            # 使用FileOps读取文档内容
            content = FileOps.extract_text(doc)
            if content and isinstance(content, str):
                raw_contents.append(content)
                logger.info(f"成功读取文档: {doc.url}, 内容长度: {len(content)}")
            else:
                logger.warning(f"文档内容为空: {doc.url}")
        except Exception as e:
            logger.error(f"读取文档失败 {doc.url}: {e}")
            continue
    
    if not raw_contents:
        return DocReadOutput(
            raw_contents=[],
            success=False,
            message="所有文档读取失败"
        )
    
    return DocReadOutput(
        raw_contents=raw_contents,
        success=True,
        message=f"成功读取 {len(raw_contents)} 个文档"
    )
