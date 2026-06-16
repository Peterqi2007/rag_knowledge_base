"""
文档导入节点 - 使用结构化切分器 + 本地向量库导入知识库
已从 Coze SDK (KnowledgeClient) 替换为本地 Chroma 向量库。
文档不会经过二次切分，完全保留结构化切分器的切分结果。
"""
import os
import hashlib
import logging
from typing import List, Dict, Any
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langchain_core.documents import Document as LangchainDocument
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import DocImportInput, DocImportOutput
from tools.structured_chunker import StructuredChunker
from storage.vector_store import VectorStoreFactory
from storage.embedding import EmbeddingFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 文件关键词提取映射：匹配 source_file 中的关键词 → $contains 过滤用
_FILE_KEYWORD_PATTERNS = [
    "腾讯", "中兴通讯", "小米科技", "阿里巴巴", "东方财富",
    "国海证券", "海尔集团", "海尔智家", "泸州老窖", "艾森", "信诺维",
]


def _extract_source_keywords(source_file: str) -> list:
    """从 source_file 路径中提取关键词列表，存入 ChromaDB list-type metadata 供 $contains 过滤"""
    keywords = []
    for pattern in _FILE_KEYWORD_PATTERNS:
        if pattern in source_file:
            keywords.append(pattern)
    if not keywords:
        # 回退：使用文件名不含扩展名的部分
        import os as _os
        stem = _os.path.splitext(_os.path.basename(source_file))[0]
        keywords.append(stem)
    return keywords


def doc_import_node(
    state: DocImportInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> DocImportOutput:
    """
    title: 文档导入
    desc: 使用结构化切分器按标题层级切分文档，直接存入本地Chroma向量库（无二次切分）
    integrations: 本地向量库 (Chroma)
    """
    ctx = runtime.context

    # 获取转换后的文档内容
    converted_contents = state.converted_contents if state.converted_contents else []
    converted_file_paths = state.converted_file_paths if state.converted_file_paths else []
    dataset_name = state.dataset_name
    max_level = state.max_level

    if not converted_contents:
        return DocImportOutput(
            doc_ids=[],
            chunk_metadata=[],
            success=False,
            message="没有有效的文档内容可导入"
        )

    # 初始化结构化切分器（仅按标题层级切分，不按Token拆分）
    chunker = StructuredChunker(
        max_level=max_level,
        include_heading_in_content=True
    )

    # 切分所有文档
    all_chunks: List[Dict[str, Any]] = []
    for doc_idx, content in enumerate(converted_contents):
        if content and isinstance(content, str) and content.strip():
            chunks = chunker.chunk_to_dicts(content)
            # 添加文档索引和源文件路径到元数据
            source_path = converted_file_paths[doc_idx] if doc_idx < len(converted_file_paths) else ""
            for chunk in chunks:
                chunk["metadata"]["doc_index"] = doc_idx
                chunk["metadata"]["source_file"] = source_path
            all_chunks.extend(chunks)
            logger.info(
                f"文档 {doc_idx + 1} 切分为 {len(chunks)} 个结构化切片，源文件: {source_path}"
            )

    if not all_chunks:
        return DocImportOutput(
            doc_ids=[],
            chunk_metadata=[],
            success=False,
            message="切分后没有有效的文档内容"
        )

    # 构建 LangChain Document 列表（不再使用 Coze SDK 的 KnowledgeDocument）
    documents: List[LangchainDocument] = []
    doc_ids: List[str] = []

    for chunk in all_chunks:
        content = chunk.get("content", "")
        if not content or not isinstance(content, str) or not content.strip():
            continue

        metadata = chunk.get("metadata", {})
        source_file = metadata.get("source_file", "")
        hierarchy_path = chunk.get("hierarchy_path", "")
        heading_title = chunk.get("heading_title", "")

        # 生成唯一chunk_id（基于内容和来源的哈希）
        chunk_id = hashlib.sha256(
            f"{dataset_name}:{source_file}:{hierarchy_path}:{content[:200]}".encode()
        ).hexdigest()
        doc_ids.append(chunk_id)

        # 提取文件名中的关键词，用于 ChromaDB list-type metadata $contains 过滤
        source_keywords = _extract_source_keywords(source_file)

        doc = LangchainDocument(
            page_content=content.strip(),
            metadata={
                "chunk_id": chunk_id,
                "source_file": source_file,
                "source_keywords": source_keywords,
                "hierarchy_path": hierarchy_path,
                "heading_title": heading_title,
                "level": chunk.get("level", 0),
                "dataset_name": dataset_name,
            }
        )
        documents.append(doc)

    if not documents:
        return DocImportOutput(
            doc_ids=[],
            chunk_metadata=[],
            success=False,
            message="没有有效的文档可导入"
        )

    try:
        # 初始化 embedding 和向量库
        embeddings = EmbeddingFactory.create()
        vector_store = VectorStoreFactory.create(
            collection_name=dataset_name,
            embedding_function=embeddings,
        )

        # 直接存入向量库（无二次切分！这是相比Coze SDK的关键改进）
        chroma_ids = vector_store.add_documents(documents)
        logger.info(
            f"成功导入 {len(chroma_ids)} 个切片到向量库 {dataset_name} "
            f"(无二次切分，完全保留结构化切分结果)"
        )

        # 统计各层级切片数量
        level_counts: Dict[int, int] = {}
        for chunk in all_chunks:
            level = chunk.get("level", 0)
            level_counts[level] = level_counts.get(level, 0) + 1
        logger.info(f"层级分布: {level_counts}")

        # 提取切片元数据用于可视化
        chunk_metadata: List[Dict[str, Any]] = []
        for i, chunk in enumerate(all_chunks):
            content_text = chunk.get("content", "")
            chunk_metadata.append({
                "level": chunk.get("level", 1),
                "heading_title": chunk.get("heading_title", ""),
                "hierarchy_path": chunk.get("hierarchy_path", ""),
                "content": content_text,
                "char_count": len(content_text),
                "chunk_index": i
            })

        return DocImportOutput(
            doc_ids=doc_ids,
            chunk_metadata=chunk_metadata,
            success=True,
            message=f"成功导入 {len(doc_ids)} 个切片 (层级分布: {level_counts})，无二次切分"
        )

    except Exception as e:
        logger.error(f"文档导入异常: {e}")
        import traceback
        traceback.print_exc()
        return DocImportOutput(
            doc_ids=[],
            success=False,
            message=f"导入异常: {str(e)}"
        )
