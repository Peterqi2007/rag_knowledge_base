"""
批量导入脚本 - 构建knowledge_base知识库
1. 将docx文件转换为.md文件
2. 收集所有.md文件（转换得到的 + 直接导入的）
3. 结构化切分 + 导入知识库
4. 构建doc_id映射表
"""
import os
import sys
import glob
import logging
import time
from typing import List, Dict, Any

# 添加项目路径
sys.path.insert(0, os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects"))
sys.path.insert(0, os.path.join(os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects"), "src"))

from docx import Document
from tools.structured_chunker import StructuredChunker
from storage.doc_mapping import DocMappingStore
from graphs.nodes.doc_convert_node import DocxToMarkdownConverter
from coze_coding_dev_sdk import KnowledgeClient, Config, KnowledgeDocument, DataSourceType, ChunkConfig

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DATASET_NAME = "knowledge_base"
MAX_LEVEL = 3
ASSETS_DIR = os.path.join(os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects"), "assets")


def convert_docx_to_md(docx_path: str) -> str:
    """将docx文件转换为md文件，并保存"""
    converter = DocxToMarkdownConverter()
    doc = Document(docx_path)
    md_content = converter.convert(doc)
    
    # 保存转换后的.md文件
    base_name = os.path.splitext(os.path.basename(docx_path))[0]
    md_path = os.path.join(ASSETS_DIR, f"{base_name}.md")
    
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    logger.info(f"  转换完成: {docx_path} -> {md_path} ({len(md_content)} 字符)")
    return md_path, md_content


def collect_files() -> Dict[str, List[str]]:
    """
    收集所有需要处理的文件
    
    Returns:
        {
            "docx": [需要转换的docx文件路径列表],
            "md_direct": [直接导入的md文件路径列表]
        }
    """
    # 收集所有docx文件
    docx_files = sorted(glob.glob(os.path.join(ASSETS_DIR, "*.docx")))
    
    # 收集所有md文件
    all_md_files = sorted(glob.glob(os.path.join(ASSETS_DIR, "*.md")))
    
    # 确定哪些md文件是"直接导入"的（不是从docx转换来的同名md）
    # 规则：如果一个md文件没有对应的同名docx，则视为直接导入的
    docx_basenames = set()
    for docx_path in docx_files:
        base_name = os.path.splitext(os.path.basename(docx_path))[0]
        docx_basenames.add(base_name)
    
    md_direct_files: List[str] = []
    for md_path in all_md_files:
        md_base = os.path.splitext(os.path.basename(md_path))[0]
        # 如果这个md文件名不以任何docx文件名开头，则视为直接导入
        is_converted = False
        for docx_base in docx_basenames:
            if md_base == docx_base:
                is_converted = True
                break
        if not is_converted:
            md_direct_files.append(md_path)
    
    return {
        "docx": docx_files,
        "md_direct": md_direct_files
    }


def process_and_import(
    client: KnowledgeClient,
    all_md_data: List[Dict[str, str]],
    dataset_name: str,
    max_level: int
) -> Dict[str, Any]:
    """
    切分并导入所有md文件到知识库
    
    Args:
        client: 知识库客户端
        all_md_data: [{"path": "文件路径", "content": "md内容"}]
        dataset_name: 数据集名称
        max_level: 最大切分层级
    
    Returns:
        导入结果统计
    """
    chunker = StructuredChunker(max_level=max_level, min_chunk_chars=100, max_chunk_chars=8000, include_heading_in_content=True)
    all_chunks: List[Dict[str, Any]] = []
    
    # 切分所有文档（使用相对路径作为source_file）
    workspace = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
    for md_item in all_md_data:
        file_path = md_item["path"]
        content = md_item["content"]
        
        if not content or not content.strip():
            logger.warning(f"  跳过空文件: {file_path}")
            continue
        
        # 转换为相对路径
        rel_path = file_path
        if file_path.startswith(workspace):
            rel_path = file_path[len(workspace):].lstrip("/")
        
        chunks = chunker.chunk_to_dicts(content)
        for chunk in chunks:
            chunk["metadata"]["source_file"] = rel_path
        all_chunks.extend(chunks)
        logger.info(f"  切分: {os.path.basename(file_path)} -> {len(chunks)} 个切片")
    
    if not all_chunks:
        return {"success": False, "message": "没有有效的切片"}
    
    logger.info(f"\n总切片数: {len(all_chunks)}")
    
    # 分批导入（每批最多100个，避免API超时）
    batch_size = 100
    total_imported = 0
    total_doc_ids: List[str] = []
    
    for batch_start in range(0, len(all_chunks), batch_size):
        batch_end = min(batch_start + batch_size, len(all_chunks))
        batch_chunks = all_chunks[batch_start:batch_end]
        
        logger.info(f"\n导入批次 {batch_start // batch_size + 1}: 切片 {batch_start+1}-{batch_end}")
        
        # 构建文档列表
        documents: List[KnowledgeDocument] = []
        for chunk in batch_chunks:
            content = chunk.get("content", "")
            if content and isinstance(content, str) and content.strip():
                documents.append(
                    KnowledgeDocument(
                        source=DataSourceType.TEXT,
                        raw_data=content.strip()
                    )
                )
        
        chunk_config = ChunkConfig(
            separator="\n\n",
            max_tokens=2000,
            remove_extra_spaces=True,
            remove_urls_emails=False
        )
        
        try:
            response = client.add_documents(
                documents=documents,
                table_name=dataset_name,
                chunk_config=chunk_config
            )
            
            if response.code == 0:
                doc_ids = response.doc_ids if response.doc_ids else []
                total_doc_ids.extend(doc_ids)
                total_imported += len(doc_ids)
                logger.info(f"  批次导入成功: {len(doc_ids)} 个文档")
            else:
                logger.error(f"  批次导入失败: {response.msg}")
        except Exception as e:
            logger.error(f"  批次导入异常: {e}")
        
        # 批次间暂停，避免API限流
        if batch_end < len(all_chunks):
            time.sleep(2)
    
    # 构建映射表
    mappings: List[Dict[str, Any]] = []
    for i, doc_id in enumerate(total_doc_ids):
        if i < len(all_chunks):
            chunk = all_chunks[i]
            metadata = chunk.get("metadata", {})
            mappings.append({
                "doc_id": doc_id,
                "source_file": metadata.get("source_file", ""),
                "hierarchy_path": chunk.get("hierarchy_path", ""),
                "heading_title": chunk.get("heading_title", ""),
            })
    
    if mappings:
        store = DocMappingStore()
        store.save_mappings(dataset_name, mappings)
        logger.info(f"\n已保存 {len(mappings)} 条 doc_id 映射到 {dataset_name}")
    
    return {
        "success": True,
        "total_chunks": len(all_chunks),
        "total_imported": total_imported,
        "total_doc_ids": len(total_doc_ids),
        "mappings_saved": len(mappings)
    }


def main():
    logger.info("=" * 60)
    logger.info(f"开始构建知识库: {DATASET_NAME}")
    logger.info("=" * 60)
    
    # 1. 收集文件
    logger.info("\n[步骤1] 收集文件...")
    file_info = collect_files()
    docx_files = file_info["docx"]
    md_direct_files = file_info["md_direct"]
    
    logger.info(f"  需要转换的docx文件: {len(docx_files)} 个")
    for f in docx_files:
        logger.info(f"    - {os.path.basename(f)}")
    
    logger.info(f"  直接导入的md文件: {len(md_direct_files)} 个")
    for f in md_direct_files:
        logger.info(f"    - {os.path.basename(f)}")
    
    # 2. 转换docx为md
    logger.info("\n[步骤2] 转换docx文件为md...")
    converted_md_data: List[Dict[str, str]] = []
    for docx_path in docx_files:
        try:
            md_path, md_content = convert_docx_to_md(docx_path)
            converted_md_data.append({"path": md_path, "content": md_content})
        except Exception as e:
            logger.error(f"  转换失败: {docx_path} - {e}")
    
    logger.info(f"  成功转换: {len(converted_md_data)} 个文件")
    
    # 3. 读取直接导入的md文件
    logger.info("\n[步骤3] 读取直接导入的md文件...")
    direct_md_data: List[Dict[str, str]] = []
    for md_path in md_direct_files:
        try:
            with open(md_path, 'r', encoding='utf-8') as f:
                content = f.read()
            direct_md_data.append({"path": md_path, "content": content})
            logger.info(f"  读取: {os.path.basename(md_path)} ({len(content)} 字符)")
        except Exception as e:
            logger.error(f"  读取失败: {md_path} - {e}")
    
    # 4. 合并所有md数据
    all_md_data = converted_md_data + direct_md_data
    logger.info(f"\n[步骤4] 合并后共 {len(all_md_data)} 个md文件待导入")
    
    # 5. 切分 + 导入 + 建映射
    logger.info("\n[步骤5] 切分、导入知识库、构建映射表...")
    knowledge_config = Config()
    client = KnowledgeClient(config=knowledge_config)
    
    result = process_and_import(
        client=client,
        all_md_data=all_md_data,
        dataset_name=DATASET_NAME,
        max_level=MAX_LEVEL
    )
    
    # 6. 输出结果
    logger.info("\n" + "=" * 60)
    logger.info("导入完成!")
    logger.info(f"  总切片数: {result.get('total_chunks', 0)}")
    logger.info(f"  导入成功: {result.get('total_imported', 0)}")
    logger.info(f"  映射条数: {result.get('mappings_saved', 0)}")
    logger.info(f"  知识库名: {DATASET_NAME}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
