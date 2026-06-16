"""
为现有知识库补建映射表工具

使用方法:
    python tools/rebuild_mapping.py --dataset zte_knowledge --doc-path assets/数据——中兴.md

原理:
    1. 读取原始文档
    2. 使用structured_chunker重新切分
    3. 搜索知识库中的文档，通过内容匹配找到对应的doc_id
    4. 衡建映射表
"""
import os
import sys
import json
import argparse
from typing import List, Dict, Any, Optional

# 添加项目路径
sys.path.insert(0, os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects"))
sys.path.insert(0, os.path.join(os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects"), "src"))

from tools.structured_chunker import StructuredChunker
from storage.doc_mapping import DocMappingStore
from coze_coding_dev_sdk import KnowledgeClient, Config


def search_by_content(
    client: KnowledgeClient,
    dataset_name: str,
    content: str,
    top_k: int = 5
) -> Optional[str]:
    """
    通过内容搜索知识库，返回最匹配的doc_id
    
    Args:
        client: 知识库客户端
        dataset_name: 数据集名称
        content: 文档内容（使用前100字符搜索）
        top_k: 返回结果数
    
    Returns:
        最匹配的doc_id，如果没有匹配则返回None
    """
    # 使用内容前100字符作为搜索词
    query = content[:100].replace("\n", " ").strip()
    
    try:
        response = client.search(
            query=query,
            table_names=[dataset_name],
            top_k=top_k
        )
        
        if response.code == 0 and response.chunks:
            # 检查结果内容是否与查询内容匹配
            query_prefix = content[:50].strip()
            for chunk in response.chunks:
                result_content = chunk.content
                if query_prefix in result_content or result_content[:50] in content:
                    return chunk.doc_id
            
            # 如果没有精确匹配，返回第一个结果
            return response.chunks[0].doc_id
    except Exception as e:
        print(f"搜索失败: {e}")
    
    return None


def rebuild_mapping(
    dataset_name: str,
    doc_path: str,
    max_level: int = 3
) -> int:
    """
    为指定知识库补建映射表
    
    Args:
        dataset_name: 数据集名称
        doc_path: 原始文档路径
        max_level: 最大切分层级
    
    Returns:
        成功匹配的映射数量
    """
    print(f"\n=== 补建映射表 ===")
    print(f"数据集: {dataset_name}")
    print(f"文档路径: {doc_path}")
    
    # 1. 检查文档是否存在
    if not os.path.exists(doc_path):
        print(f"错误: 文档不存在 - {doc_path}")
        return 0
    
    # 2. 读取文档内容
    with open(doc_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print(f"文档大小: {len(content)} 字符")
    
    # 3. 使用切分器切分
    chunker = StructuredChunker(max_level=max_level)
    raw_chunks = chunker.chunk_to_dicts(content)
    
    # 添加source_file到元数据
    chunks: List[Dict[str, Any]] = []
    for chunk in raw_chunks:
        chunk["metadata"]["source_file"] = doc_path
        chunks.append(chunk)
    
    print(f"切分结果: {len(chunks)} 个切片")
    
    # 4. 初始化知识库客户端（不传ctx，用于命令行工具）
    knowledge_config = Config()
    client = KnowledgeClient(config=knowledge_config)
    
    # 5. 为每个切片搜索匹配的doc_id
    mappings: List[Dict[str, Any]] = []
    matched_count = 0
    
    for i, chunk in enumerate(chunks):
        chunk_content = chunk.get("content", "")
        hierarchy_path = chunk.get("hierarchy_path", "")
        heading_title = chunk.get("heading_title", "")
        
        print(f"\n[{i+1}/{len(chunks)}] 匹配切片: {heading_title or '无标题'}")
        
        # 搜索匹配的doc_id
        doc_id = search_by_content(client, dataset_name, chunk_content)
        
        if doc_id:
            mappings.append({
                "doc_id": doc_id,
                "source_file": doc_path,
                "hierarchy_path": hierarchy_path,
                "heading_title": heading_title
            })
            matched_count += 1
            print(f"  ✓ 匹配成功: doc_id={doc_id}")
        else:
            print(f"  ✗ 未匹配")
    
    # 6. 保存映射表
    if mappings:
        store = DocMappingStore()
        store.save_mappings(dataset_name, mappings)
        print(f"\n✓ 已保存 {len(mappings)} 条映射到 {dataset_name}")
    else:
        print(f"\n✗ 没有匹配的映射，未保存")
    
    return matched_count


def main():
    parser = argparse.ArgumentParser(description="为现有知识库补建映射表")
    parser.add_argument("--dataset", required=True, help="数据集名称，如 zte_knowledge")
    parser.add_argument("--doc-path", required=True, help="原始文档路径，如 assets/数据——中兴.md")
    parser.add_argument("--max-level", type=int, default=3, help="最大切分层级，默认3")
    
    args = parser.parse_args()
    
    matched = rebuild_mapping(
        dataset_name=args.dataset,
        doc_path=args.doc_path,
        max_level=args.max_level
    )
    
    print(f"\n完成! 成功匹配 {matched} 条映射")


if __name__ == "__main__":
    main()
