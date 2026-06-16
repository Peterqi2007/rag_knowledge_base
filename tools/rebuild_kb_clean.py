#!/usr/bin/env python3
"""
从零重建知识库脚本 - 使用ChunkConfig禁用SDK二次切分
用法: PYTHONPATH=src:src python3 tools/rebuild_kb_clean.py
"""
import os
import sys
import json
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

# ===== 配置 =====
# 使用全新数据集名，完全隔离旧数据
DATASET_NAME = "fin_reports_v8"
MAX_LEVEL = 3
MIN_CHUNK_CHARS = 150
MAX_CHUNK_CHARS = 3000
BATCH_SIZE = 20
# 需要去重的文件（内容与其他文件完全相同）
DUP_FILES = {"中兴通讯财报.md", "数据——中兴.md"}

WORKSPACE = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
ASSETS_DIR = os.path.join(WORKSPACE, "assets")
MAPPING_DIR = os.path.join(WORKSPACE, "doc_mappings")


def main():
    sys.path.insert(0, os.path.join(WORKSPACE, "src"))
    from tools.structured_chunker import StructuredChunker
    from coze_coding_dev_sdk import KnowledgeClient, Config, KnowledgeDocument, DataSourceType
    from coze_coding_dev_sdk.knowledge.models import ChunkConfig

    client = KnowledgeClient(config=Config())

    # ===== ChunkConfig: 禁用SDK二次切分 =====
    # separator=日文片假名，文本中不可能出现，SDK找不到分隔符就不会切
    # max_tokens=999999，远大于任何报表，token上限也不会触发切分
    chunk_config = ChunkConfig(separator="ァ", max_tokens=999999)

    # ===== Step 1: 收集md文件并导入到新数据集 =====
    md_files = sorted([
        f for f in os.listdir(ASSETS_DIR)
        if f.endswith(".md") and not f.startswith(".") and f not in DUP_FILES
    ])
    logging.info(f"发现 {len(md_files)} 个md文件待导入到数据集: {DATASET_NAME}")
    logging.info(f"ChunkConfig: separator='ァ', max_tokens=999999 (禁用SDK二次切分)")

    chunker = StructuredChunker(
        max_level=MAX_LEVEL,
        min_chunk_chars=MIN_CHUNK_CHARS,
        max_chunk_chars=MAX_CHUNK_CHARS,
    )

    all_mappings = {}
    total_chunks_imported = 0

    for idx, fname in enumerate(md_files):
        fpath = os.path.join(ASSETS_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()

        if not content.strip():
            logging.warning(f"  [{idx+1}] {fname} 为空，跳过")
            continue

        # 切分（传入filename，让chunker自动识别数据提取类文件）
        chunks = chunker.chunk(content, filename=fname)
        valid_chunks = [c for c in chunks if c.content.strip()]

        if not valid_chunks:
            logging.warning(f"  [{idx+1}] {fname} 无有效切片，跳过")
            continue

        # 标记文件类型
        is_data_ext = chunker._is_data_extraction_file(fname)
        logging.info(f"  [{idx+1}/{len(md_files)}] {fname}: {len(valid_chunks)} 个切片 {'[数据提取专用策略]' if is_data_ext else ''}")

        # 分批导入
        doc_ids = []
        for batch_start in range(0, len(valid_chunks), BATCH_SIZE):
            batch = valid_chunks[batch_start:batch_start + BATCH_SIZE]
            documents = []
            for c in batch:
                # SDK不做二次切分，直接用原始content
                # 每个切片已经是StructuredChunker精心切分的结果
                documents.append(
                    KnowledgeDocument(
                        source=DataSourceType.TEXT,
                        raw_data=c.content,
                    )
                )

            try:
                resp = client.add_documents(
                    documents=documents,
                    table_name=DATASET_NAME,
                    chunk_config=chunk_config,
                )
                if resp.doc_ids:
                    doc_ids.extend(resp.doc_ids)
                else:
                    logging.warning(f"    批次 {batch_start//BATCH_SIZE} 无doc_ids返回")
            except Exception as e:
                logging.error(f"    批次导入失败: {e}")
                continue

            time.sleep(0.3)

        # 构建映射
        for i, (chunk, doc_id) in enumerate(zip(valid_chunks, doc_ids)):
            all_mappings[doc_id] = {
                "source_file": f"assets/{fname}",
                "hierarchy_path": chunk.hierarchy_path,
                "heading_title": chunk.heading_title,
            }

        total_chunks_imported += len(doc_ids)
        logging.info(f"    ✓ 导入 {len(doc_ids)} 条, 映射 {len(doc_ids)} 条")

    # ===== Step 2: 保存映射到新文件 =====
    os.makedirs(MAPPING_DIR, exist_ok=True)
    mapping_path = os.path.join(MAPPING_DIR, f"{DATASET_NAME}.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(all_mappings, f, ensure_ascii=False, indent=2)

    logging.info(f"\n{'='*60}")
    logging.info(f"完成! 总导入: {total_chunks_imported} 切片, 映射: {len(all_mappings)} 条")
    logging.info(f"映射保存: {mapping_path}")
    logging.info(f"数据集名: {DATASET_NAME}")

    # 统计
    src_counts = {}
    for v in all_mappings.values():
        n = v["source_file"].split("/")[-1]
        src_counts[n] = src_counts.get(n, 0) + 1
    logging.info("来源分布:")
    for n, c in sorted(src_counts.items()):
        logging.info(f"  {n}: {c}")


if __name__ == "__main__":
    main()
