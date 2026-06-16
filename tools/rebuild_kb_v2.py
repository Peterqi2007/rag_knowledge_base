#!/usr/bin/env python3
"""
重建知识库脚本 - 先清理旧数据再导入
用法: PYTHONPATH=src:src python3 tools/rebuild_kb_v2.py
"""
import os
import sys
import json
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

# ===== 配置 =====
DATASET_NAME = "knowledge_base"
MAX_LEVEL = 3
MIN_CHUNK_CHARS = 100
MAX_CHUNK_CHARS = 8000
BATCH_SIZE = 20

WORKSPACE = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
ASSETS_DIR = os.path.join(WORKSPACE, "assets")
MAPPING_DIR = os.path.join(WORKSPACE, "doc_mappings")

# 需要清理的旧数据集
OLD_DATASETS = ["knowledge_base", "zte_knowledge", "zte_source_test"]


def main():
    sys.path.insert(0, os.path.join(WORKSPACE, "src"))
    from tools.structured_chunker import StructuredChunker
    from coze_coding_dev_sdk import KnowledgeClient, Config, KnowledgeDocument, DataSourceType

    # ===== Step 1: 清理旧数据集 =====
    client = KnowledgeClient(config=Config())
    
    for ds_name in OLD_DATASETS:
        try:
            logging.info(f"尝试删除旧数据集: {ds_name}")
            resp = client.delete_dataset(table_name=ds_name)
            logging.info(f"  删除 {ds_name}: code={getattr(resp, 'code', '?')}, msg={getattr(resp, 'msg', '')}")
            time.sleep(1)
        except Exception as e:
            logging.warning(f"  删除 {ds_name} 失败（可能不存在）: {e}")

    # ===== Step 2: 创建新数据集 =====
    try:
        resp = client.create_dataset(table_name=DATASET_NAME)
        logging.info(f"创建数据集 {DATASET_NAME}: code={getattr(resp, 'code', '?')}, msg={getattr(resp, 'msg', '')}")
        time.sleep(2)
    except Exception as e:
        logging.warning(f"创建数据集失败（可能已存在）: {e}")

    # ===== Step 3: 收集md文件并导入 =====
    md_files = sorted([
        f for f in os.listdir(ASSETS_DIR)
        if f.endswith(".md")
    ])
    logging.info(f"发现 {len(md_files)} 个md文件待导入")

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

        # 切分
        chunks = chunker.chunk(content)
        valid_chunks = [c for c in chunks if c.content.strip()]

        if not valid_chunks:
            logging.warning(f"  [{idx+1}] {fname} 无有效切片，跳过")
            continue

        logging.info(f"  [{idx+1}/{len(md_files)}] {fname}: {len(valid_chunks)} 个切片")

        # 分批导入
        doc_ids = []
        for batch_start in range(0, len(valid_chunks), BATCH_SIZE):
            batch = valid_chunks[batch_start:batch_start + BATCH_SIZE]
            documents = []
            for c in batch:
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

    # ===== Step 4: 保存映射 =====
    os.makedirs(MAPPING_DIR, exist_ok=True)
    mapping_path = os.path.join(MAPPING_DIR, f"{DATASET_NAME}.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(all_mappings, f, ensure_ascii=False, indent=2)

    logging.info(f"\n{'='*60}")
    logging.info(f"完成! 总导入: {total_chunks_imported} 切片, 映射: {len(all_mappings)} 条")
    logging.info(f"映射保存: {mapping_path}")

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
