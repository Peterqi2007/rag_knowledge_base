#!/usr/bin/env python3
"""
批量生成问答对脚本
为知识库中每个财报/研报文档生成3-5个高质量问答对
"""

import os
import json
import time
import re
import logging
from typing import List, Dict, Any

from coze_coding_dev_sdk import LLMClient
from coze_coding_utils.runtime_ctx.context import new_context
from langchain_core.messages import SystemMessage, HumanMessage
from jinja2 import Template

from tools.structured_chunker import StructuredChunker

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# 文档配置：每个财报/研报对应的数据提取版文件
# ============================================================
DOCUMENTS = [
    {
        "file": "assets/中兴通讯股份有限公司财报数据提取.md",
        "company_name": "中兴通讯股份有限公司",
        "doc_type": "财报",
    },
    {
        "file": "assets/深圳市腾讯计算机系统有限公司财报数据提取.md",
        "company_name": "深圳市腾讯计算机系统有限公司",
        "doc_type": "财报",
    },
    {
        "file": "assets/阿里巴巴集团控股有限公司财报数据提取.md",
        "company_name": "阿里巴巴集团控股有限公司",
        "doc_type": "财报",
    },
    {
        "file": "assets/海尔集团公司财报数据提取.md",
        "company_name": "海尔集团公司",
        "doc_type": "财报",
    },
    {
        "file": "assets/小米科技有限责任公司财报数据提取.md",
        "company_name": "小米科技有限责任公司",
        "doc_type": "财报",
    },
    {
        "file": "assets/国海证券股份有限公司财报数据提取.md",
        "company_name": "国海证券股份有限公司",
        "doc_type": "财报",
    },
    {
        "file": "assets/东方财富信息股份有限公司研报数据提取.md",
        "company_name": "东方财富信息股份有限公司",
        "doc_type": "研报",
    },
    {
        "file": "assets/江苏艾森半导体材料股份有限公司研报数据.md",
        "company_name": "江苏艾森半导体材料股份有限公司",
        "doc_type": "研报",
    },
    {
        "file": "assets/泸州老窖股份有限公司研报数据提取.md",
        "company_name": "泸州老窖股份有限公司",
        "doc_type": "研报",
    },
    {
        "file": "assets/苏州信诺维医药科技股份有限公司.md",
        "company_name": "苏州信诺维医药科技股份有限公司",
        "doc_type": "研报",
        "large_file": True,  # 标记为大文件，需要分段处理
    },
]


def read_file_content(file_path: str) -> str:
    """读取文件内容"""
    workspace = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
    full_path = os.path.join(workspace, file_path) if not os.path.isabs(file_path) else file_path
    with open(full_path, 'r', encoding='utf-8') as f:
        return f.read()


def truncate_content(content: str, max_chars: int = 30000) -> str:
    """截断内容到指定字符数，保留开头和结尾"""
    if len(content) <= max_chars:
        return content
    half = max_chars // 2
    return content[:half] + "\n\n... [内容过长已截断] ...\n\n" + content[-half:]


def extract_key_sections(content: str, max_chars: int = 30000) -> str:
    """
    对大文件提取关键章节（一级和二级标题下的内容），
    优先保留包含财务数据的章节
    """
    chunker = StructuredChunker(max_level=2)
    chunks = chunker.chunk(content)

    # 优先级关键词：包含这些词的章节优先
    priority_keywords = [
        "财务", "利润", "收入", "资产", "负债", "现金", "营收",
        "净利润", "毛利率", "费用", "投资", "业务", "产品",
        "风险", "盈利", "预测", "指标", "比率",
    ]

    priority_chunks: List[str] = []
    other_chunks: List[str] = []

    for chunk in chunks:
        title = chunk.heading_title
        text = chunk.content
        is_priority = any(kw in title for kw in priority_keywords)
        if is_priority:
            priority_chunks.append(f"### {title}\n{text}")
        else:
            other_chunks.append(f"### {title}\n{text}")

    # 先加优先章节，再加其他章节，直到达到长度限制
    result_parts: List[str] = []
    current_len = 0

    for part in priority_chunks + other_chunks:
        if current_len + len(part) > max_chars:
            break
        result_parts.append(part)
        current_len += len(part)

    if not result_parts:
        # 如果按章节提取失败，直接截断
        return truncate_content(content, max_chars)

    return "\n\n".join(result_parts)


def parse_qa_response(response_content: Any) -> List[Dict[str, str]]:
    """解析LLM返回的问答对JSON"""
    # 处理响应内容
    text = ""
    if isinstance(response_content, str):
        text = response_content.strip()
    elif isinstance(response_content, list):
        text_parts: List[str] = []
        for item in response_content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))
        text = " ".join(text_parts).strip()
    else:
        text = str(response_content).strip()

    # 提取JSON数组
    json_match = re.search(r'\[[\s\S]*\]', text)
    if not json_match:
        logger.warning(f"无法从响应中提取JSON数组: {text[:200]}")
        return []

    json_str = json_match.group(0)
    try:
        qa_list = json.loads(json_str)
    except json.JSONDecodeError:
        logger.warning(f"JSON解析失败: {json_str[:200]}")
        return []

    # 验证字段完整性
    valid_qa: List[Dict[str, str]] = []
    required_fields = {"question", "answer", "category", "source_section"}
    for item in qa_list:
        if isinstance(item, dict) and required_fields.issubset(item.keys()):
            valid_qa.append({
                "question": str(item["question"]),
                "answer": str(item["answer"]),
                "category": str(item["category"]),
                "source_section": str(item["source_section"]),
            })

    return valid_qa


def generate_qa_for_document(
    client: LLMClient,
    doc_info: Dict[str, Any],
    sp: str,
    up_template: Template,
) -> List[Dict[str, Any]]:
    """为单个文档生成问答对"""
    file_path = doc_info["file"]
    company_name = doc_info["company_name"]
    doc_type = doc_info["doc_type"]
    is_large = doc_info.get("large_file", False)

    logger.info(f"正在处理: {company_name} ({doc_type}) - {file_path}")

    # 读取文件内容
    content = read_file_content(file_path)

    # 大文件提取关键章节
    if is_large or len(content) > 30000:
        processed_content = extract_key_sections(content, max_chars=30000)
        logger.info(f"  大文件，提取关键章节: {len(content)} -> {len(processed_content)} 字符")
    else:
        processed_content = content

    # 渲染用户提示词
    user_prompt = up_template.render(
        company_name=company_name,
        doc_type=doc_type,
        content=processed_content,
    )

    # 调用LLM
    messages = [
        SystemMessage(content=sp),
        HumanMessage(content=user_prompt),
    ]

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.invoke(
                messages=messages,
                model="doubao-seed-2-0-lite-260215",
                temperature=0.3,
                max_completion_tokens=4096,
            )
            qa_list = parse_qa_response(response.content)
            if qa_list:
                # 为每个问答对添加来源文档信息
                for qa in qa_list:
                    qa["source_file"] = file_path
                    qa["company_name"] = company_name
                logger.info(f"  ✓ 生成 {len(qa_list)} 个问答对")
                return qa_list
            else:
                logger.warning(f"  第 {attempt+1} 次: 未解析到有效问答对，重试...")
        except Exception as e:
            logger.warning(f"  第 {attempt+1} 次调用失败: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)

    logger.error(f"  ✗ {company_name} 生成失败，跳过")
    return []


def main():
    """主函数：批量生成问答对"""
    workspace = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")

    # 加载LLM配置
    cfg_path = os.path.join(workspace, "config/qa_generation_llm_cfg.json")
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    sp = cfg.get("sp", "")
    up_template = Template(cfg.get("up", ""))

    # 初始化LLM客户端
    ctx = new_context(method="invoke")
    client = LLMClient(ctx=ctx)

    # 批量生成
    all_qa: List[Dict[str, Any]] = []
    success_count = 0
    fail_count = 0

    for i, doc_info in enumerate(DOCUMENTS):
        logger.info(f"\n[{i+1}/{len(DOCUMENTS)}] 处理文档: {doc_info['company_name']}")
        qa_list = generate_qa_for_document(client, doc_info, sp, up_template)
        if qa_list:
            all_qa.extend(qa_list)
            success_count += 1
        else:
            fail_count += 1

        # 避免请求过快
        if i < len(DOCUMENTS) - 1:
            time.sleep(1)

    # 保存结果
    output_path = os.path.join(workspace, "assets/qa_pairs.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_qa, f, ensure_ascii=False, indent=2)

    # 统计
    logger.info(f"\n{'='*60}")
    logger.info(f"生成完成！")
    logger.info(f"  成功: {success_count} 个文档")
    logger.info(f"  失败: {fail_count} 个文档")
    logger.info(f"  总问答对数: {len(all_qa)}")

    # 按公司统计
    company_counts: Dict[str, int] = {}
    for qa in all_qa:
        company = qa.get("company_name", "未知")
        company_counts[company] = company_counts.get(company, 0) + 1

    logger.info(f"\n按公司统计:")
    for company, count in sorted(company_counts.items()):
        logger.info(f"  {company}: {count} 个问答对")

    # 按类别统计
    category_counts: Dict[str, int] = {}
    for qa in all_qa:
        cat = qa.get("category", "未知")
        category_counts[cat] = category_counts.get(cat, 0) + 1

    logger.info(f"\n按类别统计:")
    for cat, count in sorted(category_counts.items()):
        logger.info(f"  {cat}: {count} 个问答对")

    logger.info(f"\n结果已保存到: {output_path}")

    return all_qa


if __name__ == "__main__":
    main()
