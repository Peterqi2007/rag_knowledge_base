"""
切片可视化节点
将切片结果可视化为树状结构和统计报告
"""
import os
from typing import Dict, Any, List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import ChunkVisualizeInput, ChunkVisualizeOutput


def chunk_visualize_node(
    state: ChunkVisualizeInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> ChunkVisualizeOutput:
    """
    title: 切片结构可视化
    desc: 将切片结果可视化为树状结构、统计报告和层级分布图
    """
    ctx = runtime.context
    
    chunk_metadata = state.chunk_metadata
    doc_ids = state.doc_ids
    
    if not chunk_metadata:
        return ChunkVisualizeOutput(
            visualization_result="## 📊 切片可视化报告\n\n⚠️ 无切片数据",
            success=True,
            message="无切片数据"
        )
    
    # 统计信息
    total_chunks = len(chunk_metadata)
    level_counts: Dict[int, int] = {}
    heading_titles: Dict[int, List[str]] = {}
    char_stats: List[int] = []
    
    for chunk in chunk_metadata:
        level = chunk.get("level", 1)
        level_counts[level] = level_counts.get(level, 0) + 1
        
        title = chunk.get("heading_title", "未命名")
        if level not in heading_titles:
            heading_titles[level] = []
        heading_titles[level].append(title)
        
        # 获取字符数
        content = chunk.get("content", "")
        char_count = chunk.get("char_count", len(content))
        char_stats.append(char_count)
    
    # 构建可视化报告
    report_lines = []
    
    # 标题
    report_lines.append("## 📊 切片结构可视化报告")
    report_lines.append("")
    
    # 基础统计
    report_lines.append("### 📈 基础统计")
    report_lines.append("")
    report_lines.append(f"| 指标 | 数值 |")
    report_lines.append(f"|------|------|")
    report_lines.append(f"| 📄 总切片数 | **{total_chunks}** |")
    report_lines.append(f"| 📁 文档ID数 | {len(doc_ids)} |")
    if char_stats:
        report_lines.append(f"| 📝 总字符数 | {sum(char_stats):,} |")
        report_lines.append(f"| 📊 平均字符数 | {sum(char_stats) // len(char_stats):,} |")
        report_lines.append(f"| 📈 最大字符数 | {max(char_stats):,} |")
        report_lines.append(f"| 📉 最小字符数 | {min(char_stats):,} |")
    report_lines.append("")
    
    # 层级分布
    report_lines.append("### 🏗️ 层级分布")
    report_lines.append("")
    report_lines.append("| 层级 | 数量 | 占比 | 分布图 |")
    report_lines.append("|------|------|------|--------|")
    
    for level in sorted(level_counts.keys()):
        count = level_counts[level]
        ratio = count / total_chunks * 100
        bar = "█" * int(ratio / 5)  # 每5%一个方块
        report_lines.append(f"| Level {level} | {count} | {ratio:.1f}% | {bar} |")
    report_lines.append("")
    
    # 树状结构
    report_lines.append("### 🌳 层级树状结构")
    report_lines.append("")
    report_lines.append("```")
    
    # 构建树
    tree_lines: List[str] = []
    for level in sorted(heading_titles.keys()):
        indent = "  " * (level - 1)
        prefix = "├─" if level > 1 else "📌"
        for i, title in enumerate(heading_titles[level]):
            # 截断过长的标题
            display_title = title[:40] + "..." if len(title) > 40 else title
            if i == len(heading_titles[level]) - 1 and level > 1:
                tree_lines.append(f"{indent}└─ [{display_title}]")
            else:
                tree_lines.append(f"{indent}{prefix} [{display_title}]")
    
    # 限制树状图行数
    if len(tree_lines) > 30:
        report_lines.extend(tree_lines[:30])
        report_lines.append(f"... 等共 {len(tree_lines)} 个节点")
    else:
        report_lines.extend(tree_lines)
    
    report_lines.append("```")
    report_lines.append("")
    
    # 详细切片列表（折叠）
    report_lines.append("### 📋 切片详情")
    report_lines.append("")
    report_lines.append("<details>")
    report_lines.append("<summary>点击展开查看所有切片信息</summary>")
    report_lines.append("")
    report_lines.append("| # | 层级 | 标题 | 字符数 | 路径 |")
    report_lines.append("|---|------|------|--------|------|")
    
    for i, chunk in enumerate(chunk_metadata[:50], 1):  # 最多显示50个
        level = chunk.get("level", 1)
        title = chunk.get("heading_title", "未命名")[:20]
        char_count = chunk.get("char_count", len(chunk.get("content", "")))
        path = chunk.get("hierarchy_path", "")[:30]
        report_lines.append(f"| {i} | L{level} | {title} | {char_count:,} | {path}... |")
    
    if len(chunk_metadata) > 50:
        report_lines.append(f"| ... | ... | ... | ... | 还有 {len(chunk_metadata) - 50} 个切片 |")
    
    report_lines.append("")
    report_lines.append("</details>")
    
    visualization_result = "\n".join(report_lines)
    
    return ChunkVisualizeOutput(
        visualization_result=visualization_result,
        success=True,
        message=f"生成可视化报告: {total_chunks}个切片, {len(level_counts)}个层级"
    )
