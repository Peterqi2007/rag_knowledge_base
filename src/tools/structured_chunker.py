"""
结构化文本切分器 - 按照文档标题层级切分，保留层级路径信息
核心策略：
  1. Markdown表格为不可分割单元，整体保留不切分
  2. "数据提取"类文件使用专用分层切片（按顶级章节切分）
  3. 短切片合并、长切片按非表格段落切分
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from pydantic import BaseModel, Field


@dataclass
class HeadingNode:
    """标题节点"""
    level: int  # 标题级别 (1-6)
    title: str  # 标题文本
    start_line: int  # 起始行号
    end_line: int = -1  # 结束行号
    content: str = ""  # 该标题下的内容
    children: List["HeadingNode"] = field(default_factory=list)
    parent: Optional["HeadingNode"] = None


class StructuredChunk(BaseModel):
    """结构化切片"""
    content: str = Field(..., description="切片内容")
    hierarchy_path: List[str] = Field(default_factory=list, description="标题层级路径")
    level: int = Field(default=0, description="当前层级深度")
    heading_title: str = Field(default="", description="当前标题")
    start_line: int = Field(default=0, description="起始行号")
    end_line: int = Field(default=0, description="结束行号")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="额外元数据")

    def get_content_with_context(self, source_file: str = "") -> str:
        """
        获取带上下文前缀的切片内容（仅用于数据提取文件）

        在内容前注入公司名前缀，确保知识库二次切分后每个子片段仍包含公司名上下文。
        格式：公司名 + 层级标题（紧凑，避免被二次切分分离）

        Args:
            source_file: 源文件名（仅文件名，不含路径前缀）

        Returns:
            带上下文前缀的切片内容
        """
        # 从文件名提取公司名（去掉"财报数据提取"/"研报数据提取"/".md"等后缀）
        company_name = source_file.replace(".md", "")
        for suffix in ["财报数据提取", "研报数据提取", "数据提取"]:
            company_name = company_name.replace(suffix, "")
        company_name = company_name.strip()

        # 构建紧凑前缀：公司名 + 一级标题
        parts: List[str] = []
        if company_name:
            parts.append(company_name)
        # 只取一级标题（hierarchy_path的第一个元素），避免前缀过长
        if self.hierarchy_path:
            parts.append(self.hierarchy_path[0])

        if parts:
            # 用自然语言句子作为前缀，避免被知识库平台二次切分时与内容分离
            prefix_text = "、".join(parts)
            return f"以下是{prefix_text}的相关数据：\n{self.content}"
        return self.content


class StructuredChunker:
    """
    结构化文本切分器

    核心策略：
    - Markdown表格为不可分割单元，整体保留，不按行切分
    - 检测"数据提取"类文件，使用专用切片策略（按顶级章节切分，保持信息完整性）
    - 短切片合并（min_chunk_chars）
    - 长切片按非表格段落切分（max_chunk_chars），表格整体保留
    - 无标题文档智能分段
    - 纯标题切片过滤
    """

    HEADING_PATTERN = re.compile(r'^(#{1,6})\s+(.+)$')

    def __init__(
        self,
        max_level: int = 3,
        include_heading_in_content: bool = True,
        min_chunk_chars: int = 150,
        max_chunk_chars: int = 3000,
    ):
        self.max_level = max_level
        self.include_heading_in_content = include_heading_in_content
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars

    # ==================== 表格识别 ====================

    @staticmethod
    def _is_table_line(line: str) -> bool:
        """判断是否为Markdown表格行"""
        stripped = line.strip()
        return stripped.startswith('|') and stripped.endswith('|') and len(stripped) >= 3

    @staticmethod
    def _is_table_separator(line: str) -> bool:
        """判断是否为表格分隔行（|---|---|）"""
        stripped = line.strip()
        return bool(re.match(r'^\|[\s\-:]+\|[\s\-:|]*\|$', stripped))

    def _extract_table_blocks(self, lines: List[str]) -> List[Tuple[int, int]]:
        """
        识别连续的表格区域，返回[(start, end), ...]

        表格区域从第一个|开头的行开始，到最后一个|结尾的行结束。
        表格之间最多间隔1行空行仍视为连续表格。
        """
        blocks: List[Tuple[int, int]] = []
        i = 0
        while i < len(lines):
            if self._is_table_line(lines[i]) or self._is_table_separator(lines[i]):
                start = i
                # 向后扫描连续表格行（允许中间有1行空行或分隔行）
                gap = 0
                j = i + 1
                while j < len(lines):
                    if self._is_table_line(lines[j]) or self._is_table_separator(lines[j]):
                        gap = 0
                        j += 1
                    elif lines[j].strip() == '' and gap == 0:
                        # 允许1行空行
                        gap = 1
                        j += 1
                    else:
                        break
                end = j  # exclusive
                blocks.append((start, end))
                i = end
            else:
                i += 1
        return blocks

    # ==================== "数据提取"文件检测 ====================

    @staticmethod
    def _is_data_extraction_file(filename: str) -> bool:
        """
        判断是否为"数据提取"类文件

        特征：文件名包含"数据提取"或"数据"
        """
        return "数据提取" in filename or "研报数据" in filename

    # ==================== 核心切分方法 ====================

    def _is_heading_only(self, content: str) -> bool:
        """
        判断内容是否仅含标题行（无实质内容）
        """
        lines = content.strip().split('\n')
        non_heading_lines: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if self.HEADING_PATTERN.match(stripped):
                continue
            non_heading_lines.append(stripped)

        non_heading_text = ''.join(non_heading_lines)
        return len(non_heading_text) < 20

    def parse_headings(self, text: str) -> List[HeadingNode]:
        """解析文档中的所有标题，构建层级树"""
        lines = text.split('\n')
        all_headings: List[HeadingNode] = []

        for i, line in enumerate(lines):
            match = self.HEADING_PATTERN.match(line.strip())
            if match:
                level = len(match.group(1))
                title = match.group(2).strip()
                node = HeadingNode(level=level, title=title, start_line=i)
                all_headings.append(node)

        if not all_headings:
            return [HeadingNode(level=0, title="", start_line=0, end_line=len(lines), content=text)]

        root_nodes: List[HeadingNode] = []
        stack: List[HeadingNode] = []

        for heading in all_headings:
            while stack and stack[-1].level >= heading.level:
                stack.pop()

            if stack:
                heading.parent = stack[-1]
                stack[-1].children.append(heading)
            else:
                root_nodes.append(heading)

            stack.append(heading)

        all_headings_sorted = sorted(all_headings, key=lambda x: x.start_line)
        for i, heading in enumerate(all_headings_sorted):
            if i + 1 < len(all_headings_sorted):
                heading.end_line = all_headings_sorted[i + 1].start_line - 1
            else:
                heading.end_line = len(lines) - 1

            content_lines = lines[heading.start_line:heading.end_line + 1]
            heading.content = '\n'.join(content_lines)

        return root_nodes

    def _get_hierarchy_path(self, node: HeadingNode) -> List[str]:
        """获取标题的完整层级路径"""
        path: List[str] = []
        current = node
        while current is not None and current.title:
            path.insert(0, current.title)
            current = current.parent
        return path

    def _flatten_tree(
        self,
        nodes: List[HeadingNode],
        result: List[StructuredChunk]
    ) -> None:
        """将标题树展平为切片列表"""
        for node in nodes:
            hierarchy_path = self._get_hierarchy_path(node)
            content = node.content

            should_chunk = (
                node.level <= self.max_level or
                not node.children
            )

            if should_chunk:
                if self.include_heading_in_content and node.title:
                    chunk_content = content
                else:
                    lines = content.split('\n')
                    chunk_content = '\n'.join(lines[1:]) if len(lines) > 1 else content

                chunk_content = chunk_content.strip()

                if not chunk_content:
                    pass
                elif self._is_heading_only(chunk_content):
                    pass
                elif len(chunk_content) > self.max_chunk_chars:
                    # 长切片按段落二次切分（表格整体保留）
                    sub_chunks = self._split_long_chunk(chunk_content, hierarchy_path, node)
                    result.extend(sub_chunks)
                else:
                    chunk = StructuredChunk(
                        content=chunk_content,
                        hierarchy_path=hierarchy_path,
                        level=node.level,
                        heading_title=node.title,
                        start_line=node.start_line,
                        end_line=node.end_line,
                        metadata={"char_count": len(chunk_content)}
                    )
                    result.append(chunk)

            # 递归处理子节点
            if node.children:
                self._flatten_tree(node.children, result)

    # ==================== 长切片切分（核心：表格不切分） ====================

    def _split_into_segments(self, content: str) -> List[Dict[str, Any]]:
        """
        将内容拆分为"表格段"和"文本段"的交替列表

        每个segment: {"type": "table"|"text", "content": "..."}
        表格段不可再切分，文本段可以按段落切分。
        """
        lines = content.split('\n')
        table_blocks = self._extract_table_blocks(lines)

        # 标记哪些行属于表格
        table_line_set: set = set()
        for start, end in table_blocks:
            for idx in range(start, end):
                table_line_set.add(idx)

        segments: List[Dict[str, Any]] = []
        current_type: Optional[str] = None  # "table" or "text"
        current_lines: List[str] = []

        for i, line in enumerate(lines):
            is_tbl = i in table_line_set
            seg_type = "table" if is_tbl else "text"

            if seg_type != current_type:
                # 保存当前段
                if current_lines:
                    segments.append({
                        "type": current_type,
                        "content": '\n'.join(current_lines)
                    })
                current_type = seg_type
                current_lines = [line]
            else:
                current_lines.append(line)

        # 最后一段
        if current_lines:
            segments.append({
                "type": current_type,
                "content": '\n'.join(current_lines)
            })

        return segments

    def _split_long_chunk(
        self,
        content: str,
        hierarchy_path: List[str],
        node: HeadingNode
    ) -> List[StructuredChunk]:
        """
        对过长切片进行二次切分

        策略：
        1. 先按"表格段"和"文本段"拆分
        2. 累积segments直到接近max_chunk_chars
        3. 如果当前累积中包含表格段，表格段必须完整保留（不切分）
        4. 文本段可以按空行分段
        """
        segments = self._split_into_segments(content)

        chunks: List[StructuredChunk] = []
        current_parts: List[Dict[str, Any]] = []
        current_len = 0
        part_index = 0

        for seg in segments:
            seg_content = seg["content"].strip()
            if not seg_content:
                continue

            seg_len = len(seg_content)

            # 表格段：整体保留，不允许切分
            if seg["type"] == "table":
                # 如果当前已有积累内容，且加入表格会超限，先输出当前积累
                if current_parts and current_len + seg_len + 2 > self.max_chunk_chars:
                    combined = '\n\n'.join(
                        p["content"] for p in current_parts if p["content"].strip()
                    )
                    if combined.strip():
                        chunks.append(StructuredChunk(
                            content=combined,
                            hierarchy_path=hierarchy_path,
                            level=node.level,
                            heading_title=f"{node.title} (Part {part_index + 1})" if node.title else f"Part {part_index + 1}",
                            start_line=node.start_line,
                            end_line=node.end_line,
                            metadata={"char_count": len(combined), "part": part_index + 1}
                        ))
                        part_index += 1
                    current_parts = []
                    current_len = 0

                # 表格作为独立切片（即使超长也保留完整）
                current_parts.append(seg)
                current_len += seg_len + 2

            else:
                # 文本段：按空行分段累积
                text_paragraphs = re.split(r'\n\s*\n', seg_content)
                for para in text_paragraphs:
                    para = para.strip()
                    if not para:
                        continue

                    # 单段落超长：按句子切分
                    if len(para) > self.max_chunk_chars:
                        # 先输出已有积累
                        if current_parts:
                            combined = '\n\n'.join(
                                p["content"] for p in current_parts if p["content"].strip()
                            )
                            if combined.strip():
                                chunks.append(StructuredChunk(
                                    content=combined,
                                    hierarchy_path=hierarchy_path,
                                    level=node.level,
                                    heading_title=f"{node.title} (Part {part_index + 1})" if node.title else f"Part {part_index + 1}",
                                    start_line=node.start_line,
                                    end_line=node.end_line,
                                    metadata={"char_count": len(combined), "part": part_index + 1}
                                ))
                                part_index += 1
                            current_parts = []
                            current_len = 0

                        sub = self._split_by_sentences(para, hierarchy_path, node, part_index)
                        chunks.extend(sub)
                        if sub:
                            part_index += len(sub)
                        continue

                    if current_len + len(para) + 2 > self.max_chunk_chars and current_parts:
                        # 输出当前积累
                        combined = '\n\n'.join(
                            p["content"] for p in current_parts if p["content"].strip()
                        )
                        if combined.strip():
                            chunks.append(StructuredChunk(
                                content=combined,
                                hierarchy_path=hierarchy_path,
                                level=node.level,
                                heading_title=f"{node.title} (Part {part_index + 1})" if node.title else f"Part {part_index + 1}",
                                start_line=node.start_line,
                                end_line=node.end_line,
                                metadata={"char_count": len(combined), "part": part_index + 1}
                            ))
                            part_index += 1
                        current_parts = []
                        current_len = 0

                    current_parts.append({"type": "text", "content": para})
                    current_len += len(para) + 2

        # 剩余内容
        if current_parts:
            combined = '\n\n'.join(
                p["content"] for p in current_parts if p["content"].strip()
            )
            if combined.strip():
                title = f"{node.title} (Part {part_index + 1})" if part_index > 0 and node.title else node.title
                chunks.append(StructuredChunk(
                    content=combined,
                    hierarchy_path=hierarchy_path,
                    level=node.level,
                    heading_title=title,
                    start_line=node.start_line,
                    end_line=node.end_line,
                    metadata={"char_count": len(combined), "part": part_index + 1 if part_index > 0 else 0}
                ))

        return chunks

    def _split_by_sentences(
        self,
        text: str,
        hierarchy_path: List[str],
        node: HeadingNode,
        start_part_index: int
    ) -> List[StructuredChunk]:
        """按句子切分文本"""
        chunks: List[StructuredChunk] = []
        sentences = re.split(r'(?<=[。！？；\n])', text)

        current_parts: List[str] = []
        current_len = 0
        part_index = start_part_index

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if current_len + len(sent) > self.max_chunk_chars and current_parts:
                combined = '\n'.join(current_parts)
                chunks.append(StructuredChunk(
                    content=combined,
                    hierarchy_path=hierarchy_path,
                    level=node.level,
                    heading_title=f"{node.title} (Part {part_index + 1})" if node.title else f"Part {part_index + 1}",
                    start_line=node.start_line,
                    end_line=node.end_line,
                    metadata={"char_count": len(combined), "part": part_index + 1}
                ))
                part_index += 1
                current_parts = []
                current_len = 0
            current_parts.append(sent)
            current_len += len(sent)

        if current_parts:
            combined = '\n'.join(current_parts)
            title = f"{node.title} (Part {part_index + 1})" if part_index > 0 and node.title else node.title
            chunks.append(StructuredChunk(
                content=combined,
                hierarchy_path=hierarchy_path,
                level=node.level,
                heading_title=title,
                start_line=node.start_line,
                end_line=node.end_line,
                metadata={"char_count": len(combined), "part": part_index + 1 if part_index > 0 else 0}
            ))

        return chunks

    # ==================== 短切片合并 ====================

    def _merge_short_chunks(self, chunks: List[StructuredChunk]) -> List[StructuredChunk]:
        """合并过短的切片，多轮合并直到没有可合并的短切片"""
        if not chunks:
            return chunks

        changed = True
        max_rounds = 3
        round_count = 0

        while changed and round_count < max_rounds:
            changed = False
            round_count += 1
            merged: List[StructuredChunk] = []
            i = 0

            while i < len(chunks):
                current = chunks[i]

                if len(current.content) >= self.min_chunk_chars:
                    merged.append(current)
                    i += 1
                    continue

                # 短切片：尝试与下一个切片合并
                if i + 1 < len(chunks):
                    next_chunk = chunks[i + 1]
                    combined_content = current.content + '\n\n' + next_chunk.content

                    if len(combined_content) <= self.max_chunk_chars:
                        merged_chunk = StructuredChunk(
                            content=combined_content,
                            hierarchy_path=next_chunk.hierarchy_path,
                            level=min(current.level, next_chunk.level),
                            heading_title=next_chunk.heading_title,
                            start_line=current.start_line,
                            end_line=next_chunk.end_line,
                            metadata={"char_count": len(combined_content), "merged": True}
                        )
                        merged.append(merged_chunk)
                        i += 2
                        changed = True
                        continue

                merged.append(current)
                i += 1

            chunks = merged

        return chunks

    # ==================== 无标题文档 ====================

    def _split_no_heading_doc(self, text: str) -> List[StructuredChunk]:
        """处理无标题文档：按段落智能分段"""
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        if not paragraphs:
            return [StructuredChunk(
                content=text[:self.max_chunk_chars],
                hierarchy_path=["文档全文"],
                level=0,
                heading_title="",
                start_line=0,
                end_line=len(text.split('\n'))
            )]

        chunks: List[StructuredChunk] = []
        current_parts: List[str] = []
        current_len = 0

        for para in paragraphs:
            if current_len + len(para) + 2 > self.max_chunk_chars and current_parts:
                combined = '\n\n'.join(current_parts)
                chunks.append(StructuredChunk(
                    content=combined,
                    hierarchy_path=["文档全文"],
                    level=0,
                    heading_title="",
                    start_line=0,
                    end_line=0,
                    metadata={"char_count": len(combined)}
                ))
                current_parts = []
                current_len = 0

            current_parts.append(para)
            current_len += len(para) + 2

        if current_parts:
            combined = '\n\n'.join(current_parts)
            chunks.append(StructuredChunk(
                content=combined,
                hierarchy_path=["文档全文"],
                level=0,
                heading_title="",
                start_line=0,
                end_line=0,
                metadata={"char_count": len(combined)}
            ))

        return chunks

    # ==================== "数据提取"文件专用切分 ====================

    def _chunk_data_extraction(self, text: str) -> List[StructuredChunk]:
        """
        数据提取类文件的专用切分策略

        策略：按顶级章节（##）切分，每个章节整体保留。
        如果单个章节超长，再按三级标题（###）切分。
        表格始终整体保留。
        """
        lines = text.split('\n')

        # 按顶级标题（#）切分
        sections: List[Dict[str, Any]] = []
        current_title = ""
        current_lines: List[str] = []
        current_level = 0

        for line in lines:
            match = self.HEADING_PATTERN.match(line.strip())
            if match:
                level = len(match.group(1))
                title = match.group(2).strip()

                # 只在顶级标题（# 或 ##）时切分
                if level <= 2 and current_lines:
                    sections.append({
                        "title": current_title,
                        "level": current_level,
                        "content": '\n'.join(current_lines)
                    })
                    current_lines = []
                    # 只在顶级标题时更新section标题
                    current_title = title
                    current_level = level

                current_lines.append(line)
            else:
                current_lines.append(line)

        if current_lines:
            sections.append({
                "title": current_title,
                "level": current_level,
                "content": '\n'.join(current_lines)
            })

        # 对每个章节生成切片
        chunks: List[StructuredChunk] = []
        for section in sections:
            section_content = section["content"].strip()
            if not section_content or self._is_heading_only(section_content):
                continue

            section_title = section["title"]
            hierarchy_path = [section_title] if section_title else []

            if len(section_content) <= self.max_chunk_chars:
                chunks.append(StructuredChunk(
                    content=section_content,
                    hierarchy_path=hierarchy_path,
                    level=section["level"],
                    heading_title=section_title,
                    start_line=0,
                    end_line=0,
                    metadata={"char_count": len(section_content), "source_type": "data_extraction"}
                ))
            else:
                # 章节超长：按三级标题（###）再切分
                sub_chunks = self._split_data_extraction_section(
                    section_content, hierarchy_path, section_title
                )
                chunks.extend(sub_chunks)

        return chunks

    def _split_data_extraction_section(
        self,
        content: str,
        parent_path: List[str],
        parent_title: str
    ) -> List[StructuredChunk]:
        """
        对超长的数据提取章节按三级标题（###）切分
        表格仍然整体保留
        """
        lines = content.split('\n')
        sub_sections: List[Dict[str, Any]] = []
        current_title = ""
        current_lines: List[str] = []

        for line in lines:
            match = self.HEADING_PATTERN.match(line.strip())
            if match:
                level = len(match.group(1))
                title = match.group(2).strip()

                if level == 3 and current_lines:
                    sub_sections.append({
                        "title": current_title,
                        "content": '\n'.join(current_lines)
                    })
                    current_lines = []

                current_title = title
                current_lines.append(line)
            else:
                current_lines.append(line)

        if current_lines:
            sub_sections.append({
                "title": current_title,
                "content": '\n'.join(current_lines)
            })

        chunks: List[StructuredChunk] = []
        for sub in sub_sections:
            sub_content = sub["content"].strip()
            if not sub_content or self._is_heading_only(sub_content):
                continue

            sub_title = sub["title"]
            hierarchy_path = parent_path + [sub_title] if sub_title else parent_path

            if len(sub_content) <= self.max_chunk_chars:
                chunks.append(StructuredChunk(
                    content=sub_content,
                    hierarchy_path=hierarchy_path,
                    level=3,
                    heading_title=sub_title,
                    start_line=0,
                    end_line=0,
                    metadata={"char_count": len(sub_content), "source_type": "data_extraction"}
                ))
            else:
                # 三级标题下仍然超长：按表格/文本段切分
                sub_chunks = self._split_long_chunk(
                    sub_content, hierarchy_path,
                    HeadingNode(level=3, title=sub_title, start_line=0, end_line=0)
                )
                chunks.extend(sub_chunks)

        return chunks

    # ==================== 主入口 ====================

    def chunk(self, text: str, filename: str = "") -> List[StructuredChunk]:
        """
        切分文档

        Args:
            text: Markdown文档文本
            filename: 源文件名（用于判断文件类型）

        Returns:
            结构化切片列表
        """
        # 数据提取类文件：专用切片策略
        if filename and self._is_data_extraction_file(filename):
            chunks = self._chunk_data_extraction(text)
            chunks = self._merge_short_chunks(chunks)
            return chunks

        # 普通文件：按标题层级切分
        root_nodes = self.parse_headings(text)

        if not root_nodes or (len(root_nodes) == 1 and root_nodes[0].level == 0):
            return self._split_no_heading_doc(text)

        chunks: List[StructuredChunk] = []
        self._flatten_tree(root_nodes, chunks)

        chunks = self._merge_short_chunks(chunks)

        return chunks

    def chunk_to_dicts(self, text: str, filename: str = "") -> List[Dict[str, Any]]:
        """
        切分文档并返回字典列表（用于知识库导入）

        Args:
            text: Markdown文档文本
            filename: 源文件名（用于判断文件类型）
        """
        chunks = self.chunk(text, filename=filename)
        result: List[Dict[str, Any]] = []

        for chunk in chunks:
            item = {
                "content": chunk.content,
                "hierarchy_path": " > ".join(chunk.hierarchy_path),
                "level": chunk.level,
                "heading_title": chunk.heading_title,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "metadata": chunk.metadata
            }
            result.append(item)

        return result
