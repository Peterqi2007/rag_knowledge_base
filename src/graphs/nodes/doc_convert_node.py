"""
文档转换节点
将.docx文件转换为.md文件，保留表格、标题等格式
"""
import os
import io
import logging
from typing import List, Dict, Any, Optional
from docx import Document
from docx.document import Document as _Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import DocConvertInput, DocConvertOutput
from utils.file.file import File, FileOps

logger = logging.getLogger(__name__)


class DocxToMarkdownConverter:
    """将.docx文档转换为Markdown格式，保留表格、标题等结构"""
    
    def __init__(self) -> None:
        self.output: List[str] = []
        self.list_counters: Dict[str, int] = {}  # 用于跟踪列表编号
    
    def convert(self, doc: _Document) -> str:
        """
        将Document对象转换为Markdown文本
        
        Args:
            doc: python-docx的Document对象
            
        Returns:
            Markdown格式的文本
        """
        self.output = []
        self.list_counters = {}
        
        # 遍历文档的所有块级元素
        for parent in doc.element.body.iterchildren():  # type: ignore
            if parent.tag.endswith('p'):
                paragraph = Paragraph(parent, doc)
                self._process_paragraph(paragraph)
            elif parent.tag.endswith('tbl'):
                table = Table(parent, doc)
                self._process_table(table)
        
        return '\n'.join(self.output)
    
    def _process_paragraph(self, paragraph: Paragraph) -> None:
        """处理段落"""
        text = paragraph.text.strip()
        if not text:
            self.output.append('')
            return
        
        # 获取样式名称
        style_name = ""
        if paragraph.style is not None:
            style_name = paragraph.style.name or ""
        
        # 检查是否为标题
        if style_name.startswith('Heading'):
            level = self._get_heading_level(style_name)
            heading_prefix = '#' * level
            self.output.append(f"{heading_prefix} {text}")
            return
        
        # 检查是否为列表
        if style_name.startswith('List'):
            list_text = self._process_list_item(paragraph, style_name)
            self.output.append(list_text)
            return
        
        # 检查是否为粗体"标题"（中文数字编号如：一、二、三、）
        if self._is_paragraph_all_bold(paragraph):
            import re
            bold_heading_patterns = [
                r"^(第[一二三四五六七八九十]+[章节篇部])",  # 第一章、第二篇等
                r"^([一二三四五六七八九十]+、)",  # 一、二、三、等
                r"^(\d+[\.\s])",  # 1. 2. 等数字编号
                r"^(附录[A-Z]?)",  # 附录A、附录等
            ]
            for pattern in bold_heading_patterns:
                if re.match(pattern, text):
                    self.output.append(f"## {text}")
                    return
            # 短文本且全粗体，可能是小标题
            if len(text) < 50 and not text.endswith(("。", "，", "：", "、", ".")):
                self.output.append(f"### {text}")
                return
        
        # 普通段落：处理内联样式
        styled_text = self._process_inline_styles(paragraph)
        self.output.append(styled_text)
    
    def _is_paragraph_all_bold(self, paragraph: Paragraph) -> bool:
        """检查段落是否全为粗体"""
        try:
            if not paragraph.runs:
                return False
            for run in paragraph.runs:
                if run.text.strip() and not run.bold:
                    return False
            return True
        except Exception:
            return False
    
    def _get_heading_level(self, style_name: str) -> int:
        """从样式名称获取标题级别"""
        # Heading 1 -> 1, Heading 2 -> 2, etc.
        parts = style_name.split()
        if len(parts) > 1 and parts[1].isdigit():
            return int(parts[1])
        return 1
    
    def _process_list_item(self, paragraph: Paragraph, style_name: str) -> str:
        """处理列表项"""
        text = paragraph.text.strip()
        
        # 判断是有序列表还是无序列表
        if 'Number' in style_name or 'Decimal' in style_name:
            # 有序列表
            list_level = self._get_list_level(style_name)
            key = f"ol_{list_level}"
            if key not in self.list_counters:
                self.list_counters[key] = 0
            self.list_counters[key] += 1
            indent = '  ' * list_level
            return f"{indent}{self.list_counters[key]}. {text}"
        else:
            # 无序列表
            list_level = self._get_list_level(style_name)
            indent = '  ' * list_level
            return f"{indent}- {text}"
    
    def _get_list_level(self, style_name: str) -> int:
        """从样式名称获取列表级别"""
        # List Paragraph, List Bullet 2, etc.
        parts = style_name.split()
        for part in parts:
            if part.isdigit():
                return int(part) - 1
        return 0
    
    def _process_inline_styles(self, paragraph: Paragraph) -> str:
        """处理段落内的内联样式（加粗、斜体等）"""
        result_parts: List[str] = []
        
        for run in paragraph.runs:
            text = run.text
            if not text:
                continue
            
            # 检查样式
            is_bold = run.bold
            is_italic = run.italic
            font_name = run.font.name if run.font else None
            is_code = font_name and 'code' in font_name.lower()
            
            # 应用样式
            if is_code:
                text = f"`{text}`"
            else:
                if is_bold:
                    text = f"**{text}**"
                if is_italic:
                    text = f"*{text}*"
            
            result_parts.append(text)
        
        return ''.join(result_parts)
    
    def _process_table(self, table: Table) -> None:
        """处理表格，转换为Markdown表格格式"""
        rows = table.rows
        if not rows:
            return
        
        # 获取列数（使用第一行的列数）
        num_cols = len(rows[0].cells)
        
        # 收集所有行的数据
        table_data: List[List[str]] = []
        for row in rows:
            row_data: List[str] = []
            for cell in row.cells:
                # 获取单元格文本，处理换行
                cell_text = cell.text.strip().replace('\n', ' ')
                row_data.append(cell_text)
            table_data.append(row_data)
        
        # 生成Markdown表格
        if table_data:
            # 表头
            header = table_data[0]
            self.output.append('| ' + ' | '.join(header) + ' |')
            # 分隔线
            self.output.append('| ' + ' | '.join(['---'] * len(header)) + ' |')
            # 数据行
            for row in table_data[1:]:
                # 确保列数一致
                while len(row) < len(header):
                    row.append('')
                self.output.append('| ' + ' | '.join(row[:len(header)]) + ' |')
            
            # 表格后添加空行
            self.output.append('')


def convert_docx_to_markdown(doc_path: str) -> str:
    """
    将.docx文件转换为Markdown格式
    
    Args:
        doc_path: .docx文件路径
        
    Returns:
        Markdown格式的文本
    """
    doc = Document(doc_path)
    converter = DocxToMarkdownConverter()
    return converter.convert(doc)


def convert_docx_bytes_to_markdown(doc_bytes: bytes) -> str:
    """
    将.docx文件字节转换为Markdown格式
    
    Args:
        doc_bytes: .docx文件的字节内容
        
    Returns:
        Markdown格式的文本
    """
    doc = Document(io.BytesIO(doc_bytes))
    converter = DocxToMarkdownConverter()
    return converter.convert(doc)


def doc_convert_node(
    state: DocConvertInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> DocConvertOutput:
    """
    title: 文档转换
    desc: 将.docx文件转换为.md格式并保存，保留表格、标题等格式；.md文件保持不变
    integrations: 
    """
    ctx = runtime.context
    
    raw_contents = state.raw_contents
    documents = state.documents
    
    if not raw_contents:
        return DocConvertOutput(
            converted_contents=[],
            converted_file_paths=[],
            success=False,
            message="没有需要转换的文档内容"
        )
    
    converted_contents: List[str] = []
    converted_file_paths: List[str] = []
    converted_count = 0
    skipped_count = 0
    
    # 获取工作目录
    workspace_path = os.getenv("COZE_WORKSPACE_PATH", "")
    output_dir = os.path.join(workspace_path, "assets", "converted") if workspace_path else "/tmp/converted"
    os.makedirs(output_dir, exist_ok=True)
    
    for i, content in enumerate(raw_contents):
        # 获取对应的文档信息
        doc: File = documents[i] if i < len(documents) else None
        file_url: str = doc.url if doc else ""
        
        # 判断文件类型
        if file_url.lower().endswith('.docx'):
            # .docx文件：转换为Markdown并保存
            try:
                # 转换docx为Markdown
                converted_text = _convert_docx_file(file_url, content, ctx)
                
                # 生成输出文件名
                base_name = os.path.basename(file_url)
                md_name = os.path.splitext(base_name)[0] + "_converted.md"
                md_path = os.path.join(output_dir, md_name)
                
                # 保存Markdown文件
                with open(md_path, 'w', encoding='utf-8') as f:
                    f.write(converted_text)
                
                converted_contents.append(converted_text)
                converted_file_paths.append(md_path)
                converted_count += 1
                logger.info(f"文档 {i+1}: docx转Markdown成功，已保存到 {md_path}，字符数: {len(converted_text)}")
            except Exception as e:
                logger.warning(f"文档 {i+1}: docx转换失败: {e}，使用原内容")
                converted_contents.append(content)
                converted_file_paths.append("")
        elif file_url.lower().endswith('.md'):
            # .md文件：保持不变，直接使用原路径
            converted_contents.append(content)
            converted_file_paths.append(file_url)  # 使用原路径
            skipped_count += 1
            logger.info(f"文档 {i+1}: md文件，保持不变")
        else:
            # 其他文件：直接使用
            converted_contents.append(content)
            converted_file_paths.append("")
            skipped_count += 1
            logger.info(f"文档 {i+1}: 非docx/md文件，直接使用")
    
    message = f"转换完成: {converted_count}个docx文件转为Markdown并保存, {skipped_count}个文件保持原样"
    logger.info(message)
    
    return DocConvertOutput(
        converted_contents=converted_contents,
        converted_file_paths=converted_file_paths,
        success=True,
        message=message
    )


def _convert_docx_file(file_url: str, fallback_content: str, ctx: Context) -> str:
    """
    转换单个docx文件为Markdown
    
    Args:
        file_url: 文件路径或URL
        fallback_content: 转换失败时的备用内容
        ctx: 运行时上下文
        
    Returns:
        Markdown格式的文本
    """
    # 判断是本地路径还是URL
    if file_url.startswith('http://') or file_url.startswith('https://'):
        # URL：先下载文件
        try:
            import requests
            response = requests.get(file_url, timeout=30)
            response.raise_for_status()
            doc_bytes = response.content
            return convert_docx_bytes_to_markdown(doc_bytes)
        except Exception as e:
            logger.warning(f"下载docx文件失败: {e}，使用备用内容")
            return fallback_content
    else:
        # 本地路径：直接读取
        workspace_path = os.getenv("COZE_WORKSPACE_PATH", "")
        full_path = os.path.join(workspace_path, file_url) if workspace_path else file_url
        
        if os.path.exists(full_path):
            return convert_docx_to_markdown(full_path)
        else:
            logger.warning(f"文件不存在: {full_path}，使用备用内容")
            return fallback_content
