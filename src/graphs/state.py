"""
RAG知识库工作流状态定义
包含全局状态、图出入参、各节点独立出入参定义
"""
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field
from utils.file.file import File


# ==================== 全局状态 ====================

class GlobalState(BaseModel):
    """全局状态定义 - 工作流执行过程中的中间状态"""
    # 工作模式
    mode: Literal["init", "search"] = Field(default="search", description="工作模式: init=初始化知识库, search=检索查询")
    
    # 文档处理相关
    documents: List[File] = Field(default=[], description="待处理的文档列表")
    raw_contents: List[str] = Field(default=[], description="原始文档内容列表(Markdown)")
    converted_contents: List[str] = Field(default=[], description="转换后的文档内容列表")
    converted_file_paths: List[str] = Field(default=[], description="转换后保存的.md文件路径列表")
    chunked_texts: List[str] = Field(default=[], description="切分后的文本块")
    
    # 知识库相关
    dataset_name: str = Field(default="fin_reports", description="知识库名称")
    doc_ids: List[str] = Field(default=[], description="已导入文档ID列表")
    
    # 检索相关
    original_query: str = Field(default="", description="原始查询问题")
    rewritten_queries: List[str] = Field(default=[], description="改写后的查询列表")
    search_results: List[Dict[str, Any]] = Field(default=[], description="检索结果列表")
    reranked_results: List[Dict[str, Any]] = Field(default=[], description="重排序后的结果")
    
    # 检索参数
    top_k: int = Field(default=5, description="返回结果数量")
    adjusted_top_k: int = Field(default=0, description="按公司数量倍增后的top_k，0则使用top_k")
    min_score: float = Field(default=0.5, description="最小相似度阈值")
    
    # QA匹配相关
    qa_match_result: str = Field(default="NO_MATCH", description="QA匹配结果: MATCH或NO_MATCH")
    matched_answer: str = Field(default="", description="QA匹配到的答案")
    matched_source: str = Field(default="", description="QA匹配到的来源文档")

    # 结构化切分参数
    max_level: int = Field(default=3, description="最大切分层级")
    
    # 可视化相关
    chunk_metadata: List[Dict[str, Any]] = Field(default=[], description="切片元数据列表(用于可视化)")
    visualization_result: str = Field(default="", description="可视化结果(Markdown格式)")


# ==================== 图出入参定义 ====================

class GraphInput(BaseModel):
    """工作流输入"""
    mode: Literal["init", "search"] = Field(
        default="search", 
        description="工作模式: init=初始化知识库, search=检索查询"
    )
    # 初始化模式参数
    documents: List[File] = Field(
        default=[], 
        description="待导入的文档列表(初始化模式)"
    )
    dataset_name: str = Field(
        default="fin_reports", 
        description="知识库/数据集名称"
    )
    max_level: int = Field(
        default=3,
        description="最大切分层级(1-6)"
    )
    # 检索模式参数
    original_query: str = Field(
        default="", 
        description="用户查询问题(检索模式)"
    )
    top_k: int = Field(default=5, description="返回结果数量")
    min_score: float = Field(default=0.5, description="最小相似度阈值")


class GraphOutput(BaseModel):
    """工作流输出"""
    success: bool = Field(default=False, description="操作是否成功")
    message: str = Field(default="", description="结果消息")
    
    # 初始化模式输出
    doc_ids: List[str] = Field(default=[], description="文档ID列表")
    visualization_result: str = Field(default="", description="切片结构可视化结果(Markdown格式)")
    
    # 检索模式输出
    reranked_results: List[Dict[str, Any]] = Field(default=[], description="检索结果列表")
    rewritten_queries: List[str] = Field(default=[], description="改写后的查询列表")

    # QA匹配输出
    extracted_answer: str = Field(default="", description="QA匹配到的答案")
    extracted_source: str = Field(default="", description="QA匹配到的信息来源")


# ==================== 节点出入参定义 ====================

# 1. 文档读取节点
class DocReadInput(BaseModel):
    """文档读取节点输入"""
    documents: List[File] = Field(default=[], description="待读取的文档列表")


class DocReadOutput(BaseModel):
    """文档读取节点输出"""
    raw_contents: List[str] = Field(default=[], description="原始文档内容列表(Markdown格式)")
    success: bool = Field(default=False, description="是否成功")
    message: str = Field(default="", description="结果消息")


# 2. 文档转换节点（docx -> txt）
class DocConvertInput(BaseModel):
    """文档转换节点输入"""
    raw_contents: List[str] = Field(default=[], description="原始文档内容列表")
    documents: List[File] = Field(default=[], description="原始文档列表(用于判断文件类型)")


class DocConvertOutput(BaseModel):
    """文档转换节点输出"""
    converted_contents: List[str] = Field(default=[], description="转换后的文档内容列表")
    converted_file_paths: List[str] = Field(default=[], description="转换后保存的.md文件路径列表")
    success: bool = Field(default=False, description="是否成功")
    message: str = Field(default="", description="结果消息")


# 3. 文档导入节点
class DocImportInput(BaseModel):
    """文档导入节点输入"""
    converted_contents: List[str] = Field(default=[], description="转换后的文档内容列表(Markdown格式)")
    converted_file_paths: List[str] = Field(default=[], description="转换后保存的.md文件路径列表")
    dataset_name: str = Field(default="fin_reports", description="目标数据集名称")
    max_level: int = Field(default=3, description="最大切分层级")


class DocImportOutput(BaseModel):
    """文档导入节点输出"""
    doc_ids: List[str] = Field(default=[], description="已导入文档ID列表")
    chunk_metadata: List[Dict[str, Any]] = Field(default=[], description="切片元数据列表")
    success: bool = Field(default=False, description="是否成功")
    message: str = Field(default="", description="结果消息")


# 4. 问题改写节点
class QueryRewriteInput(BaseModel):
    """问题改写节点输入"""
    original_query: str = Field(default="", description="原始查询问题")


class QueryRewriteOutput(BaseModel):
    """问题改写节点输出"""
    rewritten_queries: List[str] = Field(default=[], description="改写后的查询列表")
    success: bool = Field(default=False, description="是否成功")


# 5. 语义检索节点
class SemanticSearchInput(BaseModel):
    """语义检索节点输入"""
    original_query: str = Field(default="", description="原始查询问题")
    rewritten_queries: List[str] = Field(default=[], description="查询列表(原始+改写)")
    dataset_name: str = Field(default="fin_reports", description="数据集名称")
    top_k: int = Field(default=5, description="每条查询返回结果数")
    min_score: float = Field(default=0.5, description="最小相似度阈值")


class SemanticSearchOutput(BaseModel):
    """语义检索节点输出"""
    search_results: List[Dict[str, Any]] = Field(default=[], description="检索结果列表")
    success: bool = Field(default=False, description="是否成功")
    message: str = Field(default="", description="结果消息")
    rewritten_queries: List[str] = Field(default=[], description="实际使用的查询列表")
    search_mode: str = Field(default="hybrid", description="搜索模式")
    original_query: str = Field(default="", description="原始查询")
    adjusted_top_k: int = Field(default=0, description="按公司数量倍增后的top_k")


# 6. 结果重排序节点
class RerankInput(BaseModel):
    """结果重排序节点输入"""
    original_query: str = Field(default="", description="原始查询问题")
    search_results: List[Dict[str, Any]] = Field(default=[], description="待重排序的检索结果")
    top_k: int = Field(default=5, description="最终返回数量")
    adjusted_top_k: int = Field(default=0, description="按公司数量倍增后的top_k，0则使用top_k")


class RerankOutput(BaseModel):
    """结果重排序节点输出"""
    reranked_results: List[Dict[str, Any]] = Field(default=[], description="重排序后的结果")
    success: bool = Field(default=False, description="是否成功")
    message: str = Field(default="", description="结果消息")


# 6. 切片可视化节点
class ChunkVisualizeInput(BaseModel):
    """切片可视化节点输入"""
    chunk_metadata: List[Dict[str, Any]] = Field(default=[], description="切片元数据列表")
    doc_ids: List[str] = Field(default=[], description="文档ID列表")


class ChunkVisualizeOutput(BaseModel):
    """切片可视化节点输出"""
    visualization_result: str = Field(default="", description="可视化结果(Markdown格式)")
    success: bool = Field(default=True, description="是否成功")
    message: str = Field(default="", description="结果消息")


# 8. QA语义匹配节点
class QAMatchInput(BaseModel):
    """QA语义匹配节点输入"""
    original_query: str = Field(default="", description="用户原始问题")
    rewritten_queries: List[str] = Field(default=[], description="改写后的查询列表")


class QAMatchOutput(BaseModel):
    """QA语义匹配节点输出"""
    qa_match_result: str = Field(default="NO_MATCH", description="匹配结果: MATCH或NO_MATCH")
    matched_answer: str = Field(default="", description="匹配到的答案(MATCH时有效)")
    matched_source: str = Field(default="", description="匹配到的来源文档(MATCH时有效)")


# 9. 直接输出答案节点(MATCH分支)
class DirectAnswerInput(BaseModel):
    """直接输出答案节点输入"""
    matched_answer: str = Field(default="", description="匹配到的答案")
    matched_source: str = Field(default="", description="匹配到的来源文档")


class DirectAnswerOutput(BaseModel):
    """直接输出答案节点输出"""
    extracted_answer: str = Field(default="", description="最终答案")
    extracted_source: str = Field(default="", description="信息来源文档")
    success: bool = Field(default=True, description="是否成功")
    message: str = Field(default="QA匹配成功，直接输出答案", description="结果消息")


# 10. 透传节点(NO_MATCH分支，进入知识库检索)
class PassThroughInput(BaseModel):
    """透传节点输入(无需任何输入)"""
    pass


class PassThroughOutput(BaseModel):
    """透传节点输出(确认NO_MATCH状态，透传到下一节点)"""
    qa_match_result: str = Field(default="NO_MATCH", description="匹配结果确认")


# 7. 关键信息提取节点
class KeyInfoExtractionInput(BaseModel):
    """关键信息提取节点输入"""
    original_query: str = Field(default="", description="用户原始问题")
    reranked_results: List[Dict[str, Any]] = Field(default=[], description="检索结果列表")


class KeyInfoExtractionOutput(BaseModel):
    """关键信息提取节点输出"""
    extracted_answer: str = Field(default="", description="提取的关键信息回答")
    extracted_source: str = Field(default="", description="信息来源文档")
    success: bool = Field(default=True, description="是否成功")
    message: str = Field(default="", description="结果消息")
