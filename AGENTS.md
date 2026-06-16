## 项目概述
- **名称**: RAG知识库工作流
- **功能**: 基于本地向量库(ChromaDB)的财报/研报检索问答系统，支持文档导入初始化和语义检索两种模式

### 节点清单
| 节点名 | 文件位置 | 类型 | 功能描述 | 分支逻辑 | 配置文件 |
|-------|---------|------|---------|---------|---------|
| route_by_mode | `graph.py` | condition | 根据mode字段路由到初始化流程或检索流程 | "init"→doc_read, "search"→query_rewrite | - |
| doc_read | `nodes/doc_read_node.py` | task | 读取上传的文档文件内容 | - | - |
| doc_convert | `nodes/doc_convert_node.py` | task | 文档格式转换(docx→md) | - | - |
| doc_import | `nodes/doc_import_node.py` | task | 切分文档并导入ChromaDB向量库 | - | `config/embedding_cfg.json` |
| chunk_visualize | `nodes/chunk_visualize_node.py` | task | 生成切片结构可视化 | - | - |
| query_rewrite | `nodes/query_rewrite_node.py` | agent | LLM改写用户查询（财务术语同义词扩展） | - | `config/query_rewrite_llm_cfg.json` |
| qa_match | `nodes/qa_match_node.py` | task | QA语义匹配（预置问答对+向量相似度匹配） | - | `assets/qa_embedding_cache.json` |
| route_by_qa_match | `graph.py` | condition | 根据QA匹配结果路由 | "MATCH"→direct_answer, "NO_MATCH"→pass_through | - |
| direct_answer | `nodes/direct_answer_node.py` | task | 直接输出QA匹配到的答案 | - | - |
| pass_through | `nodes/pass_through_node.py` | task | 透传节点，确认NO_MATCH状态 | - | - |
| semantic_search | `nodes/semantic_search_node.py` | task | 两级混合检索（ChromaDB metadata过滤+语义搜索+RRF融合+关键词调分） | - | `config/embedding_cfg.json` |
| rerank | `nodes/rerank_node.py` | agent | LLM重排序检索结果 | - | `config/rerank_llm_cfg.json` |
| key_info_extraction | `nodes/key_info_extraction_node.py` | agent | LLM提取关键信息并生成最终答案 | - | `config/key_info_extraction_llm_cfg.json` |

**类型说明**: task(task节点) / agent(大模型) / condition(条件分支)

## 技术架构
- **向量库**: ChromaDB (本地嵌入式)，collection名=`fin_reports`
- **词嵌入**: 通义千问 text-embedding-v4 (DashScope API)
- **LLM**: Doubao (Coze平台API)
- **切分器**: StructuredChunker (表格整体保留 + 数据提取文件专用策略)
- **检索策略**: ChromaDB metadata $contains过滤(source_keywords) + 语义搜索 + RRF倒数排名融合 + 关键词调分

## 数据集
- 向量库路径: `chroma_data/` (ChromaDB持久化目录)
- 切片总数: 1976
- 公司覆盖: 中兴通讯、腾讯、阿里巴巴、小米、东方财富、国海证券、海尔、泸州老窖、艾森、信诺维

## 技能使用
- 词嵌入: 通义千问 text-embedding-v4 (通过 `config/embedding_cfg.json` 配置)
- LLM: Coze平台 Doubao (通过 `coze_coding_dev_sdk.LLMClient` 调用)

## 关键配置文件
| 文件 | 用途 |
|------|------|
| `config/embedding_cfg.json` | 词嵌入模型配置(provider=dashscope, model=text-embedding-v4) |
| `config/query_rewrite_llm_cfg.json` | 查询改写LLM配置 |
| `config/rerank_llm_cfg.json` | 重排序LLM配置 |
| `config/key_info_extraction_llm_cfg.json` | 关键信息提取LLM配置 |
| `config/qa_generation_llm_cfg.json` | QA对生成LLM配置 |
| `assets/qa_pairs.json` | 预置QA对 |
| `assets/qa_embedding_cache.json` | QA对embedding缓存 |
