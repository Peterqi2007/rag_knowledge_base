"""
QA语义匹配节点
读取qa_pairs.json中的问答对，使用本地Embedding计算语义相似度，
判断用户问题是否与已有问答对匹配。
已从 Coze SDK (EmbeddingClient) 替换为本地 EmbeddingFactory。
"""
import os
import json
import logging
import hashlib
from typing import List, Dict, Any, Optional
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import QAMatchInput, QAMatchOutput
from storage.embedding import EmbeddingFactory

logger = logging.getLogger(__name__)

# QA问答对缓存（进程级别，避免重复加载）
_qa_cache: Dict[str, Any] = {}

# QA embedding缓存文件路径
_EMBEDDING_CACHE_FILE = "assets/qa_embedding_cache.json"


def _load_qa_pairs() -> List[Dict[str, str]]:
    """加载QA问答对（带缓存）"""
    if "data" in _qa_cache:
        return _qa_cache["data"]

    workspace = os.getenv("COZE_WORKSPACE_PATH", "")
    qa_path = os.path.join(workspace, "assets/qa_pairs.json")

    if not os.path.exists(qa_path):
        logger.warning("QA问答对文件不存在: %s", qa_path)
        _qa_cache["data"] = []
        return []

    try:
        with open(qa_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        _qa_cache["data"] = data
        logger.info("加载QA问答对: %d 条", len(data))
        return data
    except Exception as e:
        logger.error("加载QA问答对失败: %s", e)
        _qa_cache["data"] = []
        return []


def _compute_qa_hash(qa_pairs: List[Dict[str, str]]) -> str:
    """计算QA问答对的哈希，用于判断缓存是否过期"""
    content = json.dumps(
        [{"q": item.get("question", "")} for item in qa_pairs],
        ensure_ascii=False, sort_keys=True
    )
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def _load_embedding_cache(qa_hash: str) -> Optional[Dict[str, List[float]]]:
    """加载embedding缓存，如果哈希不匹配则返回None"""
    workspace = os.getenv("COZE_WORKSPACE_PATH", "")
    cache_path = os.path.join(workspace, _EMBEDDING_CACHE_FILE)

    if not os.path.exists(cache_path):
        return None

    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            cache_data = json.load(f)

        cached_hash = cache_data.get("qa_hash", "")
        if cached_hash != qa_hash:
            logger.info("QA缓存哈希不匹配，需要重新计算embedding")
            return None

        embeddings = cache_data.get("embeddings", {})
        logger.info("加载QA embedding缓存: %d 条", len(embeddings))
        return embeddings
    except Exception as e:
        logger.warning("加载embedding缓存失败: %s", e)
        return None


def _save_embedding_cache(qa_hash: str, embeddings: Dict[str, List[float]]) -> None:
    """保存embedding缓存"""
    workspace = os.getenv("COZE_WORKSPACE_PATH", "")
    cache_path = os.path.join(workspace, _EMBEDDING_CACHE_FILE)

    try:
        cache_data = {
            "qa_hash": qa_hash,
            "embeddings": embeddings
        }
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False)
        logger.info("保存QA embedding缓存: %d 条", len(embeddings))
    except Exception as e:
        logger.warning("保存embedding缓存失败: %s", e)


def _get_qa_embeddings(qa_pairs: List[Dict[str, str]]) -> Dict[str, List[float]]:
    """获取QA问题的embedding（带缓存）"""
    qa_hash = _compute_qa_hash(qa_pairs)

    # 尝试从缓存加载
    cached = _load_embedding_cache(qa_hash)
    if cached is not None:
        return cached

    # 使用本地 EmbeddingFactory 逐个计算embedding（替代 Coze SDK 的 EmbeddingClient）
    embedding_model = EmbeddingFactory.create()
    embeddings: Dict[str, List[float]] = {}

    for i, item in enumerate(qa_pairs):
        question = str(item.get("question", ""))
        if not question:
            continue
        try:
            # 使用 langchain 的 embed_query（替代 Coze 的 EmbeddingClient.embed_text）
            emb = embedding_model.embed_query(question)
            if isinstance(emb, list) and len(emb) > 0:
                embeddings[question] = emb
            if (i + 1) % 10 == 0:
                logger.info("Embedding进度: %d/%d", i + 1, len(qa_pairs))
        except Exception as e:
            logger.error("Embedding失败 (question=%s): %s", question[:30], e)

    # 保存缓存
    _save_embedding_cache(qa_hash, embeddings)
    return embeddings


def _normalize_vector(vec: List[float]) -> List[float]:
    """L2归一化向量，确保向量在单位球面上"""
    norm = 0.0
    for v in vec:
        norm += v * v
    norm = norm ** 0.5
    if norm < 1e-9:
        return vec
    return [v / norm for v in vec]


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """计算余弦相似度（先归一化再点积，确保结果在[-1,1]区间）"""
    norm_a = _normalize_vector(vec_a)
    norm_b = _normalize_vector(vec_b)
    dot_product = 0.0
    for a_val, b_val in zip(norm_a, norm_b):
        dot_product += a_val * b_val
    return dot_product


def qa_match_node(
    state: QAMatchInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> QAMatchOutput:
    """
    title: QA语义匹配
    desc: 读取项目中的问答对，与用户问题做语义匹配；匹配成功输出MATCH:答案，否则输出NO_MATCH
    integrations: 本地 Embedding
    """
    # 加载QA问答对
    qa_pairs = _load_qa_pairs()
    if not qa_pairs:
        return QAMatchOutput(
            qa_match_result="NO_MATCH",
            matched_answer="",
            matched_source=""
        )

    queries: List[str] = [state.original_query]

    # 获取QA问题的embedding（带缓存）
    qa_embeddings = _get_qa_embeddings(qa_pairs)

    if not qa_embeddings:
        logger.warning("无有效的QA embedding")
        return QAMatchOutput(
            qa_match_result="NO_MATCH",
            matched_answer="",
            matched_source=""
        )

    # 计算用户查询的embedding
    similarity_threshold = 0.8
    best_score = 0.0
    second_best_score = 0.0
    best_question = ""

    try:
        # 使用本地 EmbeddingFactory（替代 Coze SDK 的 EmbeddingClient）
        embedding_model = EmbeddingFactory.create()

        for query_text in queries:
            try:
                # 使用 langchain 的 embed_query（替代 Coze 的 EmbeddingClient.embed_text）
                query_emb = embedding_model.embed_query(query_text)
            except Exception as e:
                logger.error("查询embedding失败: %s", e)
                continue

            if not isinstance(query_emb, list) or len(query_emb) == 0:
                continue

            # 与每个QA问题比较相似度
            for qa_question, qa_emb in qa_embeddings.items():
                score = _cosine_similarity(query_emb, qa_emb)
                if score > best_score:
                    second_best_score = best_score
                    best_score = score
                    best_question = qa_question
                elif score > second_best_score:
                    second_best_score = score

    except Exception as e:
        logger.error("Embedding计算失败: %s", e)
        return QAMatchOutput(
            qa_match_result="NO_MATCH",
            matched_answer="",
            matched_source=""
        )

    # 区分度gap
    min_gap: float = 0.08
    gap: float = best_score - second_best_score

    # 判断是否匹配：阈值 + 区分度双重检查
    if best_score >= similarity_threshold and gap >= min_gap and best_question:
        matched_qa: Optional[Dict[str, str]] = None
        for item in qa_pairs:
            if str(item.get("question", "")) == best_question:
                matched_qa = item
                break

        if matched_qa:
            answer = str(matched_qa.get("answer", ""))
            source = str(matched_qa.get("source_file", ""))
            source_name = source.split("/")[-1] if source else ""

            logger.info(
                "QA匹配成功: score=%.4f gap=%.4f question=%s source=%s",
                best_score, gap, best_question[:50], source_name
            )

            return QAMatchOutput(
                qa_match_result="MATCH",
                matched_answer=answer,
                matched_source=source_name
            )

    logger.info(
        "QA未匹配: best_score=%.4f gap=%.4f threshold=%.2f min_gap=%.2f",
        best_score, gap, similarity_threshold, min_gap
    )
    return QAMatchOutput(
        qa_match_result="NO_MATCH",
        matched_answer="",
        matched_source=""
    )
