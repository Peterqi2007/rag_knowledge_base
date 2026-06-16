"""
直接输出答案节点(MATCH分支)
将QA匹配到的答案直接作为最终结果输出
"""
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import DirectAnswerInput, DirectAnswerOutput


def direct_answer_node(
    state: DirectAnswerInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> DirectAnswerOutput:
    """
    title: 直接输出答案
    desc: QA匹配成功时，直接提取匹配到的答案作为最终结果，结束流程
    """
    return DirectAnswerOutput(
        extracted_answer=state.matched_answer,
        extracted_source=state.matched_source,
        success=True,
        message="QA匹配成功，直接输出答案"
    )
