"""
透传节点(NO_MATCH分支)
QA未匹配时，透传到后续的知识库检索流程
"""
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import PassThroughInput, PassThroughOutput


def pass_through_node(
    state: PassThroughInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> PassThroughOutput:
    """
    title: 进入知识库检索
    desc: QA未匹配，透传到后续的知识库检索流程
    """
    return PassThroughOutput(
        qa_match_result="NO_MATCH"
    )
