# Graph状态
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
from langgraph.types import Command

from app.agents.chitchat import init_chitchat_agent
from app.agents.insurance_advisor import init_insurance_agent
from app.agents.intent_router import IntentRouter
from app.agents.schemas import Intent, InsuranceAgentState


# 1.路由节点，判断走向哪个节点
async def route_node(state: InsuranceAgentState) -> Command[Intent]:
    # 上轮对话工作流
    previous_workflow = state.get("active_workflow", "")
    # AI回复的最新内容
    previous_ai_message = find_previous_ai_message(state["messages"])
    context = f"上轮对话工作流:{previous_workflow}\n上轮对话AI回复:{previous_ai_message}"

    result = await IntentRouter.route(state["messages"][-1].content, context)
    if isinstance(result, str):
        # 寒暄聊天直接返回指定内容，直接跳转结束节点
        return Command(
            update={
                "previous_workflow": previous_workflow,
                "active_workflow": "chitchat",
                "messages": [AIMessage(content=result)]
            },
            goto=END,
        )
    return Command(
        update={
            "previous_workflow": previous_workflow,
            "active_workflow": result,
        },
        goto=result.intent
    )

# 2.闲聊节点
# async def chitchat_node(state: InsuranceAgentState) -> dict:
#     return {"messages": [AIMessage("你好，今天想聊点什么？")]}


# 3.保险推荐节点
async def recommendation_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("保险推荐工作流暂未接入。")]}


# 4.理赔节点
async def claim_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("理赔工作流暂未接入。")]}


# 5.人工节点
def human_handoff_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("已记录转人工请求，后续可接入人工客服系统。")]}

# 6.fallback节点
def fallback_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("我还不能确定你的需求，请说明是想咨询保险、推荐方案还是办理理赔。")]}


# 主Graph
def init_insurance_orchestrator(
        checkpointer: AsyncPostgresSaver,
):
    builder = StateGraph(InsuranceAgentState, )
    builder.add_node("route",route_node)
    builder.add_node("chitchat",init_chitchat_agent())
    builder.add_node("recommendation_plan",init_insurance_agent())
    builder.add_node("claim_node",claim_node)
    builder.add_node("human_handoff_node",human_handoff_node)
    builder.add_node("fallback_node",fallback_node)

    builder.add_edge(START,"route")
    builder.add_edge("chitchat",END)
    builder.add_edge("recommendation_plan",END)
    builder.add_edge("claim_node",END)
    builder.add_edge("human_handoff_node",END)
    builder.add_edge("fallback_node",END)

    return builder.compile(checkpointer)


# 获取上下文信息
def find_previous_ai_message(messages: list[BaseMessage]) -> str:
    """查找本轮用户消息之前最近一条可展示的AI回复"""

    for message in reversed(messages[:-1]):
        # 跳过非AIMessage
        if not isinstance(message, AIMessage):
            continue
        # 跳过工具消息
        if message.tool_calls:
            continue
        # 如果是正常AIMessage，直接返回
        if message.text:
            return message.text
    # 如果是空消息
    return ""
