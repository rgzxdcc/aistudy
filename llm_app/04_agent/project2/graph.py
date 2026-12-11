"""项目 2 的图定义：把「能力层(MCP)」「和流程层(SOP)」装进一张状态图

拓扑：
  START → agent ─┬─ 有 tool_calls → tools ─┬─ 成功 → agent
                 │                        ├─ 失败未超限 → reflect → tools
                 │                        └─ 失败超限   → give_up → report
                 └─ 无 tool_calls → report → END
与练习图 graph_react.py 的差别：重点是 report 节点（结构化报告），而不是最后一句回答。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from mcp import Client, StdioServerParameters

from .nodes import(
    build_system_prompt,
    make_agent_node,
    make_compact_node,
    make_confirm_node,
    make_give_up_node,
    make_reflect_node,
    make_report_node,
    route_after_agent,
    route_after_confirm,
    route_after_reflect,
    route_after_tools,
)
from .state import OpsState

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

RUNBOOK = Path(__file__).with_name("runbook") / "ops-sop.md"
MCP_SERVER = Path(__file__).resolve().parents[1] / "mcp_server.py"


# ============================================================
# 流程层：SOP 文档不是代码，该流程不用改图
# ============================================================
def load_sop() -> str:
    return RUNBOOK.read_text(encoding="utf-8")


# ============================================================
# 能力层：从 MCP Server 动态发现工具，应用侧不硬编码任何工具定义
# ============================================================
async def build_mcp_tools(client: Client) -> list[StructuredTool]:
    listed = (await client.list_tools()).tools
    tools: list[StructuredTool] = []
    for t in listed:
        async def _call(_name: str = t.name, **kwargs) -> str:
            result = await client.call_tool(_name, kwargs)
            body = "\n".join(getattr(c, "text", str(c)) for c in result.content) or "空结果"
            return f"[MCP 调用失败] {body}" if result.is_error else body

        tools.append(
            StructuredTool.from_function(
                coroutine=_call,
                name=t.name,
                description=t.description or "",
                args_schema=t.input_schema or {"type": "object", "properties": {}},
            )
        )
    return tools


def mcp_params() -> StdioServerParameters:
    # stdio 子进程不继承父进程环境变量，必须显式传 env
    return StdioServerParameters(
        command=sys.executable, args=[str(MCP_SERVER)], env={**os.environ}
    )


# ============================================================
# 建图
# ============================================================
def build_graph(plain_llm, mcp_tools: list[StructuredTool], checkpointer=None) -> "CompiledStateGraph":
    bound = plain_llm.bind_tools(mcp_tools)

    builder = StateGraph(OpsState)
    builder.add_node("compact", make_compact_node(plain_llm))
    builder.add_node("agent", make_agent_node(bound))
    builder.add_node("tools", ToolNode(mcp_tools))
    builder.add_node("confirm", make_confirm_node())
    builder.add_node("reflect", make_reflect_node(bound))
    builder.add_node("give_up", make_give_up_node(plain_llm))
    builder.add_node("report", make_report_node(plain_llm))

    # 每次进 agent 前先过 compact:超阈值则压缩旧消息，否则空操作
    builder.add_edge(START, "compact")
    builder.add_edge("compact", "agent")
    builder.add_conditional_edges(
        "agent", route_after_agent, 
        {"tools": "tools", "confirm": "confirm", "report": "report"})
    builder.add_conditional_edges("confirm", route_after_confirm, {"tools": "tools", "report": "report"})
    builder.add_conditional_edges(
        "tools", route_after_tools,
        {"agent": "agent", "reflect": "reflect", "give_up": "give_up"},
    )
    builder.add_conditional_edges("reflect", route_after_reflect, {"tools": "tools", "report": "report"})
    builder.add_edge("give_up", "report")
    builder.add_edge("report", END)
    # checkpointer 是 interrupt 的前置条件：没有它 interrupt() 运行时报错
    return builder.compile(checkpointer=checkpointer)


def initial_state(question: str, sop: str) -> dict:
    """建初态：SOP 注入系统提示 —— 流程约束随任务一起进上下文"""
    from langchain_core.messages import HumanMessage, SystemMessage

    return {
        "messages":[SystemMessage(build_system_prompt(sop)), HumanMessage(question)],
        "retries": 0,
        "trace": [],
        "report": "",
        "confirm_items": [],
        "approved": False,
        "summary": "",
        "compacted": 0
    }

def dump_mermaid() -> str:
    """拓扑图：贴近 README 用"""
    class _Dummy:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):  # pragma: no cover
            raise RuntimeError("dummy")
        
    app = build_graph(_Dummy(), [])
    return app.get_graph().draw_mermaid()

