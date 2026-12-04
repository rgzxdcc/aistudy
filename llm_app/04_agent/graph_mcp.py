"""把 MCP Server 的工具接进 LangGraph

关键点：MCP Client 是纯异步的，而 LangGraph 节点默认同步。
所以这里用 async 节点 + astream/ainvoke —— 在同步节点里调 asyncio.run() 会报
"asyncio.run() cannot be called from a running event loop"

运行：
    python graph_mcp.py "磁盘还剩多少，另外笔记里写过 rerank 吗？"
    python graph_mcp.py         # 跑内置题目
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from mcp import Client, StdioServerParameters

from graph_react import SYSTEM_PROMPT, llm  # 复用模型 + 系统提示

SERVER = Path(__file__).with_name("mcp_server.py")

# ============================================================
# 1. 把 MCP 工具动态转成 LangChain Tool
#    tools/list 返回的 name/description/input_schema 就是全部信息，
#    应用侧不再需要硬编码任何工具定义 —— 这就是「解耦」
# ============================================================
async def build_mcp_tools(client: Client) -> list[StructuredTool]:
    listed = (await client.list_tools()).tools
    lc_tools: list[StructuredTool] = []

    for t in listed:
        async def _call(_name: str = t.name, **kwargs) -> str:
            result = await client.call_tool(_name, kwargs)
            body = "\n".join(getattr(c, "text", str(c)) for c in result.content) or "空结果"
            return f"[MCP 调用失败] {body}" if result.is_error else body
        
        lc_tools.append(
            StructuredTool.from_function(
                coroutine=_call,            # 异步工具：ToolNode 会用 ainvoke 执行
                name=t.name,
                description=t.description or "",
                args_schema=t.input_schema or {"type": "object", "properties": {}},
            )
        )
    return lc_tools

# ============================================================
# 2. 图结构与 graph_react.py 完全一致，只是节点变成 async
# ============================================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

def build_graph(lc_tools: list[StructuredTool]) -> CompiledStateGraph:
    bound = llm.bind_tools(lc_tools)

    async def agent_node(state: AgentState) -> dict:
        response = await bound.ainvoke(state["messages"])
        return {"messages": [response]}
    
    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "end"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(lc_tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    builder.add_edge("tools", "agent")
    return builder.compile()

# ============================================================
# 3. 一次完整会话：Client 生命周期覆盖整个图运行期间
# ============================================================
async def run(question: str) -> str:
    # stdio 子进程默认不继承父进程环境变量，需显式传 env
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], env={**os.environ})

    async with Client(params) as client:
        lc_tools = await build_mcp_tools(client)
        print(f"[MCP] 从独立进程发现 {len(lc_tools)} 个工具：{[t.name for t in lc_tools]}")

        app = build_graph(lc_tools)
        inputs = {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]}
        print(f"\n{'=' * 72}\n[提问] {question}")

        answer, step = None, 0
        async for update in app.astream(inputs, config={"recursion_limit": 25}, stream_mode="updates"):
            step += 1
            for node, payload in update.items():
                if not isinstance(payload, dict):
                    continue
                for m in payload.get("messages", []):
                    if getattr(m, "tool_calls", None):
                        calls = ", ".join(f"{c['name']}({c['args']})" for c in m.tool_calls)
                        print(f"[{step:02d}] {node:6s} -> 请求工具： {calls}")
                    elif type(m).__name__ == "ToolMessage":
                        print(f"[{step:02d}] {node:6s} -> 工具结果： {str(m.content)[:110]}")
                    else:
                        answer = m.content
                        print(f"[{step:02d}] {node:6s} -> 回答： {str(m.content)[:110]}")

        print(f"\n[最终回答] {answer}")
        return answer or "无回答"

TESTS = [
    "磁盘还剩多少，另外笔记里写过 rerank 吗？"
]

def main() -> None:
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    for q in (argv or TESTS):
        asyncio.run(run(q))

if __name__ == "__main__":
    main()
