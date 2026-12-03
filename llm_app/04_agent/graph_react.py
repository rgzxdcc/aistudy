"""LangGraph 上手： StateGraph + ReAct 闭环

三个判读标准：
    1. State 存在哪？       -> AgentState.messages （有 add_messages reducer, 追加不覆盖）
    2. 谁决定走向？         -> should_continue() 这个条件边函数，把 if 变成图上的一条边
    3. 出错怎么办？         -> 见 graph_advanced.py 的 reflect/give_up

运行：
    python graph_react.py --minimal     # M1：最小图，看清 State 与 reducer
    python graph_react.py --graph       # 只打印 mermaid 拓扑图
    python graph_react.py "磁盘还剩多少"  # 单问，逐步打印每条边的流转
    python graph_react.py               # 跑 5 个验收用例（与手写版对照）
"""

from __future__ import annotations

import operator
import sys
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

import config as C
from tools import TOOL_REGISTRY, TOOL_SCHEMAS

SYSTEM_PROMPT = (
    "你是一个本机运维助手。需要真实数据时必须调用工具，不要凭空编造数字。"
    "工具返回错误时，请根据错误提示修正参数后重试；无法解决则如实说明。"
)

# ChatOpenAI
llm = ChatOpenAI(
    model=C.LLM_MODEL,
    api_key=C.LLM_API_KEY,
    base_url=C.LLM_BASE_URL,
    temperature=C.TEMPERATURE,
    extra_body={"thinking": {"type": "disabled"}},
)

# ------------------------------------------------------------
# 关键：LangGraph 的 ToolNode 只吃 BaseTool / 可调用对象，不吃 OpenAI 格式的 dict
# 将 「手写 description + 手写 JSON Schema」注入回 StructuredTool，
# 让 bind_tools 和 ToolNode 共用同一份工具定义（单一来源，防止两边漂移）
# ------------------------------------------------------------
def _to_lc_tool(schema: dict) -> StructuredTool:
    spec = schema["function"]
    return StructuredTool.from_function(
        func=TOOL_REGISTRY[spec["name"]],
        name=spec["name"],
        description=spec["description"],
        args_schema=spec["parameters"],
    )

LC_TOOLS = [_to_lc_tool(s) for s in TOOL_SCHEMAS]
llm_with_tools = llm.bind_tools(LC_TOOLS)

# ============================================================
# State：整个图的唯一真相源
# ============================================================
class AgentState(TypedDict):
    # reducer 语义：节点返回 {"messages": [新消息]} -> 追加到旧列表，而不是覆盖
    messages: Annotated[list, add_messages]

# ============================================================
# Node：吃 State 吐增量
# ============================================================
def llm_Node(state: AgentState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}     # 仅返回增量

# ============================================================
# Conditional Edge：谁决定走下一步
# ============================================================
def should_continue(state: AgentState) ->Literal["tools", "end"]:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "end"

# ============================================================
# 建图
# ============================================================
def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("llm", llm_Node)
    builder.add_node("tools", ToolNode(LC_TOOLS))   # ToolNode 自己执行工具并回填 ToolMessage

    builder.add_edge(START, "llm")
    # 条件边：返回值必须在 mapping 里注册
    builder.add_conditional_edges("llm", should_continue, {"tools": "tools", "end": END})
    builder.add_edge("tools", "llm")    # 工具执行完回到模型，形成闭环
    return builder.compile()

# ============================================================
# M1：最小图，专门用来看 reducer 的差别
# ============================================================
def minimal_demo() -> None:
    class State(TypedDict):
        text: str                               # 无 reducer -> 覆盖
        log: Annotated[list, operator.add]      # 有 reducer -> 追加
    
    def step_a(state: State) -> dict:
        return {"text": state["text"] + "→A", "log": ["A 执行"]}

    def step_b(state: State) -> dict:
        return {"text": state["text"] + "→B", "log": ["B 执行"]}
    
    builder = StateGraph(State)
    builder.add_node("a", step_a)
    builder.add_node("b", step_b)
    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    builder.add_edge("b", END)
    app = builder.compile()

    print("[M1 最小图] mermaid 拓扑：")
    print(app.get_graph().draw_mermaid())
    print("\n[M1 结果]", app.invoke({"text": "起点", "log": []}))
    print("注意： text 最后是 '起点→A→B'（每步读到上一步的值），log 是两条都在 （reducer 追加）。")
    print("若把 log 的 Annotated 去掉写成普通 list，结果只会剩 ['B 执行'] -- 这就是覆盖")

    class NoReducer(TypedDict):
        text:str
        log:list
    builder2 = StateGraph(NoReducer)
    builder2.add_node("a", lambda s: {"text": s["text"] + "→A", "log": ["A 执行"]})
    builder2.add_node("b", lambda s: {"text": s["text"] + "→B", "log": ["B 执行"]})
    builder2.add_edge(START, "a")
    builder2.add_edge("a", "b")
    builder2.add_edge("b", END)
    print("\n[M1 对照（log 无 reducer）]", builder2.compile().invoke({"text": "起点", "log": []}))


# ============================================================
# 运行：用 stream 看每条边怎么走
# ============================================================
def run(question: str) -> str:
    app = build_graph()
    inputs = {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]}
    print(f"\n{'=' * 72}\n[提问] {question}")

    history, answer = [], None
    for i, update in enumerate(app.stream(inputs, config={"recursion_limit": 25}, stream_mode="updates"), 1):
        for node, payload in update.items():
            msgs = payload.get("messages", []) if isinstance(payload, dict) else []
            for m in msgs:
                history.append(m)
                kind = type(m).__name__
                if getattr(m, "tool_calls", None):
                    calls = ", ".join(f"{c['name']}{c['args']}" for c in m.tool_calls)
                    print(f"[{i:02d}] {node:6s} -> 请求工具：{calls}")
                elif kind == "ToolMessage":
                    print(f"[{i:02d}] {node:6s} -> 工具结果：{str(m.content)[:120]}")
                else:
                    answer = m.content
                    print(f"[{i:02d}] {node:6s} -> {kind}：{str(m.content)[:120]}")

    # 注意：只跑一次 stream，不需要再 invoke
    print(f"\n[最终回答] {answer}")
    print(f"【消息条数】{len(history)} 条 AI/Tool 消息（不含输入的 System + Human）")
    return answer or ""

TESTS = [
    "磁盘还剩多少空间？",
    "磁盘还剩多少，另外 4090 租 8 小时要多少钱？",
    "你好，你是谁？",
    "A100-40G 租 100 小时多少钱？",
    "笔记里有没有写过注意力机制相关的内容？",
]

def main() -> None:
    argv = sys.argv[1:]
    if "--minimal" in argv:
        minimal_demo()
        return
    if "--graph" in argv:
        print(build_graph().get_graph().draw_mermaid())
        return

    questions = [a for a in argv if not a.startswith("--")] or TESTS
    print(f"[env] {C.describe()}")
    for q in questions:
        run(q)
    
if __name__ == "__main__":
    main()
