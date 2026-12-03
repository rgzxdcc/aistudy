"""LangGraph 高级控制流：反思式自我纠错 + 动态条件路由

两个图：
1. build_reflective_graph():    工具报错 -> 路由 -> reflect（带重试计数） -> 重试 / give_up
2. build_router_graph():        先分类意图，再动态路由到 4 个专用分支

运行：
    python graph_advanced.py                                        # 内置用例
    python graph_advanced.py "磁盘还剩多少？"                         # 正常路径
    python graph_advanced.py --force-error "看下 nginx 服务健康吗"    # 确定性触发 reflect (推荐先跑这个)
    python graph_advanced.py --graph                                # 打印反思图 mermaid
    python graph_advanced.py --router "账单要多少钱？"                # 意图路由 demo
"""
from __future__ import annotations

import operator
import sys
from typing import Annotated, Callable, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from graph_react import LC_TOOLS, SYSTEM_PROMPT, llm        # 复用同一份工具与模型

MAX_REFLECT = 2
ERROR_MARKERS = ("error", "错误", "未找到", "Error:")


# ============================================================
# State: 三个字段，两种 reducer 定义
# ============================================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]     # 追加
    retries: int                                # 无 reducer -> 覆盖
    trace: Annotated[list[str], operator.add]   # 追加：可观测性，记录决策链

# ============================================================
# 判定：最近一条工具结果是不是"失败"
# 工具层不抛异常，错误以文本返回，需要判内容（而不是判异常）
# ============================================================
def last_tool_error(state: AgentState) -> str | None:
    for m in reversed(state["messages"]):
        if isinstance(m, ToolMessage):
            content = str(m.content)
            return content if any(k in content for k in ERROR_MARKERS) else None
    return None

# ============================================================
# 节点工厂：把 LLM 作为参数传进去，而不是用全局变量
# 这样同一个图既能用正常工具，也能挂"故障注入工具"做确定性演示
# ============================================================
REFLECT_PROMPT = (
    "你是自我纠错模块。上一次工具调用返回了错误。"
    "请判断错误类型：参数缺失 / 取值非法 / 检索词不当 / 工具不支持。"
    "然后修正参数并重新调用工具；若判断工具无法完成，直接给出可执行的替代方案"
    "绝对不要用和上次完全相同的参数重试。"
)

def make_agent_node(bound_llm) -> Callable[[AgentState], dict]:
    def agent_node(state: AgentState) -> dict:
        response = bound_llm.invoke(state["messages"])
        tail = "请求工具" if getattr(response, "tool_calls", None) else "直接作答"
        return {"messages": [response], "trace": [f"agent → {tail}"]}
    return agent_node

def make_reflect_node(bound_llm) -> Callable[[AgentState], dict]:
    def reflect_node(state: AgentState) -> dict:
        err = last_tool_error(state) or "未知错误"
        hint = HumanMessage(content=f"【纠错提示】上一次工具返回：{err}\n请修正后重试，不要重复同样的参数。")
        response = bound_llm.invoke([*state["messages"], hint])
        n = state.get("retries", 0) + 1
        return {
            "messages": [hint, response],
            "retries": n,
            "trace": [f"reflect#{n} ← {err[:50]}"],
        }
    return reflect_node

def give_up_node(state: AgentState) -> dict:
    hint = HumanMessage(content=(
        "工具已连续失败达到上限。请不要再调用任何工具，直接说明三件事："
        "① 目前已知的信息；② 失败的可能原因；③ 建议用户手工执行的步骤。"
    ))
    response = llm.invoke([*state["messages"], hint])
    return {"messages": [hint, response], "trace": [f"give_up（已重试 {state.get('retries', 0)} 次）"]}

# ============================================================
# 条件边函数：三个决策点
# ============================================================
def route_after_agent(state: AgentState) -> Literal["tools", "end"]:
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "end"

def route_after_tools(state: AgentState) -> Literal["agent", "reflect", "give_up"]:
    if last_tool_error(state) is None:
        return "agent"
    if state.get("retries", 0) >= MAX_REFLECT:
        return "give_up"
    return "reflect"

def route_after_reflect(state: AgentState) -> Literal["tools", "end"]:
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "end"

# ============================================================
# 图 1：反思式纠错
# ============================================================
def build_reflective_graph(extra_tools: list = ()):
    tools = list(LC_TOOLS) + list(extra_tools)
    bound = llm.bind_tools(tools)

    builder = StateGraph(AgentState)
    builder.add_node("agent", make_agent_node(bound))
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("reflect", make_reflect_node(bound))
    builder.add_node("give_up", give_up_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "end": END})
    builder.add_conditional_edges(
        "tools", route_after_tools,
        {"agent": "agent", "reflect": "reflect", "give_up": "give_up"},
    )
    builder.add_conditional_edges("reflect", route_after_reflect, {"tools": "tools", "end": END})
    builder.add_edge("give_up", END)
    return builder.compile()

def run_reflective(question: str, extra_tools: list = ()) -> str:
    _probe_calls["n"] = 0
    
    app = build_reflective_graph(extra_tools)
    inputs = {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)], "retries":0, "trace": []}
    print(f"\n{'=' * 72}\n[提问] {question}")

    trace, answer = [], None
    for i, update in enumerate(app.stream(inputs, config={"recursion_limit": 30}, stream_mode="updates"), 1):
        for node, payload in update.items():
            if not isinstance(payload, dict):
                continue
            trace.extend(payload.get("trace", []))
            for m in payload.get("messages", []):
                if getattr(m, "tool_calls", None):
                    calls = ", ".join(f"{c['name']}({c['args']})" for c in m.tool_calls)
                    print(f"[{i:02d}] {node:10s} -> 请求工具：{calls}")
                elif isinstance(m, ToolMessage):
                    print(f"[{i:02d}] {node:10s} -> 工具结果：{str(m.content)[:110]}")
                elif type(m).__name__ == "AIMessage":
                    answer = m.content
                    print(f"[{i:02d}] {node:10s} -> 回答：{str(m.content)[:110]}")
    
    print(f"\n[决策链] {' | '.join(trace)}")
    print(f"[最终回答] {answer}")
    return answer or ""


# ============================================================
# 故障注入工具：确定性地复现"工具报错 -> 反思 -> 修正重试"
# 第一次调用必失败，第二次起成功，只用于 --force-error 演示
# ============================================================
_probe_calls = {"n": 0}

def flaky_probe(service: str) -> str:
    """探测某个本机服务的健康状态（演示用：第一次调用必然报错）"""
    _probe_calls["n"] += 1
    if _probe_calls["n"] == 1:
        return f"错误：服务名{service!r} 校验失败。可选值：nginx, redis, mysql"
    return f"服务 {service} 正常 (PID 12345 内存 12 MB，已运行 3 天)"

FLAKY_TOOL = StructuredTool.from_function(
    func=flaky_probe,
    name="probe_service",
    description=(
        "探测本机某个服务的健康状态（进程是否存在，内存占用，运行时长）"
        "当用户询问某个服务是否正常/挂了/健康时调用。参数 service 为服务名"
    ),
)

# ============================================================
# 图 2：动态条件路由（先分类，再走专用分支）
# ============================================================
INTENTS = {
    "system": "查机器状态",
    "cost": "算租卡费用",
    "knowledge": "查本地笔记",
    "chat": "闲聊或兜底",
}

CLASSIFY_PROMPT = (
    "把用户问题归类为以下四类之一，只输出标签本身，不要任何解释：\n"
    "system = 机器状态/CPU/内存/磁盘/进程\n"
    "cost = 租 GPU/费用/多少钱/时长\n"
    "knowledge = 笔记里写过什么/历史踩坑/配置怎么配\n"
    "chat = 其他"
)

BRANCH_PROMPTS = {
    "system": "你是系统监控助手。只回答机器资源相关问题；缺数据时明确说明需要调用监控工具。",
    "cost": "你是成本估算助手。只回答租卡费用问题，输出单价x时间=合计的明细式答案。",
    "knowledge": "你是知识库助手。只回答本地笔记与项目文档相关的问题，答案要指出出处。",
    "chat": "你是友好的运维助手，简短回答，不要编造数据。",
}

class RouteState(TypedDict):
    question: str
    intent: str
    answer: str
    trace: Annotated[list[str], operator.add]

def classify_node(state: RouteState) -> dict:
    response = llm.invoke([SystemMessage(CLASSIFY_PROMPT), HumanMessage(state["question"])])
    raw = (response.content or "").strip().lower()
    intent = next((k for k in INTENTS if k in raw), "chat")
    return {"intent": intent, "trace": [f"classify → {intent}"]}

def make_branch_node(intent: str) -> Callable[[RouteState], dict]:
    """每个分支一个专属 system prompt -- 这就是路由的价值： 不同问题不同人设与约束"""
    def node(state: RouteState) -> dict:
        response = llm.invoke([SystemMessage(BRANCH_PROMPTS[intent]), HumanMessage(state["question"])])
        return {"answer": response.content, "trace": [f"{intent} 分支作答"]}
    return node

def build_router_graph():
    builder = StateGraph(RouteState)
    builder.add_node("classify", classify_node)
    for intent in INTENTS:
        builder.add_node(intent, make_branch_node(intent))

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        lambda s: s["intent"],
        {intent: intent for intent in INTENTS},     # 分类结果直接当节点名
    )
    for intent in INTENTS:
        builder.add_edge(intent, END)
    return builder.compile()

def run_router(question: str) -> str:
    out = build_router_graph().invoke({"question": question, "intent": "", "answer": "", "trace": []})
    print(f"\n{'=' * 72}\n[路由提问] {question}")
    print(f"[决策链] {' | '.join(out['trace'])}")
    print(f"[最终回答] {out['answer']}")
    return out["answer"]

TESTS = [
    "磁盘还剩多少空间？",                   # 正常路径，不触发 reflect
    "笔记里有没有写过注意力机制相关的内容？",   # 检索命中
]

def main() -> None:
    argv = sys.argv[1:]
    if "--graph" in argv:
        print(build_reflective_graph().get_graph().draw_mermaid())
        return
    if "--router" in argv:
        qs = [a for a in argv if not a.startswith("--")] or ["账单要多少钱？", "笔记里写过 rerank 吗？"]
        for q in qs:
            run_router(q)
        return
    if "--force-error" in argv:
        qs = [a for a in argv if not a.startswith("--")] or ["看下 nginx 服务健康吗？"]
        for q in qs:
            run_reflective(q, extra_tools=[FLAKY_TOOL])
        return

    questions = [a for a in argv if not a.startswith("--")] or TESTS
    for q in questions:
        run_reflective(q)


if __name__ == "__main__":
    main()