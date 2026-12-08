"""项目 2 入口：智能运维与知识助手

运行（先 cd 到 llm_app/04_agent）:
    python -m project2.main
    python -m project2.main "磁盘还剩多少？"
    python -m project2.main --graph
"""
from __future__ import annotations

import asyncio
import sys

from langchain_core.messages import ToolMessage
from mcp import Client

from graph_react import llm
from .graph import build_graph, build_mcp_tools, dump_mermaid, initial_state, load_sop, mcp_params

TESTS = [
    "磁盘还剩多少空间？",
    "上次 rerank 是怎么配的？",
    "4090 租 8小时多少钱？",
    "磁盘快满了，先查情况再给我处理方案，危险步骤列出来让我确认。",
    "帮我写个请假条。",
]

async def run_one(app, question: str, sop: str) -> dict:
    print(f"\n{'=' * 76}\n[提问] {question}")
    inputs = initial_state(question, sop)

    # 只跑一次 astream：终态从 updates 里累积，绝不 stream 完再 ainvoke
    i, trace, report, confirms, seq = 0, [], "", [], []
    async for update in app.astream(inputs, config={"recursion_limit": 30}, stream_mode = "updates"):
        i += 1
        for node, payload in update.items():
            seq.append(node)
            if not isinstance(payload, dict):
                continue
            trace.extend(payload.get("trace") or [])
            if payload.get("report"):
                report = payload["report"]
            if "confirm_items" in payload:
                confirms = payload.get("confirm_items") or []
            for m in payload.get("messages", []):
                if getattr(m, "tool_calls", None):
                    calls = ", ".join(f"{c['name']}({c['args']})" for c in m.tool_calls)
                    print(f"[{i:02d}] {node:6s} -> 请求工具：{calls}")
                elif isinstance(m, ToolMessage):
                    print(f"[{i:02d}] {node:6s} -> 工具结果：{str(m.content)[:90]}")
            if payload.get("trace"):
                print(f"[{i:02d}] {node:6s} -> {payload['trace'][-1]}")

    print(f"\n[决策链] {' | '.join(trace)}")
    print(f"\n[节点执行链] {' → '.join(seq)}")
    print(f"\n{report or '(空报告)'}")
    print(f"\n[待人工确认] {len(confirms)} 项")
    for c in confirms:
        print(f"  - {c}")
    return {"trace": trace, "report": report, "confirm_items": confirms}

async def main() -> None:
    argv = [a for a in sys.argv[1:]]
    if "--graph" in argv:
        print(dump_mermaid())
        return

    sop = load_sop()
    questions = [a for a in argv if not a.startswith("--")] or TESTS

    async with Client(mcp_params()) as client:
        tools = await build_mcp_tools(client)
        print(f"[MCP] 从独立进程发现 {len(tools)} 个工具：{[t.name for t in tools]}")
        app = build_graph(llm, tools)
        for q in questions:
            await run_one(app, q, sop)

if __name__ == "__main__":
    asyncio.run(main())