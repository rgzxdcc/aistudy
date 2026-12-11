"""项目 2 入口：智能运维与知识助手

运行（先 cd 到 llm_app/04_agent）:
    python -m project2.main
    python -m project2.main "磁盘还剩多少？"
    python -m project2.main --graph
"""
from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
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

async def run_segment(app, stream_input, config, i: int = 0):
    """跑一段（可能是首轮，也可能是 resume），返回（i, trace, seq, report, confirms）"""
    trace, seq, report, confirms, summary = [], [], "", [], ""
    async for update in app.astream(stream_input, config=config, stream_mode="updates"):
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
            if payload.get("summary"):
                summary = payload["summary"]
            for m in payload.get("messages", []):
                if getattr(m, "tool_calls", None):
                    calls = ", ".join(f"{c['name']}({c['args']})" for c in m.tool_calls)
                    print(f"[{i:02d}] {node:6s} -> 请求工具：{calls}")
                elif isinstance(m, ToolMessage):
                    print(f"[{i:02d}] {node:6s} -> 工具结果：{str(m.content)[:90]}")
            if payload.get("trace"):
                print(f"[{i:02d}] {node:6s} -> {payload['trace'][-1]}")

    return i, trace, seq, report, confirms, summary

def ask_approval(payload: dict) -> bool:
    """人工裁决。非交互场景可用环境变量 P2_APPROVE=y / n 跳过 input()"""
    print("\n ⚠️ 需要人工确认（图已挂起，进程可安全退出）：")
    for cmd in payload.get("待确认命令", []):
        print(f"    命令：{cmd}")
    print(f"    风险：{payload.get('风险', '未知')}")
    ans = os.getenv("P2_APPROVE") or input("批准执行？(y/n) > ")
    return str(ans).strip().lower().startswith("y")

async def run_one(app, question: str, sop: str, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    snap = await app.aget_state(config)
    # 同一 thread 已有状态时只追加人类问题，否则初始化（含 SOP 系统提示）
    stream_input = initial_state(question, sop) if not snap.values else {"messages": [HumanMessage(question)]}

    print(f"\n{'=' * 76}\n提问 {question} (thread={thread_id})")
    i, trace, seq, report, confirms, summary = await run_segment(app, stream_input, config)

    # 只要有挂起点（snap.next 非空）就进入人工裁决循环
    snap = await app.aget_state(config)
    while snap.next:
        interrupts = snap.tasks[0].interrupts if snap.tasks else []
        payload = interrupts[0].value if interrupts else {}
        approved = ask_approval(payload if isinstance(payload, dict) else {})
        print(f"    → {'批准' if approved else '拒绝'}")
        i, t2, s2, r2, c2, s2_sum = await run_segment(app, Command(resume=approved), config, i)
        trace += t2
        seq += s2
        report = r2 or report
        confirms = c2 or confirms
        summary = s2_sum or summary
        snap = await app.aget_state(config)

    # 摘要存在 State 里：本轮没有新压缩时也要能显示
    final_snap = await app.aget_state(config)
    summary = final_snap.values.get("summary") or summary
    print(f"\n[节点执行链] {' → '.join(seq)}")
    print(f"\n[决策链] {' | '.join(trace)}")
    if summary:
        print(f"\n【压缩摘要 · {len(summary)} 字】\n{summary}")
    print(f"\n{report or '(空报告)'}")
    print(f"\n[报告申报的待确认项] {len(confirms)} 项")
    for c in confirms:
        print(f"  - {c}")
    return {"trace": trace, "report": report, "confirm_items": confirms}

async def main() -> None:
    argv = [a for a in sys.argv[1:]]
    if "--graph" in argv:
        print(dump_mermaid())
        return

    sop = load_sop()
    # --thread t1 让多个问题共享同一会话（演示多轮上下文）；默认每题独立会话
    shared = None
    if "--thread" in argv:
        idx = argv.index("--thread")
        shared = argv[idx + 1] if idx + 1 < len(argv) else None
        argv = argv[:idx] + argv[idx + 2:]

    questions = [a for a in argv if not a.startswith("--")] or TESTS

    # sqlite checkpointer:跨进程持久化
    db = Path(__file__).with_name("memory.sqlite")
    async with Client(mcp_params()) as client, AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        tools = await build_mcp_tools(client)
        print(f"[MCP] 从独立进程发现 {len(tools)} 个工具：{[t.name for t in tools]}")
        print(f"[checkpointer] {db.name} (跨进程持久化)")
        app = build_graph(llm, tools, checkpointer=saver)
        for q in questions:
            tid = shared or f"ops-{uuid.uuid4().hex[:6]}"
            await run_one(app, q, sop, tid)

if __name__ == "__main__":
    asyncio.run(main())