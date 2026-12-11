"""项目 2 的 State 定义：整个图的唯一真相源

字段设计原则：
    1. 只放 「这一步决策需要的信息」，不放数据库
    2. 需要累加的字段用 reducer(messages / trace)
    3. 需要覆盖的字段不写 reducer (retries / report / confirm_items)
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

class OpsState(TypedDict):
    # 对话与工具调用记录：add_messages 按 id 追加/更新，不能写成裸 list
    messages: Annotated[list, add_messages]

    # 已反思次数：无 reducer -> 每次返回新值即覆盖
    retries: int

    # 决策链：agent/report/give_up 每步写一条，用于复盘
    trace: Annotated[list[str], operator.add]

    # report 节点产出的终态：不是一句回答，而是一份结构化报告
    report: str

    # 从报告里解析出的「待人工确认」危险操作
    confirm_items: list[str]

    # HITL: confirm 节点的人工裁决（无 reducer -> 覆盖）
    #   True = 批准，dangerous tool_call 交给 tools 真正执行
    #   False = 拒绝，回填 ToolMessage 说明未执行，直接进 report
    approved: bool

    # 上下文压缩：已被压缩掉的旧消息留下的滚动摘要（无 reducer -> 覆盖）
    summary: str

    # 已压缩的消息条数（可观测性：证明压缩真的发生过）
    compacted: int