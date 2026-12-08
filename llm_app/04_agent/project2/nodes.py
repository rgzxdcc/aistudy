"""项目 2 的节点集合

约定：
    - 节点函数是 「吃 State、吐增量 dict」的纯函数；有副作用的（调 LLM）写成 async
    - 需要 LLM 的节点用工厂函数注入 bound_llm，方便同一套逻辑挂不同工具集
    - 工具层错误一律是「文本结果」而不是异常，所以判定失败要判内容
"""
from __future__ import annotations

import re
from typing import Callable, Literal
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from .state import OpsState

MAX_REFLECT = 2
# 只认「结果开头」的错误前缀，不做全文子串匹配。
# 原因：search_runbook 的正常命中里常含"错误/报错"字样（比如讲 DataDirLockedError 的笔记），
# 子串匹配会把正常结果误判为失败，进而白跑 reflect、甚至掩盖掉真正的答案。
ERROR_PREFIXES = ("错误", '{"error"', "[MCP 调用失败]", "未找到", "Error:")

# 危险操作关键字：命中即视为需人工确认（作为 LLM 自我申报之外的一道兜底）
DANGEROUS = ("truncate", "rm ", "rmdir", "mv ", "kill", "restart", "systemctl", "chmod", "dd ")

# ============================================================
# 系统提示：把 SOP 文档注入上下文
# 这就是「流程层用文档、能力层用 MCP」的落地方式
# ============================================================
BASE_SYSTEM = (
    "你是「个人知识库智能运维助手」，服务对象是一名开发者。"
    "需要真实数据时必须调用工具，绝不编造数字、路径或参数默认值。"
    "工具返回错误时，按错误提示修正参数后重试；无法完成就如实说明。"
)

def build_system_prompt(sop: str) -> str:
    return f"{BASE_SYSTEM}\n\n以下是必须遵守的《运维排障 SOP》：\n\n{sop.strip()}\n"

# ============================================================
# 判定：最近一条工具结果是否失败
# ============================================================
def last_tool_error(state: OpsState) -> str | None:
    for m in reversed(state["messages"]):
        if isinstance(m, ToolMessage):
            content = str(m.content).lstrip()
            # startswith 传 tuple：命中任一前缀才算失败
            return content if content.startswith(ERROR_PREFIXES) else None
    return None


# ============================================================
# agent: 读历史 -> 决定调工具还是直接答
# ============================================================
def make_agent_node(bound_llm) -> Callable[[OpsState], dict]:
    async def agent_node(state: OpsState) -> dict:
        response = await bound_llm.ainvoke(state["messages"])
        if getattr(response, "tool_calls", None):
            names = ",".join(c["name"] for c in response.tool_calls)
            trace = f"agent → 决定调用[{names}]"
        else:
            trace = "agent → 直接作答"
        return {"messages": [response], "trace": [trace]}
    
    return agent_node


# ============================================================
# reflect: 带错误信息重新推理，明确禁止同样参数重试
# ============================================================
REFLECT_PROMPT = (
    "你是自我纠错模块。上一次工具调用返回了错误。"
    "判断错误类型（参数缺失/取值非法/检索词不当/工具不支持），修正后重新调用工具；"
    "若判断工具无法完成，直接给出可执行的替代方案。绝对不要用完全相同的参数重试。"
)

def make_reflect_node(bound_llm) -> Callable[[OpsState], dict]:
    async def reflect_node(state: OpsState) -> dict:
        err = last_tool_error(state) or "未知错误"
        hint = HumanMessage(content=f"【纠错提示】上一次工具返回：{err}\n 请修正后重试。")
        response = await bound_llm.ainvoke(
            [SystemMessage(REFLECT_PROMPT), *state["messages"], hint]
        )
        n = state.get("retries", 0) + 1
        return {
            "messages": [hint, response],
            "retries": n,
            "trace": [f"reflect#{n} ← {err[:40]}"],
        }

    return reflect_node


# ============================================================
# give_up: 达到上限后的降级（不是失败，是产品设计）
# ============================================================
def make_give_up_node(plain_llm) -> Callable[[OpsState], dict]:
    async def give_up_node(state: OpsState) -> dict:
        hint = HumanMessage(content=(
            "工具已连续失败达到上限，请不要再调用工具，直接说明三件事："
            "① 目前掌握的信息； ② 失败的可能原因； ③ 建议用户手工执行的步骤。"
        ))
        response = await plain_llm.ainvoke([*state["messages"], hint])
        return {
            "messages": [hint, response],
            "trace": [f"give_up (已重试 {state.get('retries', 0)} 次)"],
        }
    
    return give_up_node

# ============================================================
# report: 终态节点，输出给人看的结构化报告 + 给机器看的 CONFIRM 尾巴
# 这是项目 2 与 demo 的分界线：交付物是报告，不是一句回答
# ============================================================
REPORT_PROMPT = """你负责把本次排障过程整理成一份给人看的报告。严格按下列 Markdown 结构输出，不要寒暄：

## 现状
（1-3 条，必须带具体数字；没有数据就写「数据不足」）

## 判断
（根因或最可能原因；不确定就明确写「不确定」）

## 建议步骤
1. ......
2. ......

## 需要你确认的操作
（必须由人确认后才可执行的破坏性操作，每条带原因与风险；没有就写「无」）

在正文最后另起一行，输出机器可读标记（不要混进上面正文）：
CONFIRM: 操作1 | 操作2
没有需确认项时输出：CONFIRM: none

若问题明显超出运维职责范围（如写请假条），只输出：
## 现状
超出职责范围：<一句话说明>
CONFIRM: none
"""

# 全角冒号「：」也要接受：模型输出中文标点时经常用全角，正则只写半角会静默解析失败
_CONFIRM_RE = re.compile(r"^\s*CONFIRM\s*[:：]\s*(.*)$", re.IGNORECASE)

def _split_confirm(raw: str) ->tuple[str, list[str]]:
    """把报告正文与 CONFIRM 尾巴分开；顺带用关键词兜底补漏"""
    lines, confirm = [], []
    for line in raw.splitlines():
        m = _CONFIRM_RE.match(line)
        if m:
            for item in m.group(1).split("|"):
                item = item.strip()
                if item and item.lower() != "none":
                    confirm.append(item)
            continue
        lines.append(line)
    
    report = "\n".join(lines).strip()

    # 兜底：报告里出现了破坏性命令但 LLM 忘了申报，自动补进待确认清单
    lowered = report.lower()
    for kw in DANGEROUS:
        if kw in lowered and not any(kw.strip() in c.lower() for c in confirm):
            confirm.append(f"(兜底命中关键字 {kw.strip()}) 见报告「建议步骤」")
            break

    return report, confirm

def make_report_node(plain_llm) -> Callable[[OpsState], dict]:
    async def report_node(state: OpsState) -> dict:
        response = await plain_llm.ainvoke(
            [SystemMessage(REPORT_PROMPT), *state["messages"], HumanMessage("请现在输出报告。")]
        )
        report, confirm = _split_confirm(response.content or "")
        return {
            "messages": [response],
            "report": report,
            "confirm_items": confirm,
            "trace": [f"report (待确认 {len(confirm)} 项)"],
        }
        
    return report_node


# ============================================================
# 三个路由决策点
# ============================================================
def route_after_agent(state: OpsState) -> Literal["tools", "report"]:
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "report"

def route_after_tools(state: OpsState) -> Literal["agent", "reflect", "give_up"]:
    if last_tool_error(state) is None:
        return "agent"
    if state.get("retries", 0) >= MAX_REFLECT:
        return "give_up"
    return "reflect"

def route_after_reflect(state: OpsState) -> Literal["tools", "report"]:
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "report"