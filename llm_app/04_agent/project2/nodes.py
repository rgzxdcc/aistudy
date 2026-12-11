"""项目 2 的节点集合

约定：
    - 节点函数是 「吃 State、吐增量 dict」的纯函数；有副作用的（调 LLM）写成 async
    - 需要 LLM 的节点用工厂函数注入 bound_llm，方便同一套逻辑挂不同工具集
    - 工具层错误一律是「文本结果」而不是异常，所以判定失败要判内容
"""
from __future__ import annotations

import os
import re
from typing import Callable, Literal
from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from tools import DANGEROUS_CMD     # 与能力层共用同一份危险模式表（单一来源）

from .state import OpsState

MAX_REFLECT = 2

# ---------------- 上下文压缩参数 ----------------
SUMMARY_TRIGGER_TOKENS = 6000    # 估算 tiken 超过就压缩（可用 P2_SUMMARY_TRIGGER 覆盖，便于演示）
SUMMARY_KEEP_RECENT = 8         # 最近 N 条消息原样保留，不参与压缩
SUMMARY_MAX_CHARS = 600         # 摘要正文上限（滚动摘要，不是越长越好）
# 中文约 1.5~2 字符/token，英文约 4 字符/token, 取折中系数做粗估（不追求与真实分词器一致）
CHARS_PER_TOKEN = 2.2

# 只认「结果开头」的错误前缀，不做全文子串匹配。
# 原因：search_runbook 的正常命中里常含"错误/报错"字样（比如讲 DataDirLockedError 的笔记），
# 子串匹配会把正常结果误判为失败，进而白跑 reflect、甚至掩盖掉真正的答案。
ERROR_PREFIXES = ("错误", '{"error"', "[MCP 调用失败]", "未找到", "Error:")

# 危险操作关键字统一取自能力层（tools.DANGEROUS_CMD），不再本地维护第二份
DANGEROUS = DANGEROUS_CMD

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
def _est_tokens(messages: list) ->list:
    """粗估 token：只数 content，工具调用的参数也算进去"""
    chars = 0
    for m in messages:
        chars += len(str(getattr(m, "content", "") or ""))
        for tc in (getattr(m, "tool_calls", None) or []):
            chars += len(str(tc.get("args", "")))
    return int(chars / CHARS_PER_TOKEN)

def _safe_cut(messages: list, keep_recent: int) -> int:
    """算出可安全截断的右边界：msgs[1:cut] 会被压缩，msgs[cut:] 原样保留。
    
    关键约束：不能把 assitant 的 tool_calls 和它对应的 ToolMessage 拆散，
    否则 LLM 会报 400（insufficient tool messages following tool_calls message）.
    做法是从候选点向左回退，直到落在「新回合起点」上。
    """
    if len(messages) <= keep_recent + 1:
        return 1
    cut = len(messages) - keep_recent
    while cut > 1:
        if isinstance(messages[cut], ToolMessage):          # 落在 tool 响应上，左移
            cut -= 1
            continue
        if getattr(messages[cut - 1], "tool_calls", None):  # 上一条是带调用的 AI， 左移
            cut -= 1
            continue
        break
    return max(cut, 1)


def make_agent_node(bound_llm) -> Callable[[OpsState], dict]:
    async def agent_node(state: OpsState) -> dict:
        # 摘要作为『第二条 system 消息』注入：位置稳定、不动原始 messages，利于前缀缓存
        payload = list(state["messages"])
        summary = state.get("summary") or ""
        if summary and len(payload) > 1:
            payload = [payload[0], SystemMessage(f"【既往对话摘要】\n{summary}")] + payload[1:]
        response = await bound_llm.ainvoke(payload)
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

    # 兜底：只在「需要你确认的操作」这一节里扫危险词。
    # 全篇扫描会假阳性 —— 报告正文常出现解释性提及（如"符合 truncate 语义"），
    # 明明已执行/已在正文说明，却被误报成"待确认"。
    marker = "需要你确认的操作"
    sec = report[report.find(marker):] if marker in report else ""
    if sec and "无" not in sec[:20]:          # 该节明确写"无"就不再兜底
        for kw in DANGEROUS:
            if kw in sec.lower() and not any(kw.strip() in c.lower() for c in confirm):
                confirm.append(f"(兜底命中关键字 {kw.strip()}) 见报告「需要你确认的操作」")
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
# compact 节点: 超阈值就把旧消息压成滚动摘要，并物理删除旧消息
# 放在 agent 之前，每次进 agent 前泡一遍（不超阈值时是空操作，几乎零成本）
# ============================================================
SUMMARY_SYSTEM = (
    "你是对话摘要器。把给定的历史对话压缩成要点，必须保留："
    "① 已查到的关键数字与结论；② 涉及的文件路径、命令、参数；"
    "③ 用户明确的偏好与约束；④ 尚未解决或待确认的事项。"
    "禁止编造，禁止给建议，只输出摘要正文，控制在 300 字以内。"
)

def make_compact_node(plain_llm) -> Callable[[OpsState], dict]:
    async def compact_node(state: OpsState) -> dict:
        messages = state["messages"]
        trigger = int(os.getenv("P2_SUMMARY_TRIGGER", SUMMARY_TRIGGER_TOKENS))
        if _est_tokens(messages) < trigger:
            return {}
        
        keep = int(os.getenv("P2_SUMMARY_KEEP", SUMMARY_KEEP_RECENT))   # 默认 8，可适当调小
        cut = _safe_cut(messages, keep)
        if cut <= 1:
            return {}
        
        old = messages[1:cut]       # 跳过 index 0 的基础 system
        prev = state.get("summary") or ""
        transcript = "\n".join(
            f"{type(m).__name__}: {str(getattr(m, 'content', ''))[:400]}" for m in old
        )
        prompt = f"已有摘要 （若有，请合并后重写）：\n{prev or ' (无) '}\n\n新增历史：\n{transcript}"
        response = await plain_llm.ainvoke([SystemMessage(SUMMARY_SYSTEM), HumanMessage(prompt)])
        summary = (response.content or "").strip()[:SUMMARY_MAX_CHARS]

        removed = [RemoveMessage(id=m.id) for m in old if getattr(m, "id", None)]
        return {
            "summary": summary,
            "messages": removed,
            "compacted": (state.get("compacted") or 0) + len(removed),
            "trace": [f"compact: {_est_tokens(messages)} tokens 触发 → 压缩 {len(removed)} 条，摘要 {len(summary)} 字"],
        }

    return compact_node



# ============================================================
# HITL：判断某个 tool_call 是否危险（只看 run_command 的命令参数）
# ============================================================
def is_dangerous_call(tc) -> bool:
    if tc.get("name") != "run_command":
        return False
    cmd = str((tc.get("args") or {}).get("command", ""))
    return any(pat in cmd for pat in DANGEROUS_CMD)

# ============================================================
# confirm 节点： 用 interrupt() 挂起，等人工裁决
# 注意：resume 时本节点会从头再执行一遍，interrupt() 返回 resume 传入的值
# ============================================================
def make_confirm_node() -> Callable[[OpsState], dict]:
    def confirm_node(state: OpsState) -> dict:
        calls = state["messages"][-1].tool_calls or []
        dangerous = [c for c in calls if is_dangerous_call(c)]
        payload = {
            "待确认命令": [(c.get("args") or {}).get("command") for c in dangerous],
            "风险": "破坏性/修改性操作，批准后将真实执行且不可撤销。",
        }
        decision = interrupt(payload)       # ← 图在此挂起，进程可退出

        if decision:
            return {"approved" : True, "trace": ["confirm → 人工批准"]}

        # 拒绝：必须为每个 tool_call 回填 ToolMessage，否则下一轮模型调用会因缺 tool 响应报错
        reject = [
            ToolMessage(
                content="用户拒绝执行该命令。不要重试同样的操作，请在报告中说明未执行并给出只读替代方案。",
                tool_call_id=c["id"],
            )
            for c in calls
        ]
        return {"messages": reject, "approved": False, "trace": ["confirm → 人工拒绝"]}

    return confirm_node

# ============================================================
# 四个路由决策点
# ============================================================
def route_after_agent(state: OpsState) -> Literal["tools", "confirm", "report"]:
    calls = getattr(state["messages"][-1], "tool_calls", None)
    if not calls:
        return "report"
    return "confirm" if any(is_dangerous_call(c) for c in calls) else "tools"

def route_after_confirm(state: OpsState) -> Literal["tools", "report"]:
    return "tools" if state.get("approved") else "report"

def route_after_tools(state: OpsState) -> Literal["agent", "reflect", "give_up"]:
    if last_tool_error(state) is None:
        return "agent"
    if state.get("retries", 0) >= MAX_REFLECT:
        return "give_up"
    return "reflect"

def route_after_reflect(state: OpsState) -> Literal["tools", "report"]:
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "report"