"""Function Calling 裸写： 不用任何框架，手工跑完 tools / tool_choice 的二次往返

运行：
python function_calling_raw.py                  # 跑内置 5 个验收用例
python function_calling_raw.py "磁盘还剩多少？"   # 单句 
python function_calling_raw.py --selftest       # 只测工具层错误分支
python function_calling_raw.py "问题" --dump     # 附带打印完整消息序列
"""

from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace as NS

from config import LLM_MODEL, MAX_STEPS, TEMPERATURE, client, describe
from tools import TOOL_REGISTRY, TOOL_SCHEMAS

SYSTEM_PROMPT = (
    "你是一个本机运维助手。需要真实数据时必须调用工具，不要凭空编造数字。"
    "工具返回错误时，请依据错误提示修正参数后重试；无法解决则如实说明。"
)

# ------------------------------------------------------------
# 协议核心 1：把 assistant 消息原样组装回去（含 tool_calls）
# 不显式构造也行（SDK 能接受 pydantic 对象），但显式写出来才知道线格式长什么样
# ------------------------------------------------------------
def _assistant_message(msg) -> dict:
    d = {"role": "assistant", "content": msg.content}
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return d

# ------------------------------------------------------------
# 协议核心 2：解析参数 -> 查注册表 -> 执行，四类异常全部转成文本回填
# 工具层永不抛异常，错误也是「结果」，模型据此有机会自我纠正
# ------------------------------------------------------------
def execute_one(tc) -> str:
    name = tc.function.name
    raw = tc.function.arguments or "{}"

    try:
        args = json.loads(raw)
        if not isinstance(args, dict):
            raise ValueError(f"参数必须是 JSON 对象，收到 {type(args).__name__}")
    except Exception as e:
        return json.dumps(
            {"error": f"参数不是合法 JSON: {raw[:80]} ({type(e).__name__}: {e})"},
            ensure_ascii=False,
        )

    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return json.dumps(
            {"error": f"未知工具 {name}，可用工具：{list(TOOL_REGISTRY)}"},
            ensure_ascii=False,
        )

    try:
        return str(fn(**args))
    except TypeError as e:  # 缺参数 / 多参数
        return json.dumps({"error": f"参数不匹配：{e}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)

# ------------------------------------------------------------
# 主循环：想 -> 动 -> 看 -> 再想，直到模型不再要求调工具
# ------------------------------------------------------------
def run(question: str, verbose: bool = True) -> tuple[str, list]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    if verbose:
        print(f"\n{'=' * 72}\n[提问] {question}")

    for step in range(1, MAX_STEPS + 1):
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=TEMPERATURE,
            extra_body={"thinking": {"type": "disabled"}},
        )
        elapsed = (time.perf_counter() - t0) * 1000
        choice = resp.choices[0]
        msg, finish = choice.message, choice.finish_reason
        tokens = resp.usage.total_tokens if resp.usage else "?"

        if verbose:
            print(f"\n--- step {step} | finish={finish} | tokens={tokens} | {elapsed:.0f}ms ---")

        messages.append(_assistant_message(msg))

        # 终止条件双判：既看 tool_calls 为空，也看 finish_reason
        if not msg.tool_calls:
            if verbose:
                print(f"\n[最终回答] {msg.content}")
            if finish == "length":
                return (msg.content or "") + "\n[回答被截断，未完整生成]", messages
            return msg.content or "", messages   

        for tc in msg.tool_calls:
            t1 = time.perf_counter()
            out = execute_one(tc)
            dt = (time.perf_counter() - t1) * 1000
            if verbose:
                print(f"[tool] {tc.function.name}({tc.function.arguments}) {dt:.1f}ms")
                print(f"        -> {out[:300]}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
    
    return "[达到 MAX_STEPS 仍未收敛，任务终止]", messages

# ------------------------------------------------------------
# 工具层自测：不调用 LLM，确定性验证四条错误分支
# ------------------------------------------------------------
def selftest() -> None:
    print(f"[env] {describe()}")
    cases = [
        ("get_system_status", "{这不是合法JSON}"),
        ("no_such_tool", "{}"),
        ("estimate_autodl_cost", "{}"),
        ("estimate_autodl_cost", '{"gpu_type": "H100", "hours":8}'),
        ("estimate_autodl_cost", '{"gpu_type": "4090", "hours":8}'),
        ("search_runbook", '{"query": "注意力机制", "top_k":2}'),
        ("search_runbook", '{"query": "QuantumChromodynamics"}'),
        ("get_system_status", "{}"),
    ]
    for name, args in cases:
        tc = NS(id="call_selftest", function=NS(name=name, arguments=args))
        out = execute_one(tc)
        print(f"\n[{name}] args={args}\n    -> {out[:400]}")

# ------------------------------------------------------------
# 5 个验收用例
# ------------------------------------------------------------
TESTS = [
    "磁盘还剩多少空间？",
    "磁盘还剩多少，另外 4090 租 8 小时要多少钱？",
    "你好，你是谁？",
    "A100-40G 租 100 小时多少钱？",
    "笔记里有没有写过注意力机制相关的内容？",
]

def main() -> None:
    argv = [a for a in sys.argv[1:]]
    if "--selftest" in argv:
        selftest()
        return

    dump = "--dump" in argv
    args = [a for a in argv if not a.startswith("--")]
    questions = [args[0]] if args else TESTS

    print(f"[env] {describe()}")
    last_msgs = None
    for q in questions:
        _, last_msgs = run(q)
    if dump:
        print(f"\n{'=' * 72}\n[完整消息序列]")
        print(json.dumps(last_msgs, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()        
