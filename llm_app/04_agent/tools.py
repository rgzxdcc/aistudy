"""三个真实工具 + schema 注册表 + 执行注册表

设计原则：
1. 工具函数永远不抛异常，一律返回字符串（错误也当正常结果回传给模型）
2. schema 的 description 写给模型看：写「何时调用」+ 「返回什么」
"""

from __future__ import annotations

import sys
import re
from pathlib import Path

import psutil
from config import ROOT_DIR

# ============================================================
# 工具 1：系统状态
# ============================================================
def get_system_status() -> str:
    """本机实时 CPU / 内存 / 磁盘 / Top3 内存进程"""
    try:
        # psutil.cpu_percent() 首次调用恒为 0.0（需要两次采样差值），故必须给 interval
        cpu = psutil.cpu_percent(interval=0.3)
        cores = psutil.cpu_count(logical=True) or 1
        vm = psutil.virtual_memory()
        path = "/System/Volumes/Data" if sys.platform == "darwin" else "/"
        du = psutil.disk_usage(path)
        gb = 1024 ** 3

        top = []
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                mi = p.info.get("memory_info")
                if mi is None:
                    continue
                top.append((mi.rss, p.info.get("name") or "?"))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        top.sort(key=lambda x: x[0], reverse=True)
        top_str = ", ".join(f"{n}({r / gb:.1f}G)" for r,n in top[:3]) or "无"

        # 口径统一：只用「总量 - 可用量」推算已用，保证三个数字能自洽相加
        mem_used = vm.total - vm.available
        disk_used = du.total - du.free

        return "\n".join([
            f"CPU: {cpu:.1f}% ({cores} 逻辑核)",
            f"内存: 总{vm.total / gb:.1f}G，可用 {vm.available / gb:.1f}G"
            f"({vm.available / vm.total * 100:.1f}% 可用)，已用 {mem_used / gb:.1f}G",
            f"磁盘 /: 总 {du.total / gb:.1f}G，剩余 {du.free / gb:.1f}G"
            f"({du.free / du.total * 100:.1f}% 可用)，已用 {disk_used / gb:.1f}G",
            f"Top3 内存进程：{top_str}",
        ])
    except Exception as e:
        return f"获取系统状态失败：{type(e).__name__}:{e}"

# ============================================================
# 工具 2：AutoDL 租卡成本估算
# 价值：让模型自己填参数、自己算钱 -- 它算数不可靠，这正是要工具的理由
# ============================================================
AUTODL_PRICE = {"4090": 1.68, "A100-40G": 3.58, "3090": 1.18}

def estimate_autodl_cost(gpu_type: str, hours: float) -> str:
    key = str(gpu_type).strip()
    matched = next((k for k in AUTODL_PRICE if k.lower() == key.lower()), None)
    if matched is None:
        # 必须回传可选值，否则模型无法自我纠正
        return f"错误：未知显卡类型 {gpu_type!r}。可选值：{', '.join(AUTODL_PRICE)}"
    
    try:
        h = float(hours)
    except (TypeError, ValueError):
        return f"错误：hours 必须是数字，收到 {hours!r}"

    if not (0 < h <= 720):
        return f"错误：hours 需在（0, 720）区间，收到 {h}"
    
    unit = AUTODL_PRICE[matched]
    return (f"{matched} 单价 {unit} 元/时 x {h:g} 时 = {round(unit * h, 2)} 元"
            f"（示意价，以 AutoDL 官网为准）")

# ============================================================
# 工具 3：本地知识库检索（不接 Milvus，避免 milvus-lite 进程锁）
# ============================================================
_CJK = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[a-zA-Z0-9_]+")

def _query_tokens(q: str) -> set[str]:
    """英文按词、中文按字符二元组切分（无分词器的最小可用方案）"""
    toks = {w.lower() for w in _WORD.findall(q)}
    cjk = "".join(_CJK.findall(q))
    if len(cjk) == 1:
        toks.add(cjk)
    for i in range(len(cjk) - 1):
        toks.add(cjk[i:i+2])
    return {t for t in toks if t}

def _iter_paragraphs(path: Path):
    """按空行/标题切段，产出（起始行号，段落文本）"""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return
    buf: list[str] = []
    start = 1
    for i, line in enumerate(lines, start=1):
        if  line.lstrip().startswith("#"):
            if buf:
                yield start, "\n".join(buf)
                buf = []
            yield i, line
            continue
        if not line.strip():
            if buf:
                yield start, "\n".join(buf)
                buf = []
            continue
        if not buf:
            start = i
        buf.append(line)
    if buf:
        yield start, "\n".join(buf)

def _corpus_files() -> list[Path]:
    files = list((ROOT_DIR / "notes").glob("**/*.md"))
    files += list((ROOT_DIR / "llm_app").glob("*/README.md"))
    return [f for f in files if f.is_file()]

def search_runbook(query: str, top_k: int = 3) ->str:
    query = str(query or "").strip()
    if not query:
        return "错误：query 不能为空"

    tokens = _query_tokens(query)
    if not tokens:
        return f"错误：检索词 {query!r} 未提取到有效关键词"
    
    try:
        k = max(1, min(int(top_k), 5))
    except (TypeError, ValueError, OverflowError):
        k = 3
    
    scored  =[]
    for f in _corpus_files():
        for line_no, para in _iter_paragraphs(f):
            low = para.lower()
            hits = sum(low.count(t) for t in tokens)
            if hits == 0:
                continue
            # 长度归一化：避免最长的段落霸榜
            scored.append((hits / (len(para) ** 0.5), f, line_no, para))

    if not scored:
        return f'未找到与 {query!r} 相关的内容，建议更换关键词'

    scored.sort(key = lambda x: x[0], reverse=True)
    out = []
    for _, f, line_no, para in scored[:k]:
        rel = f.relative_to(ROOT_DIR)
        body = " ".join(para.split())[:300]
        out.append(f"[{rel}#L{line_no}] {body}")
    return "\n\n".join(out)


# ============================================================
# 工具 4：命令执行（HITL 的出发点）
# 设计：本函数「只负责执行」，危险命令的拦截与人工确认由 project2 的 gate + confirm 节点负责
#       （拦截点唯一，避免双重防护互相打架；见 project2/nodes.py 的 is_dangerous_call）
# ============================================================
import shlex
import subprocess

# 危险模式表：唯一消费者是 project2 的 gate（路由判断），run_command 本身不做二次拦截，
# 否则「人工批准后」的调用也会被自己挡住。若将来把这个 Server 暴露给其他 Host（无 gate），需在 MCP wrapper 层重新加一道拦截
DANGEROUS_CMD = ("rm ", "truncate", "mv ", "kill", "restart", "systemctl", "chmod", "dd ",
                 ">", ">>", "shutdown", "reboot", "sudo", "mkfs")

def run_command(command: str, timeout: int = 15) -> str:
    """执行一条本机命令（危险命令的确认由 project2 的 gate 负责，本函数只负责执行）"""
    cmd = (command or "").strip()
    if not cmd:
        return "错误：命令为空"
    try:
        proc = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return f"错误：{type(e).__name__}: {e}"

    body = (proc.stdout or "").strip()[:800]
    if proc.stderr:
        body += f"\n[stderr] {(proc.stderr or '').strip()[:300]}"
    return f"退出码 {proc.returncode}\n{body or '(无输出)'}"


# ============================================================
# 注册表：一份给模型看（schema），一份给自己执行（callable）
# ============================================================
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description":(
                "查询本机实时资源状态：CPU 使用率、内存占用、磁盘剩余空间、内存占用最高的 3 个进程。"
                "当用户询问机器负载、内存、磁盘空间、机器是否卡顿时调用。无参数，返回多行文本。"
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_autodl_cost",
            "description": (
                "估算 AutoDL 平台租用 GPU 的费用。当用户询问租某型号显卡多少小时要花多少钱时调用。"
                "返回单价、时长与合计金额；若显卡类型或时长非法，返回错误并列出可选值。"
            ),
            "parameters": {
            "type": "object",
            "properties": {
                "gpu_type": {
                    "type": "string",
                    "enum":list(AUTODL_PRICE),
                    "description": "显卡型号，必须是枚举值之一",
                },
                "hours": {
                    "type": "number",
                    "description": "租用时长（小时），取值 (0, 720]",
                },
            },
            "required": ["gpu_type", "hours"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_runbook",
            "description": (
                "在本地技术笔记与项目文档中做关键词检索，用于查历史踩坑记录、方案说明、命令用法。"
                "当用户的问题涉及「我们之前怎么处理的 / 笔记里有没有写过 / 某个配置怎么配」时调用。"
                "返回若干片段，每条带 文件路径#行号 便于溯源；未命中时明确告知未找到。"
            ),
            "parameters":{
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词，中文或英文"},
                    "top_k": {
                        "type": "integer",
                        "description": "返回片段数，默认 3， 范围 1-5",
                        "minimum": 1, 
                        "maximum": 5,
                    },
                },
                "required": ["query"],
            },   
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description":(
                "执行一条本机命令并返回输出，用于查看实时状态（如 df -h、du -sh、ls -lh、 ps aux、 find、tail）。"
                "注意：修改性/破坏性命令（rm、truncate、mv、kill、systemctl、重定向）会被上层拦截并请求用户确认，"
                "因此你可以正常发起，不要自行回避。当需要真实命令输出而不是估算时调用。"
            ),
            "parameters":{
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "要执行的命令，单条，不含管道"},
                    "timeout": {"type": "integer", "description": "超时秒数，默认 15"},
                },
                "required": ["command"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "get_system_status": get_system_status,
    "estimate_autodl_cost": estimate_autodl_cost,
    "search_runbook": search_runbook,
    "run_command": run_command,
}