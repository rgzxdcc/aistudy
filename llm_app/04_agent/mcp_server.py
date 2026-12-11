"""MCP Server: 把 04_agent/tools.py 的能力暴露为标准 MCP 工具（stdio 传输）

启动：
    python mcp_server.py                # 由 Host(Client) 拉起，一般不用手动跑
    mcp dev mcp_server.py               # 用官方 inspector 在浏览器里手点测试（可选）

铁律：stdout 是 JSON-RPC 协议通道，任何 print() 都必须写到 stderr，否则协议解析崩溃
"""
from __future__ import annotations

import sys
from pathlib import Path

from mcp.server import MCPServer

from tools import (
    TOOL_SCHEMAS,
    estimate_autodl_cost,
    get_system_status,
    run_command,
    search_runbook,
)

ROOT_DIR = Path(__file__).resolve().parents[2]   # .../aistudy

# 单一来源：工具的 description 直接取自手写的 TOOL_SCHEMAS，
# 不让 @mcp.tool() 用干巴的 docstring 自动生成（工具选择准确率会掉）。
SPECS = {s["function"]["name"]: s["function"] for s in TOOL_SCHEMAS}

mcp = MCPServer(
    "ops-toolkit",
    instructions="本机运维与知识库工具集：系统状态查询、本地笔记检索、AutoDL 租卡成本估算"
)

# ============================================================
# 三个 tool：逻辑全部复用 tools.py，这里只做协议层的壳
# ============================================================
@mcp.tool(name="get_system_status", description=SPECS["get_system_status"]["description"])
def get_system_status_tool() -> str:
    """查询本机实时资源状态：CPU、内存、磁盘剩余、Top3 内存进程"""
    return get_system_status()

@mcp.tool(name="estimate_autodl_cost", description=SPECS["estimate_autodl_cost"]["description"])
def estimate_autodl_cost_tool(gpu_type: str, hours: float) -> str:
    """估算 AutoDL 租卡费用：单价 x 时长 = 合计。"""
    return estimate_autodl_cost(gpu_type, hours)

@mcp.tool(name="search_runbook", description=SPECS["search_runbook"]["description"])
def search_runbook_tool(query: str, top_k: int = 3) -> str:
    """在本地笔记与项目文档中检索历史踩坑与方案说明"""
    return search_runbook(query, top_k)

@mcp.tool(name="run_command", description=SPECS["run_command"]["description"])
def run_command_tool(command: str, timeout: int = 15) -> str:
    """执行本机命令；破坏性命令由 project2 的 gate 拦截并请求人工确认。"""
    return run_command(command, timeout)

# ============================================================
# 一个 resource：这一类能力由「应用」读，不经过模型决策
# tools         -> 模型决定调用
# resources     -> 应用/用户读取
# ============================================================
@mcp.resource(
    "notes://index",
    name="notes-index",
    description="本地笔记与项目文档清单（路径列表），供应用侧了解知识库规模",
    mime_type="text/plain",
)
def notes_index() -> str:
    files = sorted((ROOT_DIR / "notes").glob("**/*.md"))
    files += sorted((ROOT_DIR / "llm_app").glob("*/README.md"))
    lines = [str(f.relative_to(ROOT_DIR)) for f in files if f.is_file()]
    return f"共 {len(lines)} 个文档：\n" + "\n".join(lines)

if __name__ == "__main__":
    # 日志一律走 stderr
    print("[mcp_server] starting, transport=stdio", file=sys.stderr)
    mcp.run()