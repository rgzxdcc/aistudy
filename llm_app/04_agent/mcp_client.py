"""MCP Client：直连验解耦调用（不涉及 llm）

运行：
    python mcp_client.py

验证三件事：
    1. 能从独立进程里发现工具（tools/list）
    2. 能读出 resource(resources/list + resources/read)
    3. 能真正执行工具拿到结果（tools/call)
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = Path(__file__).with_name("mcp_server.py")
print(SERVER)

async def main() -> None:
    # dtdio 子进程默认不继承父进程环境变量：需要传 env，否则 server 侧读不到 .env 里的密钥
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], env={**os.environ})

    async with Client(params) as client:
        # ---------- 1. tools/list ----------
        tools = (await client.list_tools()).tools
        print(f"[tools/list] 发现 {len(tools)} 个工具")
        for t in tools:
            props = list((t.input_schema or {}).get("properties", {}))
            required = (t.input_schema or {}).get("required", [])
            print(f"   - {t.name}({', '.join(props)}) required={required}")
            print(f"        desc: {(t.description or '')[:70]}")

        # ---------- 2. resources/list + read ----------
        resources = (await client.list_resources()).resources
        print(f"\n[resource/list] 发现 {len(resources)} 个资源")
        for r in resources:
            print(f"    -{r.uri} ({r.name})")
        if resources:
            uri = str(resources[0].uri)
            read = await client.read_resource(uri)
            text = getattr(read.contents[0], "text", str(read.contents[0]))
            print(f"[resources/read] {uri} 前两行：")
            print("\n".join(text.splitlines()[:2]))
        
        # ---------- 3. tools/call ----------
        print("\n[tools/call] search_runbook(query='rerank', top_k=2)")
        r1 = await client.call_tool("search_runbook", {"query":"rerank", "top_k": 2})
        print(f"    is_error={r1.is_error}")
        for c in r1.content:
            print("  ->", getattr(c, "text", str(c))[:160].replace("\n", " | "))

        print("\n[tools/call] get_system_status()")
        r2 = await client.call_tool("get_system_status", {})
        print(f"    is_error={r2.is_error}")
        for c in r2.content:
            print("  ->", getattr(c, "text", str(c))[:200].replace("\n", " | "))

        print("\n[tools/call] 故意传非法参数 estimate_autodl_cost(gpu_type='H100', hours=8)")
        r3 = await client.call_tool("estimate_autodl_cost", {"gpu_type": "H100", "hours": 8})
        print(f"    is_error={r3.is_error}")
        for c in r3.content:
            print("  ->", getattr(c, "text", str(c))[:160].replace("\n", " | "))

if __name__ == "__main__":
    asyncio.run(main())