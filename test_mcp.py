# -*- coding: utf-8 -*-
"""Test MCP tools directly without a model."""

import asyncio
import json
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_server


async def main():
    server_params = StdioServerParameters(
        command="python",
        args=["mcp_server.py"],
    )

    async with stdio_server(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # List available tools
            tools = await session.list_tools()
            print("=== Available Tools ===")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description[:80]}...")
            print()

            # Interactive loop
            while True:
                print("Commands: s=搜索, w=联网搜索, q=退出")
                cmd = input("> ").strip().lower()

                if cmd == "q":
                    break

                elif cmd == "s":
                    query = input("搜索关键词: ").strip()
                    if not query:
                        continue
                    mode = input("模式 (hybrid/keyword/semantic, 默认hybrid): ").strip() or "hybrid"
                    top_k = input("返回条数 (默认10): ").strip()
                    top_k = int(top_k) if top_k else 10

                    args = {"query": query, "top_k": top_k, "mode": mode}
                    print(f"\n调用 search_history({json.dumps(args, ensure_ascii=False)})")
                    print("---")
                    result = await session.call_tool("search_history", args)
                    for c in result.content:
                        print(c.text)
                    print("---\n")

                elif cmd == "w":
                    query = input("搜索内容: ").strip()
                    if not query:
                        continue
                    args = {"query": query}
                    print(f"\n调用 web_search({json.dumps(args, ensure_ascii=False)})")
                    print("---")
                    result = await session.call_tool("web_search", args)
                    for c in result.content:
                        print(c.text)
                    print("---\n")

                else:
                    print("未知命令")


if __name__ == "__main__":
    asyncio.run(main())
