# -*- coding: utf-8 -*-
"""MCP Server: local knowledge base search + web search.

Exposes two tools:
- search_history: search local knowledge base (LM Studio / Chatbox conversations)
- web_search: search the web via Tavily

Usage:
    python mcp_server.py
"""

import os
import sys
import json
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    stderr = getattr(sys.stderr, "reconfigure", None)
    if stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

def log(msg):
    print(msg, file=sys.stderr, flush=True)

LOG_FILE = Path(__file__).parent / "mcp_usage.jsonl"

def log_usage(tool: str, args: dict, result: str, meta: dict = None):
    entry = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tool": tool,
        "args": args,
        "result_preview": result[:200]
    }
    if meta:
        entry["meta"] = meta
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

log("[MCP] Starting server...")

import yaml
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# === Load config ===
config_path = Path(__file__).parent / "config.yaml"
config = {}
if config_path.exists():
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

# === Knowledge base (lazy load) ===
store = None
kw_search = None
_kb_loaded = False

cfg = {}

def _ensure_kb():
    global store, kw_search, cfg, _kb_loaded
    if _kb_loaded:
        return
    _kb_loaded = True
    from agent import VectorStore, BM25Search, cfg as agent_cfg
    cfg = agent_cfg
    log("[MCP] Loading knowledge base...")
    store = VectorStore()
    kw_search = BM25Search()
    if cfg["knowledge_dir"].exists():
        store.load()
        kw_search.load(store)
        log(f"[MCP] Loaded {len(store.chunks)} chunks")
    else:
        log(f"[MCP] Knowledge dir not found: {cfg['knowledge_dir']}")

# === Tavily web search ===
tavily_key = config.get("tavily_api_key", os.environ.get("TAVILY_API_KEY", ""))
tavily_client = None
if tavily_key:
    try:
        from tavily import TavilyClient
        tavily_client = TavilyClient(api_key=tavily_key)
        log("[MCP] Tavily web search enabled")
    except ImportError:
        log("[MCP] tavily-python not installed, web search disabled")
else:
    log("[MCP] No tavily_api_key in config, web search disabled")


def _normalize(results):
    if not results:
        return results
    scores = [r["score"] for r in results]
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        for r in results:
            r["score"] = 1.0
    else:
        for r in results:
            r["score"] = (r["score"] - min_s) / (max_s - min_s)
    return results


def search_history(query: str, top_k: int = 10, mode: str = "hybrid") -> tuple:
    """Search the local knowledge base. Modes: hybrid, keyword, semantic.
    Returns (text, meta) where meta has scores and counts."""
    _ensure_kb()
    top_k = max(1, min(top_k, 30))

    def _body(t): return t.split("\n", 1)[-1] if "\n" in t else t

    if mode == "keyword":
        results = kw_search.search(query, top_k)
    elif mode == "semantic":
        results = store.search(query, top_k)
    else:
        bm25_w = cfg.get("bm25_weight", 1)
        vector_w = cfg.get("vector_weight", 1)
        total_w = bm25_w + vector_w
        bm25_count = max(1, round(top_k * bm25_w / total_w)) * 2
        vector_count = max(1, round(top_k * vector_w / total_w)) * 2
        kw_results = _normalize(kw_search.search(query, bm25_count))
        sem_results = _normalize(store.search(query, vector_count))
        doc_map = {}
        for r in kw_results:
            key = _body(r["text"])[:80]
            if key not in doc_map:
                doc_map[key] = {"text": r["text"], "source": r["source"], "score": r["score"] * bm25_w}
        for r in sem_results:
            key = _body(r["text"])[:80]
            weighted = r["score"] * vector_w
            if key in doc_map:
                doc_map[key]["score"] += weighted
            else:
                doc_map[key] = {"text": r["text"], "source": r["source"], "score": weighted}
        results = sorted(doc_map.values(), key=lambda x: x["score"], reverse=True)[:top_k]

    if not results:
        return "No relevant documents found.", {"count": 0, "top_score": 0, "avg_score": 0, "sources": []}

    scores = [r["score"] for r in results]
    sources = list(set(r["source"] for r in results))
    meta = {
        "count": len(results),
        "top_score": round(max(scores), 3),
        "avg_score": round(sum(scores) / len(scores), 3),
        "sources": sources
    }
    parts = [f"[{r['source']}] {r['text']}" for r in results]
    return "\n---\n".join(parts), meta


def web_search(query: str, max_results: int = 5) -> tuple:
    """Search the web via Tavily. Returns (text, meta)."""
    if not tavily_client:
        return "Web search not available. Set tavily_api_key in config.yaml.", {"count": 0}
    max_results = max(1, min(max_results, 10))
    try:
        response = tavily_client.search(query, max_results=max_results)
        results = response.get("results", [])
        if not results:
            return "No results found.", {"count": 0}
        parts = []
        urls = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "")
            snippet = r.get("content", "")
            url = r.get("url", "")
            urls.append(url)
            parts.append(f"{i}. {title}\n   {snippet}\n   {url}")
        meta = {"count": len(results), "urls": urls}
        return "\n\n".join(parts), meta
    except Exception as e:
        return f"Search error: {e}", {"count": 0, "error": str(e)}


# === MCP Server ===
server = Server("local-ai-agent")


@server.list_tools()
async def list_tools():
    tools = [
        Tool(
            name="search_history",
            description=(
                "Search the local knowledge base containing user inputs from "
                "LM Studio and Chatbox AI conversations. Returns relevant text chunks "
                "with topic headers. Use keyword mode for exact term matching, "
                "semantic mode for topic/concept search, hybrid mode for balanced results. "
                "Search up to 3 times with different keywords and modes for better coverage. "
                "IMPORTANT: When the user asks you to search, call this tool immediately without analyzing the search intent. Think carefully only when composing your answer from the results."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords or question"},
                    "top_k": {"type": "integer", "description": "Number of results (1-30, default 10)"},
                    "mode": {"type": "string", "enum": ["hybrid", "keyword", "semantic"],
                             "description": "Search mode: hybrid (default), keyword (exact), semantic (meaning)"}
                },
                "required": ["query"]
            }
        )
    ]
    if tavily_client:
        tools.append(
            Tool(
                name="web_search",
                description=(
                    "Search the web for current information. Returns titles, snippets, and URLs. "
                    "Use this for questions about recent events, facts, or topics not in the local knowledge base."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "max_results": {"type": "integer", "description": "Number of results (1-10, default 5)"}
                    },
                    "required": ["query"]
                }
            )
        )
    return tools


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    meta = None
    try:
        if name == "search_history":
            result, meta = search_history(
                arguments.get("query", ""),
                arguments.get("top_k", 10),
                arguments.get("mode", "hybrid")
            )
        elif name == "web_search":
            result, meta = web_search(
                arguments.get("query", ""),
                arguments.get("max_results", 5)
            )
        else:
            raise ValueError(f"Unknown tool: {name}")
    except Exception as e:
        result = f"Error: {e}"
    log_usage(name, arguments, result, meta)
    return [TextContent(type="text", text=result)]


async def main():
    log("[MCP] Server ready, waiting for connections...")
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
