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

print("[MCP] Starting server...", flush=True)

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

# === Session dedup: track returned chunks ===
_seen_keys: set = set()

def reset_seen():
    """Clear seen chunks (call at start of new conversation)."""
    _seen_keys.clear()

# === Usage logging ===
LOG_FILE = Path(__file__).parent / "mcp_usage.md"
_last_log_date = ""  # cache last logged date to avoid re-reading file

def log_usage(tool: str, args: dict, result: str, score_details: list = None):
    global _last_log_date
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    query = args.get("query", "")
    mode = args.get("mode", "")
    score_details = score_details or []

    # Count results
    is_error = False
    if result:
        if "Error" in result[:20] or "not available" in result:
            is_error = True

    # Build result with full content and scores
    if is_error:
        status = f"❌ {result}"
    elif "No relevant" in result or ("No results" in result):
        status = "无结果"
    elif not score_details:
        status = f"```\n{result}\n```"
    else:
        lines = []
        for i, item in enumerate(score_details, 1):
            kw = item.get("kw", 0)
            sem = item.get("sem", 0)
            source = item.get("source", "")
            text = item.get("text", "")
            lines.append(f"#### [{i}] `{source}` kw={kw:.2f} sem={sem:.2f}")
            lines.append(f"```\n{text}\n```")
        status = "\n".join(lines)

    # Add day header if first entry of the day
    if today != _last_log_date:
        _last_log_date = today
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            if LOG_FILE.exists() and LOG_FILE.stat().st_size > 0:
                f.write("\n")
            f.write(f"## {today}\n\n")

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"### {time} `{tool}`\n\n")
        if query:
            f.write(f"- **查询**: {query}")
            if mode:
                f.write(f"  `{mode}`")
            f.write("\n\n")
        f.write(f"{status}\n\n")

# === Knowledge base ===
from agent import VectorStore, BM25Search, cfg

def _auto_extract():
    """Run extract_messages before loading knowledge base (if enabled)."""
    if not config.get("auto_extract", True):
        return
    try:
        from tools.extract_messages import main as extract_messages
        print("[MCP] Auto-extracting conversations...", flush=True)
        extract_messages()
    except Exception as e:
        print(f"[MCP] Auto-extract skipped: {e}", flush=True)

print("[MCP] Loading knowledge base...", flush=True)
_auto_extract()

store = VectorStore()
kw_search = BM25Search()

if cfg["knowledge_dir"].exists():
    store.load()
    kw_search.load(store)
    print(f"[MCP] Loaded {len(store.chunks)} chunks", flush=True)
else:
    print(f"[MCP] Knowledge dir not found: {cfg['knowledge_dir']}", flush=True)

# === Tavily web search ===
tavily_key = config.get("tavily_api_key", os.environ.get("TAVILY_API_KEY", ""))
tavily_client = None
if tavily_key:
    try:
        from tavily import TavilyClient
        tavily_client = TavilyClient(api_key=tavily_key)
        print("[MCP] Tavily web search enabled", flush=True)
    except ImportError:
        print("[MCP] tavily-python not installed, web search disabled", flush=True)
else:
    print("[MCP] No tavily_api_key in config, web search disabled", flush=True)


def search_history(query: str, top_k: int = 10, mode: str = "hybrid") -> tuple:
    """Search the local knowledge base. Returns (result_str, score_details)."""
    top_k = max(1, min(top_k, 30))
    RRF_K = 5  # RRF constant, smaller = more weight on top ranks

    def _body(t): return t.split("\n", 1)[-1] if "\n" in t else t

    if mode == "keyword":
        results = kw_search.search(query, top_k)
        scores = [r["score"] for r in results]
        lo, hi = min(scores), max(scores) if scores else (0, 1)
        score_details = [{"source": r["source"], "text": r["text"], "kw": (r["score"] - lo) / (hi - lo) if hi > lo else 1.0, "sem": 0} for r in results]
    elif mode == "semantic":
        results = store.search(query, top_k)
        scores = [r["score"] for r in results]
        lo, hi = min(scores), max(scores) if scores else (0, 1)
        score_details = [{"source": r["source"], "text": r["text"], "kw": 0, "sem": (r["score"] - lo) / (hi - lo) if hi > lo else 1.0} for r in results]
    else:
        # Reciprocal Rank Fusion: score = Σ (weight / (k + rank))
        bm25_w = cfg.get("bm25_weight", 1)
        vector_w = cfg.get("vector_weight", 1)
        fetch = top_k * 3  # fetch extra to compensate for dedup
        kw_results = kw_search.search(query, fetch)
        sem_results = store.search(query, fetch)

        doc_map = {}
        for rank, r in enumerate(kw_results):
            key = _body(r["text"])[:80]
            if key not in doc_map:
                doc_map[key] = {"text": r["text"], "source": r["source"], "kw": r["score"], "sem": 0, "rrf": 0}
            doc_map[key]["rrf"] += bm25_w / (RRF_K + rank)

        for rank, r in enumerate(sem_results):
            key = _body(r["text"])[:80]
            if key in doc_map:
                doc_map[key]["sem"] = r["score"]
            else:
                doc_map[key] = {"text": r["text"], "source": r["source"], "kw": 0, "sem": r["score"], "rrf": 0}
            doc_map[key]["rrf"] += vector_w / (RRF_K + rank)

        # Filter: remove semantic-only results with weak cosine scores
        doc_map = {k: v for k, v in doc_map.items()
                   if v["kw"] > 0 or v["sem"] >= 0.5}

        results = sorted(doc_map.values(), key=lambda x: x["rrf"], reverse=True)
        score_details = [{"source": r["source"], "text": r["text"], "kw": r["kw"], "sem": r["sem"]} for r in results]

    # Dedup: filter out chunks already returned in this session
    seen_count = 0
    new_results = []
    new_sd = []
    for r, sd in zip(results, score_details):
        key = _body(sd["text"])[:80]
        if key in _seen_keys:
            seen_count += 1
        else:
            _seen_keys.add(key)
            new_results.append(r)
            new_sd.append(sd)
        if len(new_results) >= top_k:
            break
    results, score_details = new_results, new_sd

    if not results:
        if seen_count > 0:
            return f"All {seen_count} relevant results have been returned in previous searches. Try different keywords.", []
        return "No relevant documents found.", []

    if seen_count > 0:
        note = f"\n---\n({seen_count} results already shown in previous searches, skipped)"
        parts = [f"[{r['source']}] {r['text']}" for r in results]
        return "\n---\n".join(parts) + note, score_details
    parts = [f"[{r['source']}] {r['text']}" for r in results]
    return "\n---\n".join(parts), score_details


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web via Tavily."""
    if not tavily_client:
        return "Web search not available. Set tavily_api_key in config.yaml."
    max_results = max(1, min(max_results, 10))
    try:
        response = tavily_client.search(query, max_results=max_results)
        results = response.get("results", [])
        if not results:
            return "No results found."
        parts = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "")
            snippet = r.get("content", "")
            url = r.get("url", "")
            parts.append(f"{i}. {title}\n   {snippet}\n   {url}")
        return "\n\n".join(parts)
    except Exception as e:
        return f"Search error: {e}"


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
                "with topic headers. Use hybrid mode (default) for best results — "
                "it combines keyword matching and semantic understanding. "
                "Only use keyword mode if hybrid misses exact terms, "
                "or semantic mode if hybrid misses conceptual matches. "
                "Try different queries with hybrid mode for better coverage."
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
    tools.append(
        Tool(
            name="clear_history",
            description=(
                "Clear the search history cache. Call this at the start of a new "
                "conversation topic so previously returned results can appear again."
            ),
            inputSchema={"type": "object", "properties": {}}
        )
    )
    return tools


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    score_details = []
    try:
        if name == "clear_history":
            reset_seen()
            result = "Search history cleared."
        elif name == "search_history":
            result, score_details = search_history(
                arguments.get("query", ""),
                arguments.get("top_k", 10),
                arguments.get("mode", "hybrid")
            )
        elif name == "web_search":
            result = web_search(
                arguments.get("query", ""),
                arguments.get("max_results", 5)
            )
        else:
            raise ValueError(f"Unknown tool: {name}")
    except Exception as e:
        result = f"Error: {e}"
        score_details = []
    log_usage(name, arguments, result, score_details)
    return [TextContent(type="text", text=result)]


async def main():
    print("[MCP] Server ready, waiting for connections...", flush=True)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
