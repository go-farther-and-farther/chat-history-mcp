# Chat History MCP

English | [中文](README_zh.md)

Local knowledge base search for [LM Studio](https://lmstudio.ai/) via MCP. Turns your chat history into a searchable knowledge base with hybrid BM25 + semantic search.

## Features

- **MCP Server** — plugs into LM Studio as a tool, no extra setup needed
- **Hybrid Search** — BM25 keyword + semantic embeddings, fused via Reciprocal Rank Fusion (RRF)
- **Auto-Extract** — automatically pulls conversations from LM Studio and Chatbox AI on startup
- **Session Dedup** — tracks returned results across queries, no repetition
- **Multi-format** — `.txt`, `.md`, `.json` (Chatbox / LM Studio export)

## Quick Start

### Requirements

- Python 3.10+
- LM Studio with a chat model loaded

### Install

```bash
git clone https://github.com/go-farther-and-farther/chat-history-mcp.git
cd chat-history-mcp
pip install -r requirements.txt
```

### Configure

```bash
cp config.example.yaml config.yaml
```

Edit `config.yaml` if needed (defaults work for most cases).

### Connect to LM Studio

Add to `~/.lmstudio/mcp.json`:

```json
{
  "mcpServers": {
    "local-knowledge-base": {
      "command": "python",
      "args": ["D:/path/to/chat-history-mcp/mcp_server.py"]
    }
  }
}
```

Restart LM Studio. The model now has access to the knowledge base tools.

### Add Knowledge

Drop your files into `knowledge/`:

| Source | How |
|---|---|
| LM Studio conversations | Auto-extracted on MCP startup |
| Chatbox AI exports | Place `chatbox-exported-data-*.json` in `knowledge/chatbox/` |
| Manual documents | Any `.txt` or `.md` file with `=== topic ===` headers |

## MCP Tools

| Tool | Description |
|---|---|
| `search_history` | Search local knowledge base (hybrid BM25 + semantic, RRF fusion) |
| `web_search` | Search the web via Tavily API (requires API key) |
| `clear_history` | Clear search cache for a new conversation topic |

## Configuration

Edit `config.yaml`:

| Option | Default | Description |
|---|---|---|
| `api_base` | `http://127.0.0.1:1234/v1` | OpenAI-compatible API endpoint |
| `chat_model` | auto-detect | Chat model name |
| `embed_model` | `text-embedding-bge-small-zh-v1.5` | Embedding model |
| `knowledge_dir` | `knowledge` | Path to knowledge base |
| `chunk_size` | `500` | Max characters per chunk |
| `chunk_overlap` | `50` | Overlap between chunks |
| `include_assistant` | `false` | Index AI responses alongside user input |
| `top_k` | `3` | Default search results |
| `max_iterations` | `3` | Max tool call loops per query |
| `auto_extract` | `true` | Auto-extract conversations on MCP startup |
| `tavily_api_key` | `""` | Tavily API key for web search |

## How It Works

```
MCP Startup
    |
    v
Auto-Extract (LM Studio + Chatbox conversations → knowledge/*.txt)
    |
    v
Load & Index (chunk → embed → cache)
    |
    v
Search Query
    |
    +-- BM25 Keyword Search (jieba tokenization)
    +-- Semantic Search (cosine similarity)
    |
    v
RRF Fusion (k=5) → Dedup → Results
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed technical documentation.

## Standalone Agent

You can also run the agent directly in CLI without LM Studio:

```bash
python agent.py
python agent.py --model qwen3-7b --dir ./my_docs
```

Chat commands: `/rag <dir>`, `/clear`, `/model`, `/quit`

## License

MIT
