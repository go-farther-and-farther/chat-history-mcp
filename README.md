# Local AI Agent

A local AI agent with tool calling and RAG (Retrieval-Augmented Generation) support. Runs on top of [LM Studio](https://lmstudio.ai/) or any OpenAI-compatible API.

## Features

- **Hybrid RAG**: Keyword matching (BM25-like) + semantic embeddings, results merged and deduplicated
- **Topic-aware chunking**: Respects `=== topic ===` document boundaries, keeps headers for context
- **Tool calling**: Agent decides when and how to search, with configurable iteration limits
- **Multiple formats**: Supports `.txt`, `.md`, and `.json` (Chatbox/LM Studio export) knowledge bases
- **Configurable**: Via `config.yaml` and/or CLI arguments
- **MCP Server**: Integrates directly with LM Studio as a tool provider

## Quick Start

### Prerequisites

- Python 3.10+
- LM Studio running locally with:
  - A chat model loaded (e.g. Qwen, Llama, Mistral)
  - An embedding model loaded (e.g. `nomic-embed-text-v1.5`)

### Install

```bash
pip install -r requirements.txt
```

### Run

```bash
# Put your documents in knowledge/ directory (.txt, .md, or .json)
mkdir -p knowledge
cp your_docs/*.txt knowledge/

# Run the agent
python agent.py
```

### CLI Options

```bash
python agent.py                           # defaults
python agent.py --dir ./my_docs           # custom knowledge directory
python agent.py --model qwen3-7b          # specify model
python agent.py --config my_config.yaml   # custom config file
python agent.py --api-base http://host:port/v1  # remote API
python agent.py --include-assistant       # index AI responses too
```

## Configuration

Copy `config.example.yaml` to `config.yaml` and edit:

```bash
cp config.example.yaml config.yaml
```

Available options:

| Option | Default | Description |
|---|---|---|
| `api_base` | `http://127.0.0.1:1234/v1` | OpenAI-compatible API endpoint |
| `chat_model` | auto-detect | Chat model name |
| `embed_model` | `nomic-ai/nomic-embed-text-v1.5-GGUF` | Embedding model |
| `knowledge_dir` | `knowledge` | Path to knowledge base |
| `chunk_size` | `500` | Max characters per chunk |
| `chunk_overlap` | `50` | Overlap between chunks |
| `include_assistant` | `false` | Index AI responses alongside user input |
| `top_k` | `3` | Default search results |
| `max_iterations` | `10` | Max tool call loops per query |
| `system_prompt` | built-in | Custom system prompt (overrides default) |

CLI arguments override config file values.

## Knowledge Base Format

### Plain Text / Markdown

Topics separated by headers:

```
=== Topic Name ===
1 First message
2 Second message

=== Another Topic ===
1 Some content
```

### JSON

Supports two formats, auto-detected:

- **Chatbox AI export** (`chatbox-exported-data-*.json`)
- **LM Studio conversations** (`.conversation.json`)

Place JSON files directly in the knowledge directory. No preprocessing needed.

## Chat Commands

| Command | Description |
|---|---|
| `/rag <dir>` | Load knowledge base from directory |
| `/clear` | Clear conversation history |
| `/model` | Re-detect available model |
| `/quit` | Exit |

## MCP Server (LM Studio Integration)

Use as an MCP tool provider inside LM Studio — no separate agent window needed. Supports hybrid search with RRF fusion and session-level deduplication.

### Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Put your documents in `knowledge/` (supports `.txt`, `.md`, `.json`)

3. Add to `~/.lmstudio/mcp.json`:
   ```json
   {
     "mcpServers": {
       "local-knowledge-base": {
         "command": "python",
         "args": ["D:/path/to/local-ai-agent/mcp_server.py"]
       }
     }
   }
   ```

4. Restart LM Studio. The model now has access to `search_history` tool.

### How It Works in LM Studio

- The model sees `search_history` as an available tool
- When answering questions, it calls the tool to search your knowledge base
- Results are injected into the conversation as tool results
- Works with any model that supports tool calling

### Standalone MCP Test

```bash
python mcp_server.py
```

### MCP Tools

The server exposes these tools to LM Studio:

| Tool | Description |
|---|---|
| `search_history` | Search local knowledge base (hybrid BM25 + semantic, RRF fusion) |
| `web_search` | Search the web via Tavily API |
| `clear_history` | Clear search cache for new conversation topic |

## Extract Messages

Unified script to extract messages from LM Studio and Chatbox AI conversations:

```bash
python tools/extract_messages.py
```

Auto-scans both directories, outputs to `knowledge/extracted_messages.txt`. Configure at the top of the script:

| Parameter | Default | Description |
|---|---|---|
| `INCLUDE_ASSISTANT` | `True` | Extract AI responses too |
| `MAX_LEN` | `500` | Max characters per message |
| `MAX_MSGS` | `0` | Max messages per session (0 = unlimited) |

## How It Works

1. **Load**: Documents are split by `=== topic ===` headers, then chunked with overlap
2. **Embed**: Each chunk is embedded via the embedding model and normalized
3. **Search**: On each query, both keyword and semantic search run, results merged
4. **Agent**: The LLM decides when to search, reads results, and generates an answer

```
User Query
    |
    v
LLM (decides to search)
    |
    v
search_docs(query)
    |
    +-- Keyword Search (substring matching, Chinese n-grams)
    +-- Semantic Search (cosine similarity on embeddings)
    |
    v
Merged & Deduplicated Results
    |
    v
LLM (generates answer with evidence)
```

## License

MIT
