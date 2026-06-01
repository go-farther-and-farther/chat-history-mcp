# Chat History MCP

[English](README.md) | 中文

基于 MCP 的本地知识库搜索，为 [LM Studio](https://lmstudio.ai/) 提供混合检索能力。将你的聊天记录变成可搜索的知识库，支持 BM25 + 语义混合搜索。

## 功能特性

- **MCP 服务** — 直接作为工具集成 LM Studio，无需额外配置
- **混合搜索** — BM25 关键词 + 语义向量，通过 RRF (倒数排名融合) 合并结果
- **自动提取** — 启动时自动从 LM Studio 和 Chatbox AI 提取对话
- **会话去重** — 跨查询追踪已返回结果，避免重复
- **多格式支持** — `.txt`、`.md`、`.json`（Chatbox / LM Studio 导出格式）

## 快速开始

### 前置要求

- Python 3.10+
- LM Studio 并加载一个聊天模型

### 安装

```bash
git clone https://github.com/go-farther-and-farther/chat-history-mcp.git
cd chat-history-mcp
pip install -r requirements.txt
```

### 配置

```bash
cp config.example.yaml config.yaml
```

按需编辑 `config.yaml`（默认配置适用于大多数场景）。

### 连接 LM Studio

在 `~/.lmstudio/mcp.json` 中添加：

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

重启 LM Studio，模型即可使用知识库工具。

### 添加知识

把文件放到 `knowledge/` 目录：

| 来源 | 方式 |
|---|---|
| LM Studio 对话 | MCP 启动时自动提取 |
| Chatbox AI 导出 | 将 `chatbox-exported-data-*.json` 放入 `knowledge/chatbox/` |
| 手动文档 | 任意 `.txt` 或 `.md` 文件，使用 `=== topic ===` 标题分隔 |

## MCP 工具

| 工具 | 说明 |
|---|---|
| `search_history` | 搜索本地知识库（BM25 + 语义混合搜索，RRF 融合） |
| `web_search` | 通过 Tavily API 搜索网络（需要 API key） |
| `clear_history` | 清除搜索缓存，开始新话题 |

## 配置项

编辑 `config.yaml`：

| 选项 | 默认值 | 说明 |
|---|---|---|
| `api_base` | `http://127.0.0.1:1234/v1` | OpenAI 兼容 API 地址 |
| `chat_model` | 自动检测 | 聊天模型名称 |
| `embed_model` | `text-embedding-bge-small-zh-v1.5` | 嵌入模型 |
| `knowledge_dir` | `knowledge` | 知识库路径 |
| `chunk_size` | `500` | 每个分块最大字符数 |
| `chunk_overlap` | `50` | 分块重叠字符数 |
| `include_assistant` | `false` | 是否索引 AI 回复 |
| `top_k` | `3` | 默认返回结果数 |
| `max_iterations` | `3` | 每次查询最大工具调用轮数 |
| `auto_extract` | `true` | MCP 启动时自动提取对话 |
| `tavily_api_key` | `""` | Tavily API key（网络搜索） |

## 工作原理

```
MCP 启动
    |
    v
自动提取 (LM Studio + Chatbox 对话 → knowledge/*.txt)
    |
    v
加载索引 (分块 → 嵌入 → 缓存)
    |
    v
搜索查询
    |
    +-- BM25 关键词搜索 (jieba 分词)
    +-- 语义搜索 (余弦相似度)
    |
    v
RRF 融合 (k=5) → 去重 → 返回结果
```

详细技术文档见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 独立 Agent

也可以不依赖 LM Studio，直接在命令行运行：

```bash
python agent.py
python agent.py --model qwen3-7b --dir ./my_docs
```

聊天命令：`/rag <dir>`、`/clear`、`/model`、`/quit`

## 开源协议

MIT
