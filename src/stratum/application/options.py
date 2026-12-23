"""Shared application-layer options, defaults, and validation for all Stratum hosts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from stratum.agent.context_policy import (
    ContextPolicy,
    async_compaction,
    compaction_only,
    session_async_compaction,
)
from stratum.agent.types import ToolExecutionMode
from stratum.ai.retry import RetryConfig
from stratum.ai.types import ThinkingLevel
from stratum.text_search import CapabilityMetadata
from stratum.workflow import DEFAULT_MAX_NODES

MCPLoadingMode = Literal["static", "deferred"]
SandboxMode = Literal["local", "docker", "auto"]
CompactionPolicyName = Literal["sync", "request", "session"]
MemoryMode = Literal["off", "rules", "semantic"]

DEFAULT_MAX_RETRIES = 2
DEFAULT_MCP_LOADING: MCPLoadingMode = "static"
BUILTIN_RAG_SERVER_NAME = "rag"
BUILTIN_RAG_READ_ONLY_TOOLS: frozenset[str] = frozenset({"docs_list", "docs_search", "docs_read"})
BUILTIN_RAG_READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    f"mcp__{BUILTIN_RAG_SERVER_NAME}__{name}" for name in BUILTIN_RAG_READ_ONLY_TOOLS
)

_RAG_WEAK_TERMS = frozenset(
    ["list", "search", "read", "open", "file", "files", "find", "query", "get", "show", "搜索", "读取", "查找", "查询", "列出", "打开", "文件", "查看", "显示"]
)

BUILTIN_RAG_CAPABILITY_METADATA: dict[str, CapabilityMetadata] = {
    "mcp__rag__docs_list": CapabilityMetadata(
        name="mcp__rag__docs_list",
        weak_terms=_RAG_WEAK_TERMS,
        description="List all indexed technical manuals and their chunk counts.",
        aliases=("docs_list", "list_docs", "文档列表", "文档目录", "文件列表", "catalog", "inventory"),
        keywords=(
            "rag", "docs", "manuals", "knowledge", "indexed", "documents", "files", "sources",
            "available", "collection", "references", "titles", "counts", "enumerate", "browse",
            "library", "publications", "specs", "inventory", "catalogue", "books", "names",
            "书名", "清单", "索引", "目录", "书目",
            "知识库", "文档", "手册", "列表", "收录", "资料", "列出", "统计", "数量", "分块数", "来源", "查阅", "上传",
        ),
        examples=(
            "list indexed manuals", "available reference files", "browse imported guides and PDFs",
            "count chunks per document", "reference material on file", "查看知识库有哪些文档", "已导入的资料列表",
        ),
    ),
    "mcp__rag__docs_search": CapabilityMetadata(
        name="mcp__rag__docs_search",
        weak_terms=_RAG_WEAK_TERMS,
        description="Search indexed technical manuals and datasheets using hybrid BM25 and optional vector RRF.",
        aliases=("docs_search", "search_docs", "搜索文档", "查手册", "look up", "lookup", "find passages"),
        keywords=(
            "rag", "docs", "search", "bm25", "datasheet", "manual", "query", "find", "locate",
            "mentions", "documented", "matching", "relevant", "where", "knowledge base",
            "chapter", "snippet", "scan", "discuss", "documentation", "guide", "explains",
            "知识库", "搜索", "文档", "检索", "查找", "查一查", "手册", "提到", "相关", "说明", "定位", "定义",
            "查证", "章节", "找下", "哪一", "检索词", "描述", "第几", "哪节",
        ),
        examples=(
            "search datasheet for register", "look up parameters", "find relevant chapters",
            "搜索技术手册中的错误码", "查一下数据表中的参数", "查询接口说明",
            "查找包含关键词的段落", "检索相关片段",
        ),
    ),
    "mcp__rag__docs_read": CapabilityMetadata(
        name="mcp__rag__docs_read",
        weak_terms=_RAG_WEAK_TERMS,
        description="Read full content of an indexed manual chunk or PDF page.",
        aliases=("docs_read", "read_docs", "读取文档", "查看原文", "original text", "full excerpt"),
        keywords=(
            "rag", "docs", "read", "chunk", "chunk_id", "pdf", "page", "paragraph", "paragraphs",
            "original", "expand", "open", "cited", "verbatim", "excerpt", "context", "hit", "entire",
            "citation", "surrounding", "block", "whole", "quote", "neighboring", "match",
            "页", "段落", "这段", "上段", "下段",
            "知识库", "读取", "文档", "手册", "原文", "全文", "上下文", "展开", "命中", "打开", "相邻", "前后", "整页", "分块",
        ),
        examples=(
            "read manual chunk", "expand cited passage with adjacent paragraphs", "open specific page",
            "读取文档某一页完整内容", "展开命中段落的上下文", "查看指定页",
        ),
    ),
    "mcp__rag__docs_index": CapabilityMetadata(
        name="mcp__rag__docs_index",
        description="Incrementally index Markdown, text, or PDF manuals inside the workspace.",
        aliases=("docs_index", "index_docs", "索引文档"),
        keywords=("rag", "docs", "index", "ingest", "pdf", "知识库", "索引", "导入"),
        examples=("index markdown manual", "把文档加入知识库索引"),
    ),
    "mcp__rag__docs_delete": CapabilityMetadata(
        name="mcp__rag__docs_delete",
        description="Remove an indexed document and its chunks from the RAG knowledge base.",
        aliases=("docs_delete", "delete_docs", "删除索引"),
        keywords=("rag", "docs", "delete", "remove", "知识库", "删除", "移除"),
        examples=("delete document from index", "从知识库移除文档"),
    ),
}

COMPACTION_POLICIES: dict[CompactionPolicyName, ContextPolicy] = {
    "sync": compaction_only,
    "request": async_compaction,
    "session": session_async_compaction,
}


@dataclass(frozen=True, slots=True)
class RagOptions:
    """Host options for the built-in single-writer RAG MCP server."""

    enabled: bool = False
    read_only_only: bool = False
    embed_model: str | None = None
    embed_base_url: str | None = None
    embed_dim: int | None = None

    @property
    def active(self) -> bool:
        return self.enabled or bool(self.embed_model)

    @property
    def server_key(self) -> tuple[str | None, str | None, int | None]:
        return (self.embed_model, self.embed_base_url, self.embed_dim)


@dataclass(frozen=True, slots=True)
class WorkflowOptions:
    """Host options for draft workflow planning and bounded execution."""

    enabled: bool = False
    max_nodes: int = DEFAULT_MAX_NODES
    concurrency: int = 3

    def __post_init__(self) -> None:
        if self.max_nodes < 1:
            raise ValueError("workflow max_nodes must be >= 1.")
        if self.concurrency < 1:
            raise ValueError("workflow concurrency must be >= 1.")


@dataclass(frozen=True, slots=True)
class AgentOptions:
    """Canonical host-independent options for assembling a coding AgentSession."""

    thinking_level: ThinkingLevel = "off"
    compaction_policy: CompactionPolicyName = "sync"
    max_context_tokens: int | None = None
    max_turns: int | None = None
    tool_execution_mode: ToolExecutionMode = "sequential"
    sandbox_mode: SandboxMode = "local"
    docker_image: str = "python:3.12-slim"
    sandbox_network: bool = False
    plan_mode: bool = False
    inject_repo_map: bool = False
    enable_diagnostics: bool = True
    enable_session_recall: bool = True
    enable_multi_agent: bool = True
    skills_enabled: bool = True
    memory_mode: MemoryMode = "off"
    memory_batch_size: int = 6
    rag: RagOptions = field(default_factory=RagOptions)
    load_external_mcp: bool = True
    mcp_loading: MCPLoadingMode = DEFAULT_MCP_LOADING
    mcp_pin: frozenset[str] = field(default_factory=frozenset)
    max_retries: int | None = DEFAULT_MAX_RETRIES
    workflow: WorkflowOptions = field(default_factory=WorkflowOptions)
    target_ratio: float = 0.35
    guard_window: bool = True

    def __post_init__(self) -> None:
        if self.mcp_pin and self.mcp_loading != "deferred":
            raise ValueError("Use mcp_loading='deferred' with mcp_pin.")
        if self.max_retries is not None and self.max_retries < 0:
            raise ValueError("max_retries must be >= 0 or None.")
        if self.memory_batch_size < 1:
            raise ValueError("memory_batch_size must be >= 1.")
        if self.max_turns is not None and self.max_turns < 1:
            raise ValueError("max_turns must be >= 1.")
        if self.max_context_tokens is not None and self.max_context_tokens < 1:
            raise ValueError("max_context_tokens must be >= 1.")

    def build_retry_config(self) -> RetryConfig | None:
        if self.max_retries is None:
            return None
        return RetryConfig(max_retries=self.max_retries)
