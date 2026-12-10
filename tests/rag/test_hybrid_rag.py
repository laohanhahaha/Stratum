"""Tests for technical-manual hybrid Agentic RAG (structure chunking, FTS5 BM25, RRF vector fusion, PDF)."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from stratum.mcp import MCPManager, MCPServerConfig
from stratum.rag import KnowledgeStore, OpenAICompatEmbedder, RagMCPServer, chunk_markdown


def _make_minimal_pdf(text: str) -> bytes:
    """Create a minimal standards-compliant single-page PDF containing searchable text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 50 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


def test_markdown_chunker_preserves_breadcrumbs_and_tables() -> None:
    doc = """# STM32F4 Reference Manual

## Chapter 12: ADC

### 12.13.3 ADC_CR2 (Offset: 0x08)

Control register for DMA circular mode.

| Bits | Name | Description |
| --- | --- | --- |
| 9 | DDS | DMA disable selection |
| 8 | DMA | Direct memory access mode |
| 1 | CONT | Continuous conversion |
| 0 | ADON | A/D Converter ON/OFF |
"""
    chunks = chunk_markdown(doc, "stm32f4_rm.md", max_chars=800)
    adc_chunks = [c for c in chunks if "ADC_CR2" in c.heading_path]
    assert len(adc_chunks) == 1
    assert adc_chunks[0].heading_path == "stm32f4_rm.md > STM32F4 Reference Manual > Chapter 12: ADC > 12.13.3 ADC_CR2 (Offset: 0x08)"
    assert "| 8 | DMA |" in adc_chunks[0].content
    assert "| 0 | ADON |" in adc_chunks[0].content


def test_fts5_exact_register_match_and_incremental_indexing(tmp_path: Path) -> None:
    docs_dir = tmp_path / "manuals"
    docs_dir.mkdir()
    manual = docs_dir / "timers.md"
    manual.write_text(
        "# Timers\n\n## TIM1_CR1\nAdvanced control timer at 0x40010000.\n\n"
        "## TIM2_CR1\nGeneral purpose 32-bit timer at 0x40000000 with DIR bit 4.\n",
        encoding="utf-8",
    )

    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    try:
        stats1 = store.index_path(docs_dir, root=tmp_path)
        assert stats1.indexed_files == 1
        assert stats1.skipped_unchanged == 0

        # Second index skips unchanged file via sha256
        stats2 = store.index_path(docs_dir, root=tmp_path)
        assert stats2.indexed_files == 0
        assert stats2.skipped_unchanged == 1

        # Exact register search must rank TIM2_CR1 first without confusing TIM1_CR1
        hits = store.search("TIM2_CR1 0x40000000", top_k=3)
        assert hits
        assert "TIM2_CR1" in hits[0].heading_path
        assert hits[0].bm25_rank == 1
    finally:
        store.close()


class _FakeSemanticEmbedder:
    """Tiny deterministic embedder distinguishing 'sleep/power' semantics from 'dma/adc'."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            power_score = 1.0 if any(k in low for k in ("sleep", "wakeup", "stop mode", "low power")) else 0.05
            dma_score = 1.0 if any(k in low for k in ("dma", "adc", "circular")) else 0.05
            out.append([power_score, dma_score])
        return out


@pytest.mark.asyncio
async def test_hybrid_rrf_and_standalone_rag_mcp_server_over_stdio(tmp_path: Path) -> None:
    docs_dir = tmp_path / "datasheets"
    docs_dir.mkdir()
    (docs_dir / "power.md").write_text(
        "# Power Management\n\n## PWR_CR\nEnter STOP mode to minimize current draw; exit via EXTI line.\n",
        encoding="utf-8",
    )
    pdf_path = docs_dir / "adc_spec.pdf"
    pdf_path.write_bytes(_make_minimal_pdf("12.13.3 ADC_CR2 Offset 0x08 enables DMA circular mode"))

    # 1. Verify hybrid vector+BM25 RRF directly on RagMCPServer
    inproc = RagMCPServer(tmp_path, db_path=tmp_path / "inproc.sqlite", embedder=_FakeSemanticEmbedder())
    try:
        idx_resp = inproc.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "docs_index", "arguments": {"path": "datasheets"}}}
        )
        assert idx_resp is not None and not idx_resp["result"]["isError"]
        assert idx_resp["result"]["structuredContent"]["indexed_files"] == 2

        sem_hits = inproc.store.search("low power sleep wakeup", top_k=2)
        assert any("power.md" in h.doc_path and h.vector_rank == 1 for h in sem_hits)
    finally:
        inproc.close()

    # 2. Verify full out-of-process stdio JSON-RPC 2.0 MCP Server lifecycle (index -> search -> read -> delete)
    mgr = MCPManager(tmp_path)
    try:
        conn = await mgr.connect(
            MCPServerConfig(
                name="rag",
                transport="stdio",
                command=sys.executable,
                args=("-m", "stratum.rag.mcp_server", "--cwd", str(tmp_path)),
            )
        )
        assert conn.client.server_info.get("name") == "stratum-rag-mcp"
        assert {"docs_index", "docs_list", "docs_search", "docs_read", "docs_delete"}.issubset(
            {t.name for t in conn.tools}
        )

        idx = await mgr.call_tool("rag", "docs_index", {"path": "datasheets"})
        assert not idx["is_error"]
        assert idx["structured_content"]["indexed_files"] == 2

        search = await mgr.call_tool("rag", "docs_search", {"query": "ADC_CR2 DMA"})
        assert not search["is_error"]
        assert "adc_spec.pdf" in search["text"]
        assert "p.1" in search["text"]
        hits = search["structured_content"]["hits"]
        assert len(hits) >= 1 and hits[0]["page"] == 1

        page_res = await mgr.call_tool("rag", "docs_read", {"doc_path": "adc_spec.pdf", "page": 1})
        assert not page_res["is_error"]
        assert "DMA circular mode" in page_res["text"]

        deleted = await mgr.call_tool("rag", "docs_delete", {"doc_path": "datasheets/power.md"})
        assert not deleted["is_error"]
        assert deleted["structured_content"]["deleted"] is True
        remaining = {d["path"] for d in deleted["structured_content"]["documents"]}
        assert "datasheets/power.md" not in remaining
    finally:
        await mgr.close_all()


def test_cjk_bigram_fts5_retrieves_chinese_manual_and_exact_registers(tmp_path: Path) -> None:
    docs_dir = tmp_path / "cn_docs"
    docs_dir.mkdir()
    (docs_dir / "stm32_cn.md").write_text(
        "# STM32 中文参考手册\n\n"
        "## 电源控制 PWR_CR\n进入停止模式实现低功耗唤醒, 通过 EXTI 中断线退出睡眠.\n\n"
        "## 定时器 TIM2_CR1\n通用定时器配置DMA循环模式, 基地址 0x40000000.\n",
        encoding="utf-8",
    )

    store = KnowledgeStore(tmp_path / "cn.sqlite")
    try:
        store.index_path(docs_dir, root=tmp_path)

        # Unspaced Chinese natural query must recall PWR_CR section via CJK bigrams
        cn_hits = store.search("低功耗唤醒", top_k=2)
        assert cn_hits
        assert "PWR_CR" in cn_hits[0].heading_path
        # Returned snippet preserves clean original Chinese text (not bigram-spaced)
        assert "低功耗唤醒" in cn_hits[0].snippet

        # Mixed Chinese + exact register identifier query recalls TIM2_CR1
        mix_hits = store.search("TIM2_CR1 DMA循环模式", top_k=2)
        assert mix_hits
        assert "TIM2_CR1" in mix_hits[0].heading_path
    finally:
        store.close()


def test_openai_compat_embedder_batches_and_fuses_with_rrf(tmp_path: Path) -> None:
    captured_payloads: list[dict[str, object]] = []

    def _mock_embed(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        inputs = body["input"]
        data = []
        for idx, text in enumerate(inputs):
            low = text.lower()
            vec = [1.0, 0.0] if ("sleep" in low or "低功耗" in low) else [0.0, 1.0]
            data.append({"index": idx, "embedding": vec})
        return httpx.Response(200, json={"data": data})

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("# Power\nEnter deep sleep mode.\n", encoding="utf-8")
    (docs_dir / "b.md").write_text("# Clock\nConfigure PLL multiplier.\n", encoding="utf-8")

    with httpx.Client(transport=httpx.MockTransport(_mock_embed)) as client:
        embedder = OpenAICompatEmbedder(
            model="BAAI/bge-m3",
            api_key="test-key",
            base_url="https://api.example.com/v1",
            dimensions=512,
            batch_size=1,
            client=client,
        )
        store = KnowledgeStore(tmp_path / "vec.sqlite", embedder=embedder)
        try:
            store.index_path(docs_dir, root=tmp_path)
            # batch_size=1 over 2 chunks => 2 HTTP embedding requests during indexing
            assert len(captured_payloads) == 2
            assert captured_payloads[0]["model"] == "BAAI/bge-m3"
            assert captured_payloads[0]["dimensions"] == 512

            # Cross-lingual semantic query ("低功耗") recalls English "deep sleep" doc via vector leg
            hits = store.search("低功耗", top_k=2)
            assert hits
            assert hits[0].doc_path == "docs/a.md"
            assert hits[0].vector_rank == 1
        finally:
            store.close()

