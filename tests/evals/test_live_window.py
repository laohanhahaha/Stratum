from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from evals import live_window as audit
from stratum.ai import LLMRequest, SystemBlock, ToolSchema, UserMessage


def test_archive_integrity_is_checked_before_decoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = audit.CASES[128]
    archive = tmp_path / "tasks" / f"datacurve__{sample.slug}" / "trajectory.json.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"not the pinned public history")
    monkeypatch.setattr(audit, "CACHE", tmp_path)
    with pytest.raises(ValueError, match="digest"):
        audit.history_and_pages(sample, 128)


def test_scoring_rejects_missing_keys_non_json_and_numeric_flags() -> None:
    expected = {"key": "0012", "flag": True, "field": None}
    assert audit.score('{"key":"0012","flag":1}', expected) == {"key": True, "flag": False, "field": False}
    assert not any(audit.score("key: 0012", expected).values())
    assert all(audit.score('```json\n{"key":"0012","flag":true,"field":null}\n```', expected).values())


async def test_page_reader_rejects_arguments_and_cannot_read_past_end() -> None:
    archive = audit.Archive(["public log"])
    assert (await archive.execute({"path": "other"})).is_error
    assert archive.index == 0
    page = await archive.execute({})
    assert audit.page_key("public log") in page.content[0].text
    assert (await archive.execute({})).is_error


async def test_audit_blocks_unexpected_requests_before_forwarding() -> None:
    request = LLMRequest(
        model=audit.MAIN, system_blocks=[SystemBlock(audit.SYSTEM)], messages=[UserMessage("question")],
        tools=[ToolSchema(audit.Archive.name, audit.Archive.description, audit.Archive.parameters)],
        max_output_tokens=audit.MAIN.max_output_tokens,
    )
    adapter = audit.offline_provider(False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(500))) as client:
        provider = audit.MeasuredProvider(adapter, client)
        for invalid in (
            replace(request, tools=[ToolSchema("shell", "", {})]),
            replace(request, model=replace(audit.MAIN, base_url="https://example.invalid")),
            replace(request, max_output_tokens=audit.MAIN.max_output_tokens + 1),
            replace(request, system_blocks=[]),
            replace(request, extra_headers={"x-extra": "none"}),
        ):
            with pytest.raises(ValueError):
                provider.stream(invalid)
        assert not adapter.requests
        await provider.stream(request).result()
        with pytest.raises(ValueError, match="Missing or duplicated"):
            provider.stream(request)


@pytest.mark.parametrize("strategy", audit.STRATEGIES)
@pytest.mark.parametrize(("split", "full_pages"), [(False, False), (True, False), (False, True)])
async def test_audit_measures_one_switch_and_preserves_all_pages(
    strategy: str, split: bool, full_pages: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [UserMessage("a" * 12_000) for _ in range(33)]
    pages = [str(index) * 12_000 for index in range(audit.PAGES)]
    monkeypatch.setattr(audit, "history_and_pages", lambda *args, **kwargs: (history, pages))
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(500))) as client:
        report = await audit.run_case(128, audit.CASES[128], strategy, split, audit.offline_provider(split), client,
                                      calibrated=True, full_pages=full_pages)
    assert report["status"] == "completed" and report["pages_ok"]
    assert len(report["commits"]) == 1
    assert report["foreground_wait_ms"] >= 0
    main = [call for call in report["calls"] if call["kind"] == "main"]
    assert len(main) == 7 and main[-1]["compacted"]
    assert main[-1]["page_keys_visible"] == [True] * audit.PAGES
    if full_pages:
        assert report["previews"] == 0
    assert all(call["first_ms"] <= call["elapsed_ms"] for call in main)
    assert not any(call["estimated_input"] > report["input_limit"] for call in main)
    discarded = [event for event in report["prefetch"] if event["name"] == "discarded"]
    assert len(discarded) == int(split and strategy == "async")


async def test_audit_flags_pages_lost_at_a_large_message_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    history = [UserMessage("a" * 320_000), UserMessage("b" * 76_000)]
    pages = [str(index) * 12_000 for index in range(audit.PAGES)]
    monkeypatch.setattr(audit, "history_and_pages", lambda *args, **kwargs: (history, pages))
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(500))) as client:
        report = await audit.run_case(128, audit.CASES[128], "sync", True, audit.offline_provider(True), client)
    assert report["status"] == "error" and report["error"] == "ValueError"
    assert len(report["commits"]) == 1 and not report["pages_ok"]
