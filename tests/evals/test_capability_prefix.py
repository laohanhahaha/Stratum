from evals.capability_prefix import compare


async def test_discovery_changes_the_tail_only_and_counts_search_turns() -> None:
    results = {row["mode"]: row for row in await compare(4)}
    assert results["dynamic_top1"]["prefix_changes"] == 1
    assert all(row["prefix_changes"] == 0 for name, row in results.items() if name != "dynamic_top1")
    assert results["gateway"]["initial_tools_bytes"] < results["static"]["initial_tools_bytes"]
    assert results["native"]["initial_tools_bytes"] < results["hybrid"]["initial_tools_bytes"] < results["static_responses"]["initial_tools_bytes"]
    assert [results[name]["requests"] for name in ("static", "hybrid", "native")] == [4, 5, 6]
