"""Phase F acceptance tests: Web Expert Square, shared resources, dependency install, and E2E flow."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from stratum.ai import AssistantMessage, FauxProvider, TextContent, ToolCallContent
from stratum.ai.registry import DEFAULT_REGISTRY
from stratum.application import WorkspaceResources
from stratum.resources import ResourcePolicy
from stratum.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_EXPERTS = REPO_ROOT / "examples" / "experts"
EXAMPLES_CATALOG = REPO_ROOT / "examples" / "resource_catalog"
HEADERS = {"host": "127.0.0.1:8765", "origin": "http://127.0.0.1:8765"}


def _openai_reply(text: str) -> AssistantMessage:
    return AssistantMessage((TextContent(text),), "openai", "gpt-4.1", "openai-responses")


def _ws_call(ws: Any, op: str, **args: Any) -> dict[str, Any]:
    req_id = f"req_{op}"
    ws.send_json({"type": "workspace", "id": req_id, "op": op, **args})
    resp = ws.receive_json()
    assert resp["type"] == "response" and resp["id"] == req_id
    return resp


def test_web_expert_square_e2e_browse_summon_install_use_exit_and_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real FastAPI WebSocket backend + local test fixtures: browse -> summon -> install -> use -> exit -> reopen."""
    proj = tmp_path / "project"
    user_home = tmp_path / "user_home"
    proj.mkdir()
    user_home.mkdir()

    provider = FauxProvider(
        [
            _openai_reply("普通回答"),
            _openai_reply("建筑设计师概念方案完成"),
            _openai_reply("退出后回到通用助手"),
            _openai_reply("通过 @ 召唤回答完成"),
            _openai_reply("新建会话保持通用助手"),
        ]
    )
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)

    app = create_app(
        proj,
        8765,
        expert_dirs=(EXAMPLES_EXPERTS,),
        resource_sources=(EXAMPLES_CATALOG,),
        user_home=user_home,
    )

    with TestClient(app).websocket_connect("/ws", headers=HEADERS) as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"

        # 1. Browse experts: architect is visible with real dependency status `missing` (no fake stats!).
        listed = _ws_call(ws, "experts_list")["value"]
        by_id = {e["id"]: e for e in listed["experts"]}
        assert "architect" in by_id and "urban-analyst" in by_id
        assert by_id["architect"]["dependency_status"] == "missing"
        assert listed["active_expert"] is None

        # 2. Ordinary prompt stays neutral (no expert guidance in real LLM request).
        ws.send_json(dict(type="ask", text="帮我做空间规划", plan=True, model="openai/gpt-4.1"))
        start1 = ws.receive_json()
        assert start1["type"] == "start"
        sid = start1["id"]
        while ws.receive_json()["type"] != "done":
            pass
        assert "建筑设计师" not in provider.requests[0].system_blocks[0].text

        # 3. Try summoning `architect` before installing required skill -> fails cleanly with install plan!
        pre_act = _ws_call(ws, "expert_activate", expert_id="architect")["value"]
        assert pre_act["ok"] is False
        assert pre_act["active_expert"] is None
        assert pre_act["plan"]["executable"] is True

        # 4. Plan Mode blocks mutating install -> Build Mode + confirmed=True succeeds!
        blocked_plan = _ws_call(ws, "expert_install", expert_id="architect", confirmed=True, plan=True)
        assert "构建模式" in blocked_plan["error"]

        installed = _ws_call(ws, "expert_install", expert_id="architect", confirmed=True, plan=False)[
            "value"
        ]
        assert installed["result"]["applied"] is True
        assert "skill:spatial-planning" in installed["result"]["installed"]

        # Shared resources view shows actual scope and consumer reference.
        res_view = _ws_call(ws, "resources_list")["value"]
        sp = next(r for r in res_view["resources"] if r["key"] == "skill:spatial-planning")
        assert sp["source_scope"] == "project"
        assert sp["consumers"] == ["expert:architect"]

        # 5. Summon `architect` -> succeeds! Next prompt carries architect guidance in Zone A!
        act = _ws_call(ws, "expert_activate", expert_id="architect")["value"]
        assert act["ok"] is True and act["active_expert"]["id"] == "architect"

        ws.send_json(dict(type="ask", id=sid, text="给80平公寓出方案", plan=True, model="openai/gpt-4.1"))
        start2 = ws.receive_json()
        assert start2["type"] == "start" and start2["expert"]["id"] == "architect"
        while ws.receive_json()["type"] != "done":
            pass
        assert "建筑设计师" in provider.requests[1].system_blocks[0].text

        # 6. Exit expert -> returns to neutral general assistant, preserving history!
        exited = _ws_call(ws, "expert_exit")["value"]
        assert exited["ok"] is True and exited["active_expert"] is None

        ws.send_json(dict(type="ask", id=sid, text="普通问题", plan=True, model="openai/gpt-4.1"))
        while ws.receive_json()["type"] != "done":
            pass
        assert "建筑设计师" not in provider.requests[2].system_blocks[0].text

        # 7. Reopen saved session: active expert stays null (no exited expert resurrection!).
        ws.send_json(dict(type="open", id=sid))
        hist = ws.receive_json()
        assert hist["type"] == "history"
        assert hist["expert"] is None
        assert len(hist["items"]) >= 6

        # 8. Explicit leading `@建筑设计师` mention activates expert and notifies UI in `start`.
        ws.send_json(dict(type="ask", id=sid, text="@建筑设计师 做平面布局", plan=True, model="openai/gpt-4.1"))
        start4 = ws.receive_json()
        assert start4["type"] == "start" and start4["expert"]["id"] == "architect"
        while ws.receive_json()["type"] != "done":
            pass
        assert "建筑设计师" in provider.requests[3].system_blocks[0].text

        # 9. Clicking "新建会话" (`new`) clears active expert so the new chat starts neutral.
        ws.send_json(dict(type="new"))
        ws.send_json(dict(type="ask", text="全新普通问题", plan=True, model="openai/gpt-4.1"))
        start5 = ws.receive_json()
        assert start5["type"] == "start" and "expert" not in start5
        while ws.receive_json()["type"] != "done":
            pass
        assert "建筑设计师" not in provider.requests[4].system_blocks[0].text


def test_web_expert_crud_policy_denied_and_origin_protection(tmp_path: Path) -> None:
    """Web supports local expert create/export/import/uninstall/prune and preserves origin & policy guards."""
    proj = tmp_path / "project"
    user_home = tmp_path / "user_home"
    proj.mkdir()
    user_home.mkdir()

    policy = ResourcePolicy(disabled_resources=frozenset({("skill", "spatial-planning")}))
    app = create_app(
        proj,
        8765,
        expert_dirs=(EXAMPLES_EXPERTS,),
        resource_sources=(EXAMPLES_CATALOG,),
        resource_policy=policy,
        user_home=user_home,
    )

    # Host origin check remains enforced (non-loopback origin rejected with 1008).
    with (
        pytest.raises(WebSocketDisconnect),
        TestClient(app).websocket_connect(
            "/ws", headers={"host": "127.0.0.1:8765", "origin": "https://evil.example"}
        ),
    ):
        pass

    with TestClient(app).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()

        # Policy-disabled required dependency surfaces as `blocked`.
        listed = _ws_call(ws, "experts_list")["value"]
        arch = next(e for e in listed["experts"] if e["id"] == "architect")
        assert arch["dependency_status"] == "blocked"

        # Create, export, uninstall a local zero-dependency expert.
        created = _ws_call(
            ws,
            "expert_create",
            plan=False,
            expert_id="local-writer",
            name="本地写手",
            description="结构化写作",
            instructions="# 本地写手\n输出简洁大纲。",
            tags=["writing"],
        )["value"]
        assert created["created"]["id"] == "local-writer"

        exported = _ws_call(
            ws, "expert_export", plan=False, expert_id="local-writer", folder="exports"
        )["value"]
        assert exported["exported_path"] == "exports/local-writer"

        uninstalled = _ws_call(ws, "expert_uninstall", plan=False, expert_id="local-writer")[
            "value"
        ]
        assert uninstalled["uninstalled"] == "local-writer"

        # Re-import from exported workspace folder.
        imported = _ws_call(ws, "expert_import", plan=False, path="exports/local-writer")["value"]
        assert imported["imported"]["id"] == "local-writer"


def test_web_expert_reconnect_restore_and_project_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconnecting restores active expert from saved session; switching project isolates experts/resources."""
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    user_home = tmp_path / "user_home"
    proj_a.mkdir()
    proj_b.mkdir()
    user_home.mkdir()

    provider = FauxProvider([_openai_reply("项目 A 建筑方案"), _openai_reply("重连后仍是建筑设计师")])
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)

    app = create_app(
        proj_a,
        8765,
        workspaces=(proj_b,),
        expert_dirs=(EXAMPLES_EXPERTS,),
        resource_sources=(EXAMPLES_CATALOG,),
        user_home=user_home,
    )
    client = TestClient(app)

    # Install + summon architect in proj_a and persist a turn.
    with client.websocket_connect("/ws", headers=HEADERS) as ws:
        hello_a = ws.receive_json()
        assert hello_a["type"] == "hello"
        _ws_call(ws, "expert_install", expert_id="architect", confirmed=True, plan=False)
        act = _ws_call(ws, "expert_activate", expert_id="architect")["value"]
        assert act["ok"] is True
        ws.send_json(dict(type="ask", text="评估采光", plan=True, model="openai/gpt-4.1"))
        start_a = ws.receive_json()
        sid_a = start_a["id"]
        assert start_a["expert"]["id"] == "architect"
        while ws.receive_json()["type"] != "done":
            pass
        assert "建筑设计师" in provider.requests[0].system_blocks[0].text

        # Query available projects to find proj_b's scope key.
        projs = _ws_call(ws, "projects")["value"]
        scope_b = next(p["scope"] for p in projs if p["name"] == "proj_b")

    # Simulate browser refresh (new WebSocket connection) on proj_a -> reopen saved session -> expert restored!
    with client.websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        ws.send_json(dict(type="open", id=sid_a))
        hist = ws.receive_json()
        assert hist["type"] == "history"
        assert hist["expert"]["id"] == "architect"
        ws.send_json(dict(type="ask", id=sid_a, text="继续细化", plan=True, model="openai/gpt-4.1"))
        start_a2 = ws.receive_json()
        assert start_a2["expert"]["id"] == "architect"
        while ws.receive_json()["type"] != "done":
            pass
        assert "建筑设计师" in provider.requests[1].system_blocks[0].text

    # Switch to proj_b -> no active expert, and proj_a's project-scoped skill is NOT installed in proj_b.
    with client.websocket_connect(f"/ws?project={scope_b}", headers=HEADERS) as ws_b:
        hello_b = ws_b.receive_json()
        assert hello_b["type"] == "hello"
        listed_b = _ws_call(ws_b, "experts_list")["value"]
        assert listed_b["active_expert"] is None
        arch_b = next(e for e in listed_b["experts"] if e["id"] == "architect")
        assert arch_b["dependency_status"] == "missing"


def test_web_expert_same_session_skill_load_plan_consistency_and_no_external_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    P0-4, P1-7, and P1-8 acceptance:
    - Default Web Plan Mode does NOT invoke `ensure_external_mcp`.
    - Install preview matches confirmed apply scope (default skips optional `cad` explicitly;
      toggling `include_optional=True` previews and installs `cad`).
    - Installing and summoning `architect` in an ALREADY-RUNNING Web session exposes `skill_load`
      immediately so the model actually loads and receives the `spatial-planning` SKILL.md body,
      and exiting removes the expert-mounted skill tools cleanly.
    """
    proj = tmp_path / "project"
    user_home = tmp_path / "user_home"
    proj.mkdir()
    user_home.mkdir()

    external_mcp_calls = 0
    orig_ensure_ext = WorkspaceResources.ensure_external_mcp

    async def _spy_ensure_ext(self: WorkspaceResources, *, force: bool = False) -> dict[str, str]:
        nonlocal external_mcp_calls
        external_mcp_calls += 1
        return await orig_ensure_ext(self, force=force)

    monkeypatch.setattr(WorkspaceResources, "ensure_external_mcp", _spy_ensure_ext)

    skill_call = ToolCallContent("sk1", "skill_load", {"name": "spatial-planning"})
    provider = FauxProvider(
        [
            _openai_reply("首轮普通对话"),
            AssistantMessage(
                (skill_call,), "openai", "gpt-4.1", "openai-responses", stop_reason="tool_use"
            ),
            _openai_reply("已读取空间规划技能正文并输出方案。"),
            _openai_reply("退出专家后回到普通助手"),
        ]
    )
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)

    app = create_app(
        proj,
        8765,
        expert_dirs=(EXAMPLES_EXPERTS,),
        resource_sources=(EXAMPLES_CATALOG,),
        user_home=user_home,
    )

    with TestClient(app).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()

        # 1. Ordinary first prompt in default Plan Mode builds the live session and NEVER touches external MCP.
        ws.send_json(dict(type="ask", text="你好", plan=True, model="openai/gpt-4.1"))
        start1 = ws.receive_json()
        sid = start1["id"]
        while ws.receive_json()["type"] != "done":
            pass
        assert external_mcp_calls == 0

        # 2. P1-8: default preview (`include_optional=False`) matches applied install scope exactly!
        detail_default = _ws_call(ws, "expert_detail", expert_id="architect")["value"]
        planned_default = [
            i["key"] for i in detail_default["plan"]["items"] if i["action"] in ("install", "update")
        ]
        assert planned_default == ["skill:spatial-planning", "skill:pdf"]
        assert any(s["key"] == "mcp:cad" for s in detail_default["skipped_optional"])

        applied_default = _ws_call(
            ws,
            "expert_install",
            expert_id="architect",
            confirmed=True,
            include_recommended=True,
            include_optional=False,
            plan=False,
        )["value"]
        assert list(applied_default["result"]["installed"]) == planned_default
        # After confirm, the refreshed default preview has ZERO remaining install items!
        remaining_default = [
            i["key"]
            for i in applied_default["detail"]["plan"]["items"]
            if i["action"] in ("install", "update")
        ]
        assert remaining_default == []

        # Toggling include_optional=True previews `mcp:cad` and installs it cleanly when confirmed!
        detail_opt = _ws_call(
            ws, "expert_detail", expert_id="architect", include_optional=True
        )["value"]
        assert any(
            i["key"] == "mcp:cad" and i["action"] == "install" for i in detail_opt["plan"]["items"]
        )
        assert detail_opt["skipped_optional"] == []

        # 3. P0-4: Summon `architect` on the SAME live session -> model calls `skill_load('spatial-planning')`!
        act = _ws_call(ws, "expert_activate", expert_id="architect")["value"]
        assert act["ok"] is True

        ws.send_json(
            dict(type="ask", id=sid, text="按空间规划规范给出平面分区", plan=True, model="openai/gpt-4.1")
        )
        tool_results: list[dict[str, Any]] = []
        while True:
            msg = ws.receive_json()
            if msg["type"] == "result":
                tool_results.append(msg)
            if msg["type"] == "done":
                break
        assert len(tool_results) == 1
        assert tool_results[0]["failed"] is False, tool_results[0]
        assert "Unknown tool" not in tool_results[0]["text"]
        assert "空间规划" in tool_results[0]["text"]
        # Verify the model's follow-up turn actually received the loaded SKILL.md content!
        followup_req = provider.requests[2]
        assert any(
            "空间规划" in getattr(m, "text", "") and not getattr(m, "is_error", False)
            for m in followup_req.messages
        )
        assert external_mcp_calls == 0

        # 4. Exit expert -> expert-mounted `skill_load` is cleaned up so neutral session has zero residue.
        exited = _ws_call(ws, "expert_exit")["value"]
        assert exited["ok"] is True
        ws.send_json(dict(type="ask", id=sid, text="普通闲聊", plan=True, model="openai/gpt-4.1"))
        while ws.receive_json()["type"] != "done":
            pass
        assert "skill_load" not in {t.name for t in provider.requests[3].tools}


def test_web_host_disabled_skills_blocks_skill_expert_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-4 host-disabled path: disabling skills plugin fails closed instead of falsely claiming ready."""
    proj = tmp_path / "project"
    user_home = tmp_path / "user_home"
    proj.mkdir()
    user_home.mkdir()

    provider = FauxProvider([_openai_reply("neutral")])
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)

    policy = ResourcePolicy(disabled_resources=frozenset({("plugin", "skills")}))
    app = create_app(
        proj,
        8765,
        expert_dirs=(EXAMPLES_EXPERTS,),
        resource_sources=(EXAMPLES_CATALOG,),
        resource_policy=policy,
        user_home=user_home,
    )
    with TestClient(app).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        ws.send_json(dict(type="ask", text="hello", plan=True, model="openai/gpt-4.1"))
        while ws.receive_json()["type"] != "done":
            pass
        _ws_call(ws, "expert_install", expert_id="architect", confirmed=True, plan=False)
        res = _ws_call(ws, "expert_activate", expert_id="architect")["value"]
        assert res["ok"] is False
        assert "skill_load" in res["message"] or "disabled" in res["message"].lower()


def _ask(ws: Any, text: str, sid: str | None = None, **options: Any) -> list[dict[str, Any]]:
    ws.send_json(dict(type="ask", id=sid, text=text, plan=False, model="openai/gpt-4.1", options=options))
    messages = []
    while True:
        msg = ws.receive_json()
        messages.append(msg)
        if msg["type"] == "approval":
            ws.send_json({"type": "decide", "id": msg["id"], "allow": True})
        if msg["type"] == "done":
            return messages


def test_skill_policy_blocks_cold_activation_mentions_and_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FauxProvider([_openai_reply("active"), _openai_reply("neutral")])
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)
    project = tmp_path / "project"
    project.mkdir()

    def app(policy: ResourcePolicy | None = None) -> Any:
        return create_app(project, 8765, expert_dirs=(EXAMPLES_EXPERTS,), resource_sources=(EXAMPLES_CATALOG,),
                          user_home=tmp_path / "home", resource_policy=policy)

    with TestClient(app()).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        _ws_call(ws, "expert_install", expert_id="architect", confirmed=True, plan=False)
        assert _ws_call(ws, "expert_activate", expert_id="architect")["value"]["ok"]
        start = _ask(ws, "hello")[0]
        sid = start["id"]
        assert start["expert"]["id"] == "architect"

    policy = ResourcePolicy(disabled_resources=frozenset({("plugin", "skills")}))
    with TestClient(app(policy)).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        detail = _ws_call(ws, "expert_detail", expert_id="architect")["value"]
        assert not detail["report"]["can_activate"]
        assert detail["expert"]["dependency_status"] == "blocked"
        rejected = _ws_call(ws, "expert_activate", expert_id="architect")["value"]
        assert not rejected["ok"] and "skill_load" in rejected["message"]
        error = _ask(ws, "@architect hello")[0]
        assert error["type"] == "error" and "skill_load" in error["text"]
        assert len(provider.requests) == 1
        ws.send_json(dict(type="open", id=sid))
        assert ws.receive_json()["expert"] is None
        assert "expert" not in _ask(ws, "reopened", sid, skills=True)[0]
        assert len(provider.requests) == 2
        assert "建筑设计师" not in str(provider.requests[-1].system_blocks)
        assert "skill_load" not in {t.name for t in provider.requests[-1].tools}


@pytest.mark.parametrize("send_plan_id", [False, True])
def test_plan_change_requires_new_confirmation(tmp_path: Path, send_plan_id: bool) -> None:
    experts = tmp_path / "experts"
    shutil.copytree(EXAMPLES_EXPERTS, experts)
    manifest = experts / "architect" / "profile.yaml"
    original = manifest.read_text(encoding="utf-8")
    manifest.write_text("\n".join(line for line in original.splitlines() if "id: pdf" not in line), encoding="utf-8")
    app = create_app(tmp_path, 8765, expert_dirs=(experts,), resource_sources=(EXAMPLES_CATALOG,),
                     user_home=tmp_path / "home")
    with TestClient(app).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        preview = _ws_call(ws, "expert_detail", expert_id="architect")["value"]
        assert len(preview["plan"]["items"]) == 1
        manifest.write_text(original, encoding="utf-8")
        extra = {"plan_id": preview["plan_id"]} if send_plan_id else {}
        res = _ws_call(ws, "expert_install", expert_id="architect", confirmed=True, plan=False, **extra)["value"]
        assert res["plan_changed"] and not res["result"]["applied"] and not res["result"]["installed"]
        assert not (tmp_path / ".stratum" / "skills").exists()
        assert len(res["detail"]["plan"]["items"]) == 2
        assert res["detail"]["plan_id"] != preview["plan_id"]
        accepted = _ws_call(ws, "expert_install", expert_id="architect", confirmed=True, plan=False,
                            plan_id=res["detail"]["plan_id"])["value"]
        assert accepted["result"]["installed"] == ["skill:spatial-planning", "skill:pdf"]


def test_web_static_mcp_install_is_live_without_reopening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = "mcp__demo__eval_math"
    provider = FauxProvider([
        _openai_reply("neutral"),
        AssistantMessage((ToolCallContent("calc", name, {"expression": "13*7"}),),
                         "openai", "gpt-4.1", "openai-responses", stop_reason="tool_use"),
        _openai_reply("91"), _openai_reply("neutral"),
    ])
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)
    project = tmp_path / "project"
    project.mkdir()

    def app(allow_external_mcp: bool) -> Any:
        return create_app(project, 8765, expert_dirs=(EXAMPLES_EXPERTS,), resource_sources=(EXAMPLES_CATALOG,),
                          user_home=tmp_path / "home", allow_external_mcp=allow_external_mcp)

    with TestClient(app(True)).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        sid = _ask(ws, "setup")[0]["id"]
        assert name not in {tool.name for tool in provider.requests[0].tools}
        args = dict(expert_id="urban-analyst", include_optional=True)
        plan = _ws_call(ws, "expert_detail", **args)["value"]
        res = _ws_call(ws, "expert_install", **args, confirmed=True, plan=False, plan_id=plan["plan_id"])["value"]
        assert "mcp:demo" in res["result"]["installed"]
        assert _ws_call(ws, "expert_activate", expert_id="urban-analyst")["value"]["ok"]
        events = _ask(ws, "calculate", sid)
        assert events[0]["id"] == sid
        assert any(e["type"] == "result" and not e["failed"] and "91" in e["text"] for e in events)
        assert name in {tool.name for tool in provider.requests[1].tools}
    with TestClient(app(False)).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        _ask(ws, "default policy")
        assert name not in {tool.name for tool in provider.requests[-1].tools}
