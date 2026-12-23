"""Local UI protocol tests using the real coding profile and a scripted model."""

from pathlib import Path

import pytest

from stratum.ai import AssistantMessage, FauxProvider, TextContent, ToolCallContent, UserMessage
from stratum.ai.registry import DEFAULT_REGISTRY

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from stratum.web import create_app

HEADERS = {"host": "127.0.0.1:8765", "origin": "http://127.0.0.1:8765"}
ASK = dict(type="ask", text="hello", plan=True, model="openai/gpt-4.1")


def reply(text: str) -> AssistantMessage:
    return AssistantMessage((TextContent(text),), "openai", "gpt-4.1", "openai-responses")


def test_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    provider = FauxProvider([reply("first"), reply("second")])
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)
    client = TestClient(create_app(tmp_path, 8765))
    with client.websocket_connect("/ws", headers=HEADERS) as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json(ASK)
        start = ws.receive_json()
        assert start["type"] == "start", start
        assert ws.receive_json() == dict(type="delta", text="first")
        assert ws.receive_json()["type"] == "done"
        ws.send_json(dict(type="list"))
        assert ws.receive_json()["items"] == [dict(id=start["id"], title="hello")]
    with client.websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        ws.send_json(dict(type="open", id=start["id"]))
        assert [row["text"] for row in ws.receive_json()["items"]] == ["hello", "first"]
        ws.send_json({**ASK, "id": start["id"], "text": "again"})
        assert ws.receive_json() == start
        assert ws.receive_json() == dict(type="delta", text="second")
        assert ws.receive_json()["type"] == "done"
    assert any(
        isinstance(m, UserMessage) and m.text == "hello" for m in provider.requests[-1].messages
    )


def test_boundaries(tmp_path: Path):
    client = TestClient(create_app(tmp_path, 8765))
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws", headers={**HEADERS, "origin": "https://example.org"}),
    ):
        pytest.fail("foreign origin accepted")
    (tmp_path / ".env").touch()
    (tmp_path / "demo.py").touch()
    with client.websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        ws.send_json(dict(type="files", folder=""))
        assert [f["name"] for f in ws.receive_json()["items"]] == ["demo.py"]
        ws.send_json(dict(type="files", folder=".."))
        assert ws.receive_json()["type"] == "warning"
        ws.send_json(dict(type="open", id="../test"))
        assert ws.receive_json()["type"] == "warning"


@pytest.mark.parametrize("action", ["stop", "decide"])
def test_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str):
    call = ToolCallContent("t1", "bash", {"command": "echo 'git commit'"})
    provider = FauxProvider(
        [
            AssistantMessage(
                (call,), "openai", "gpt-4.1", "openai-responses", stop_reason="tool_use"
            ),
            reply("done"),
        ]
    )
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)
    with TestClient(create_app(tmp_path, 8765)).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        ws.send_json({**ASK, "plan": False})
        seen = []
        approval_id = ""
        while True:
            msg = ws.receive_json()
            seen.append(msg["type"])
            if msg["type"] == "approval":
                ws.send_json(dict(type="workspace", op="project", folder=""))
                approval_id = msg["id"]
            if msg["type"] == "response":
                assert "error" in msg
                ws.send_json(dict(type=action, id=approval_id, allow=False))
            if msg["type"] == "done":
                assert msg["stopped"] == (action == "stop")
                break
        assert "approval" in seen and "error" not in seen


def test_preferences_rebuild_and_validate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from stratum.ai.pricing import MODEL_CATALOG

    key = "deepseek/deepseek-flash"
    provider = FauxProvider([reply("first"), reply("second")])
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, MODEL_CATALOG[key].api, provider)
    with TestClient(create_app(tmp_path, 8765)).websocket_connect("/ws", headers=HEADERS) as ws:
        assert ws.receive_json()["defaults"]["sandbox"] == "local"
        for bad in [
            {"turns": 0},
            {"context": 9999999},
            {"rag": "yes"},
            {"base_url": "https://example.org"},
            {"thinking": "high"},
        ]:
            ws.send_json({**ASK, "options": bad})
            assert ws.receive_json()["type"] == "error"
            assert ws.receive_json()["type"] == "done"
        assert not provider.requests
        options = dict(
            thinking="medium", compaction="sync", context=64000, memory="rules", multi_agent=False
        )
        ws.send_json(
            {
                **ASK,
                "model": key,
                "options": options,
                "text": "Remember tests: Run pytest",
                "plan": False,
            }
        )
        sid = ws.receive_json()["id"]
        assert ws.receive_json()["text"] == "first"
        done = ws.receive_json()
        assert done["stats"]["context"]["window"] == 64000 and done["pending"] == 1
        req = provider.requests[0]
        assert req.thinking_level == "medium"
        names = {tool.name for tool in req.tools}
        assert "memory_search" in names and "delegate_task" not in names
        ws.send_json(dict(type="workspace", op="accept", key="tests", plan=False))
        assert ws.receive_json()["value"]["notes"][0]["text"] == "Run pytest"
        ws.send_json({**ASK, "id": sid, "model": key, "text": "next"})
        assert ws.receive_json()["id"] == sid
        assert ws.receive_json()["text"] == "second"
        assert ws.receive_json()["stats"]["context"]["window"] == MODEL_CATALOG[key].context_window
        assert provider.requests[-1].thinking_level == "off"
        assert "memory_search" not in {tool.name for tool in provider.requests[-1].tools}
        assert any(
            isinstance(m, UserMessage) and m.text.startswith("Remember")
            for m in provider.requests[-1].messages
        )


def test_memory_edits_and_preview(tmp_path: Path):
    (tmp_path / "guide.md").write_text("hello")
    (tmp_path / ".env").write_text("blocked")
    with TestClient(create_app(tmp_path, 8765)).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()

        def request(op: str, **args):
            ws.send_json(dict(type="workspace", op=op, id="test", **args))
            msg = ws.receive_json()
            assert msg["id"] == "test"
            return msg

        assert request("preview", path="guide.md")["value"]["text"] == "hello"
        for path in [".env", "../guide.md", ".", str(tmp_path / "guide.md")]:
            assert "error" in request("preview", path=path)
            assert "error" in request("index", path=path, plan=False)
        assert "error" in request("save", key="demo", text="test", plan=True)
        note = request("save", key="demo", text="test", plan=False, days=7)["value"]["notes"][0]
        assert "error" in request("save", key="demo", text="oops", plan=False)
        edited = request(
            "save", key="demo", text="edit", days="keep", version=note["version"], plan=False
        )["value"]["notes"][0]
        assert edited["expires_at"] == note["expires_at"] and edited["text"] == "edit"
        assert "error" in request("forget", key="demo", version=note["version"], plan=False)
        assert not request("forget", key="demo", version=edited["version"], plan=False)["value"][
            "notes"
        ]


def test_rag_read_only_and_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "guide.md").write_text("# Guide\nRun pytest to test the package.")
    search = ToolCallContent("t1", "mcp__rag__docs_search", {"query": "pytest"})
    plan = ToolCallContent(
        "t2", "update_plan", {"steps": [{"title": "Read guide", "status": "done"}]}
    )
    provider = FauxProvider(
        [
            AssistantMessage(
                (search, plan), "openai", "gpt-4.1", "openai-responses", stop_reason="tool_use"
            ),
            reply("end"),
        ]
    )
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)
    with TestClient(create_app(tmp_path, 8765)).websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        ws.send_json(dict(type="workspace", op="index", path="guide.md", plan=False))
        assert ws.receive_json()["value"]["indexed_files"] == 1
        ws.send_json({**ASK, "options": {"rag": True}})
        sid = ws.receive_json()["id"]
        results = []
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
            assert msg["type"] not in {"error", "approval"}
            if msg["type"] == "result":
                assert not msg["failed"], msg
                results.append(msg)
        assert "pytest" in results[0]["text"]
        assert results[1]["plan"]["done_count"] == 1
        assert msg["stats"]["plan"]["done_count"] == 1
        assert {t.name for t in provider.requests[0].tools if t.name.startswith("mcp__")} == {
            "mcp__rag__docs_list",
            "mcp__rag__docs_search",
            "mcp__rag__docs_read",
        }
        ws.send_json(dict(type="open", id=sid))
        assert ws.receive_json()["stats"]["plan"]["done_count"] == 1
        ws.send_json(dict(type="workspace", op="delete", path="guide.md", plan=False))
        assert not ws.receive_json()["value"]["documents"]
        assert (tmp_path / "guide.md").exists()


def test_temporary_credential_is_connection_scoped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from stratum import web

    seen = []
    factory = web.build_coding_agent

    def record(config):
        seen.append(config.api_key)
        return factory(config)

    monkeypatch.setattr(web, "build_coding_agent", record)
    monkeypatch.setitem(
        DEFAULT_REGISTRY._adapters,
        "openai-responses",
        FauxProvider([reply("ok") for _ in range(3)]),
    )
    client = TestClient(create_app(tmp_path, 8765))
    for values in [["test-key-1", ""], [None]]:
        with client.websocket_connect("/ws", headers=HEADERS) as ws:
            ws.receive_json()
            sid = ""
            for value in values:
                if value is not None:
                    ws.send_json(
                        dict(
                            type="workspace",
                            op="credential",
                            model=ASK["model"],
                            value=value,
                            id="a",
                        )
                    )
                    assert ws.receive_json() == dict(
                        type="response", id="a", value={"temporary": bool(value)}
                    )
                ws.send_json({**ASK, "id": sid})
                sid = ws.receive_json()["id"]
                assert ws.receive_json()["text"] == "ok"
                assert ws.receive_json()["type"] == "done"
    assert seen == ["test-key-1", None, None]
    assert all("test-key-1" not in p.read_text(encoding="utf8") for p in tmp_path.rglob("*.jsonl"))


def test_project_connections_isolate_agent_and_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    first = tmp_path / "alpha"
    first.mkdir()
    second = first / "示例 项目"
    second.mkdir()
    for directory in [first, second]:
        (directory / "guide.md").write_text(directory.name, encoding="utf8")
    tool = ToolCallContent("t1", "read", {"path": "guide.md"})
    provider = FauxProvider(
        [
            AssistantMessage(
                (tool,), "openai", "gpt-4.1", "openai-responses", stop_reason="tool_use"
            ),
            reply("ok"),
        ]
    )
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-responses", provider)
    client = TestClient(create_app(first, 8765))
    with client.websocket_connect("/ws", headers=HEADERS) as original:
        default = original.receive_json()
        original.send_json(dict(type="workspace", op="save", key="demo", text="alpha", plan=False))
        assert original.receive_json()["value"]["notes"]
        original.send_json(dict(type="workspace", op="index", path="guide.md", plan=False))
        assert original.receive_json()["value"]["indexed_files"] == 1
        original.send_json(dict(type="workspace", op="directories", folder=""))
        assert original.receive_json()["value"] == [
            dict(path=second.name, folder=True, name=second.name)
        ]
        original.send_json(dict(type="workspace", op="project", folder=second.name))
        scope = original.receive_json()["value"]["scope"]
        assert scope != default["scope"]
        with client.websocket_connect(f"/ws?project={scope}", headers=HEADERS) as other:
            assert other.receive_json()["path"] == str(second)
            other.send_json(dict(type="workspace", op="notes"))
            assert not other.receive_json()["value"]["notes"]
            other.send_json(dict(type="workspace", op="list"))
            assert not other.receive_json()["value"]["documents"]
            other.send_json(ASK)
            sid = other.receive_json()["id"]
            assert other.receive_json()["type"] == "tool"
            assert second.name in other.receive_json()["text"]
            assert other.receive_json()["type"] == "delta"
            assert other.receive_json()["type"] == "done"
            assert (second / ".stratum" / "sessions" / f"{sid}.jsonl").is_file()
            original.send_json(dict(type="list"))
            assert original.receive_json()["items"] == []
            original.send_json(dict(type="workspace", op="preview", path="guide.md"))
            assert original.receive_json()["value"]["text"] == first.name
    with client.websocket_connect(f"/ws?project={scope}", headers=HEADERS) as restored:
        assert restored.receive_json()["scope"] == scope
        restored.send_json(dict(type="list"))
        assert restored.receive_json()["items"][0]["id"] == sid


def test_project_admission_and_picker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from stratum import web_projects

    first = tmp_path / "one"
    other = tmp_path / "two"
    external = tmp_path / "three"
    for directory in [first, other, external]:
        directory.mkdir()
    client = TestClient(create_app(first, 8765, workspaces=(other,)))
    choices = iter([None, external])

    async def select(root: Path):
        assert root == first
        return next(choices)

    monkeypatch.setattr(web_projects, "pick_directory", select)
    with client.websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        ws.send_json(dict(type="workspace", op="projects"))
        assert [p["path"] for p in ws.receive_json()["value"]] == [str(first), str(other)]
        for folder in ["../three", str(external), ".stratum", "missing"]:
            ws.send_json(dict(type="workspace", op="project", folder=folder))
            assert "error" in ws.receive_json()
        ws.send_json(dict(type="workspace", op="project"))
        assert ws.receive_json()["value"]["scope"] is None
        ws.send_json(dict(type="workspace", op="project"))
        scope = ws.receive_json()["value"]["scope"]
        assert scope == web_projects.scope_for(external)
    with client.websocket_connect(f"/ws?project={scope}", headers=HEADERS) as ws:
        assert ws.receive_json()["path"] == str(external)
    external.rmdir()
    for key in [scope, "unregistered"]:
        with client.websocket_connect(f"/ws?project={key}", headers=HEADERS) as ws:
            assert ws.receive_json()["type"] == "unavailable"
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()


PROFILE = dict(
    id="local",
    name="My gateway",
    api="openai-completions",
    url="https://gateway.example/v1",
    models=[dict(id="org/coder", reasoning=True, window=64000, output=4000), dict(id="chat")],
)


def test_custom_provider_scope_and_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENAI_API_KEY", "server-only")
    adapter = FauxProvider([reply("ok"), reply("done")])
    monkeypatch.setitem(DEFAULT_REGISTRY._adapters, "openai-completions", adapter)
    client = TestClient(create_app(tmp_path, 8765))
    with client.websocket_connect("/ws", headers=HEADERS) as ws:
        hello = ws.receive_json()
        assert "server-only" not in str(hello)
        ws.send_json(
            dict(
                type="workspace",
                op="providers",
                profiles=[PROFILE],
                keyFor="local",
                value="custom-only",
            )
        )
        payload = ws.receive_json()["value"]
        assert "custom-only" not in str(payload)
        models = [m for m in payload["models"] if m["profile"] == "local"]
        assert len(models) == 2 and all(m["temporary"] for m in models)
        key = models[0]["key"]
        ws.send_json(dict(type="workspace", op="probe", model=key))
        assert ws.receive_json()["value"]["ms"] >= 0
        assert not (tmp_path / ".stratum").exists()
        ws.send_json({**ASK, "model": key, "options": {"thinking": "high"}})
        assert ws.receive_json()["type"] == "start"
        assert ws.receive_json()["text"] == "done"
        assert ws.receive_json()["stats"]["context"]["window"] == 64000
        assert adapter.requests[-1].thinking_level == "high"
        assert all(
            r.model.model_id == "org/coder" and r.model.base_url == PROFILE["url"]
            for r in adapter.requests
        )
        changed = {**PROFILE, "url": "https://second.example/v1"}
        ws.send_json(dict(type="workspace", op="providers", profiles=[changed]))
        updated = ws.receive_json()["value"]["models"][-2]
        assert not updated["ready"] and updated["key"] != key
        for invalid in [updated["key"], key]:
            ws.send_json({**ASK, "model": invalid})
            assert ws.receive_json()["type"] == "error"
            assert ws.receive_json()["type"] == "done"
        assert len(adapter.requests) == 2
        ws.send_json(dict(type="workspace", op="providers", profiles=[]))
        assert ws.receive_json()["value"]["models"] == hello["models"]
    with client.websocket_connect("/ws", headers=HEADERS) as ws:
        ws.receive_json()
        ws.send_json(dict(type="workspace", op="providers", profiles=[PROFILE]))
        assert not ws.receive_json()["value"]["models"][-2]["ready"]
    assert all("custom-only" not in p.read_text(encoding="utf8") for p in tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize(
    "api", ["openai-completions", "openai-responses", "anthropic-messages", "google-genai"]
)
async def test_provider_headers_and_probe_failure(monkeypatch: pytest.MonkeyPatch, api: str):
    import httpx

    from stratum.web_providers import Providers, WorkspaceError

    monkeypatch.setenv("OPENAI_API_KEY", "server-only")
    requests = []

    def handle(request: httpx.Request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(
                200, json={"data": [{"id": "chat"}, {"id": "chat"}, {"id": "coder"}]}
            )
        return httpx.Response(401, text="echo custom-only")

    factory = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: factory(transport=httpx.MockTransport(handle), **kw)
    )
    service = Providers()
    profile = {**PROFILE, "api": api}
    model = service.replace([profile], key_for="local", value="custom-only")["models"][-1]["key"]
    with pytest.raises(WorkspaceError, match="401") as error:
        await service.probe(model)
    assert "custom-only" not in str(error.value)
    assert requests[-1].url.host == "gateway.example"
    header = {"anthropic-messages": "x-api-key", "google-genai": "x-goog-api-key"}.get(
        api, "authorization"
    )
    assert requests[-1].headers[header].endswith("custom-only")
    if api.startswith("openai-"):
        local = {**profile, "url": "http://127.0.0.1:9000/v1", "anonymous": True}
        key = service.replace([local])["models"][-1]["key"]
        with pytest.raises(WorkspaceError, match="401"):
            await service.probe(key)
        assert "authorization" not in requests[-1].headers
        assert await service.discover(local, "") == ["chat", "coder"]
        assert "authorization" not in requests[-1].headers
        assert requests[-1].url.path == "/v1/models"


def test_invalid_custom_services_do_not_change_catalog():
    from stratum.web_providers import Providers, WorkspaceError

    service = Providers()
    original = service.replace([PROFILE])
    for invalid in [
        dict(url="http://gateway.example"),
        dict(url="https://example.com?key=oops"),
        dict(url="https://user:secret@example.com"),
        dict(anonymous=True),
        dict(api="faux"),
        dict(models=[]),
        dict(models=[dict(id="x", window=32768, output=65536)]),
        dict(models=[dict(id="same"), dict(id="same")]),
        dict(apiKey="wrong-field"),
    ]:
        with pytest.raises(WorkspaceError):
            service.replace([{**PROFILE, **invalid}])
        assert service.catalog() == original["models"]
