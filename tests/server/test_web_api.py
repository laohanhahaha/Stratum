"""Integration tests for the FastAPI + SSE Web Workbench backend."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from stratum.server import create_app


def test_web_api_sessions_sse_repomap_rag_and_skills(tmp_path: Path) -> None:
    # Seed a sample Python file, doc, and progressive skill inside tmp workspace
    (tmp_path / "engine.py").write_text(
        "class Engine:\n    def run(self) -> int:\n        return 42\n",
        encoding="utf-8",
    )
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "manual.md").write_text(
        "# MCU Manual\n\n## TIM2_CR1\nGeneral timer control register at 0x40000000.\n",
        encoding="utf-8",
    )
    skill_dir = tmp_path / ".stratum" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo progressive skill\n---\nFull L2 instructions.\n",
        encoding="utf-8",
    )

    app = create_app(tmp_path)
    with TestClient(app) as client:
        # 1. Health check
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["skills_count"] == 1
        assert any(m["key"] == "faux/demo-coder" for m in hdata["models"])

        # 2. Create session and stream SSE prompt in Demo Mode
        created = client.post("/api/sessions", json={"model": "faux/demo-coder", "inject_repo_map": True})
        assert created.status_code == 200
        sid = created.json()["id"]

        events: list[dict[str, object]] = []
        with client.stream("POST", f"/api/sessions/{sid}/prompt", json={"prompt": "Inspect this repo"}) as resp:
            assert resp.status_code == 200
            for raw_line in resp.iter_lines():
                if raw_line.startswith("data:"):
                    events.append(json.loads(raw_line[5:].strip()))

        event_types = [str(e["type"]) for e in events]
        assert "text_delta" in event_types
        assert "tool_start" in event_types
        assert "tool_end" in event_types
        assert event_types[-1] == "done"

        # Verify session state updated with tree nodes & cache telemetry
        state = client.get(f"/api/sessions/{sid}").json()
        assert len(state["messages"]) >= 3
        assert len(state["tree"]) == 1
        assert state["context"]["repo_map_injected"] is True

        # 3. RepoMap endpoint
        rm = client.get("/api/repomap?max_tokens=800").json()
        assert rm["files_indexed"] == 1
        assert "engine.py" in rm["text"]

        # 4. Hybrid RAG index & search endpoints
        idx = client.post("/api/docs/index", json={"path": "docs"}).json()
        assert idx["indexed_files"] == 1
        search = client.get("/api/docs/search?q=TIM2_CR1").json()
        assert len(search["hits"]) == 1
        assert "TIM2_CR1" in search["hits"][0]["heading_path"]

        # 5. Progressive Skills endpoints
        skills = client.get("/api/skills").json()
        assert len(skills["skills"]) == 1
        detail = client.get("/api/skills/demo-skill").json()
        assert "Full L2 instructions" in detail["instructions"]

        # 6. Multi-Agent roles & live parallel delegation over POST-SSE
        roles_resp = client.get("/api/multi-agent/roles").json()
        role_names = {r["role"] for r in roles_resp["roles"]}
        assert role_names == {"explorer", "reviewer", "coder"}

        ma_events: list[dict[str, object]] = []
        with client.stream(
            "POST",
            f"/api/sessions/{sid}/prompt",
            json={"prompt": "Run parallel multi-agent audit"},
        ) as ma_resp:
            assert ma_resp.status_code == 200
            for raw_line in ma_resp.iter_lines():
                if raw_line.startswith("data:"):
                    ma_events.append(json.loads(raw_line[5:].strip()))

        ma_types = [str(e["type"]) for e in ma_events]
        assert ma_types.count("subagent_start") == 2
        assert ma_types.count("subagent_end") == 2
        assert ma_types[-1] == "done"

        sub_resp = client.get(f"/api/sessions/{sid}/subagents").json()
        assert sub_resp["totals"]["runs"] == 2
        assert {r["role"] for r in sub_resp["runs"]} == {"explorer", "reviewer"}

        # 7. MCP connect (built-in stdio demo server alongside auto-attached 'rag' MCP server),
        # direct tool call, and clean disconnect
        conn = client.post("/api/mcp/connect", json={"name": "demo", "use_demo": True})
        assert conn.status_code == 200
        assert {s["name"] for s in conn.json()["servers"]} == {"rag", "demo"}

        call_res = client.post(
            "/api/mcp/call",
            json={"server": "demo", "tool": "eval_math", "arguments": {"expression": "6 * 7"}},
        )
        assert call_res.status_code == 200
        assert "42" in call_res.json()["text"]

        disc = client.delete("/api/mcp/servers/demo")
        assert disc.status_code == 200
        assert [s["name"] for s in disc.json()["servers"]] == ["rag"]

        # 8. Plan Mode toggle + demo update_plan + approve to Build Mode
        m_plan = client.post(f"/api/sessions/{sid}/mode", json={"mode": "plan"})
        assert m_plan.status_code == 200
        assert m_plan.json()["state"]["plan_mode"] is True

        with client.stream(
            "POST",
            f"/api/sessions/{sid}/prompt",
            json={"prompt": "Draft a plan for this repo"},
        ) as plan_resp:
            assert plan_resp.status_code == 200
            for _ in plan_resp.iter_lines():
                pass

        state_after_plan = client.get(f"/api/sessions/{sid}").json()
        assert state_after_plan["plan"]["total_count"] == 4
        assert state_after_plan["plan"]["approved"] is False

        m_build = client.post(f"/api/sessions/{sid}/mode", json={"mode": "build"})
        assert m_build.status_code == 200
        assert m_build.json()["state"]["plan_mode"] is False
        assert m_build.json()["state"]["plan"]["approved"] is True
