"""FastAPI + SSE backend server for the stratum full-stack Web Workbench."""

from __future__ import annotations

import argparse
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from stratum.agent import ROLE_SPECS
from stratum.ai import MODEL_CATALOG
from stratum.codeintel import build_repo_map

from .manager import DEMO_MODEL, WorkspaceService
from .schemas import (
    ApproveRequest,
    CallMCPToolRequest,
    CompactRequest,
    ConnectMCPRequest,
    CreateSessionRequest,
    IndexDocsRequest,
    PromptRequest,
    RollbackRequest,
    SetModeRequest,
    SwitchBranchRequest,
    serialize_session_state,
)


def create_app(cwd: str | Path = ".", *, static_dir: Path | None = None) -> FastAPI:
    workspace_root = Path(cwd).resolve()
    service = WorkspaceService(workspace_root)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await service.startup()
        try:
            yield
        finally:
            await service.aclose()

    app = FastAPI(title="stratum Workbench API", version="0.1.0", lifespan=_lifespan)
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        models = [
            {
                "key": DEMO_MODEL.key,
                "api": DEMO_MODEL.api,
                "context_window": DEMO_MODEL.context_window,
                "demo": True,
            },
            *[
                {
                    "key": key,
                    "api": spec.api,
                    "context_window": spec.context_window,
                    "demo": False,
                }
                for key, spec in sorted(MODEL_CATALOG.items())
            ],
        ]
        docs_count = 0
        try:
            docs_payload = await service.call_rag_tool("docs_list", {})
            docs_count = len(docs_payload.get("documents", []))
        except Exception:
            docs_count = 0
        return {
            "status": "ok",
            "cwd": str(workspace_root),
            "models": models,
            "skills_count": len(service.skill_registry),
            "docs_count": docs_count,
            "mcp_servers_count": len(service.mcp_manager.list_servers()),
            "docker_available": service.docker_available,
        }

    @app.get("/api/sessions")
    def list_sessions() -> dict[str, Any]:
        return {"sessions": service.list_sessions()}

    @app.post("/api/sessions")
    def create_session(req: CreateSessionRequest) -> dict[str, Any]:
        try:
            ms = service.create_session(
                model_key=req.model,
                api=req.api,
                base_url=req.base_url,
                api_key=req.api_key,
                inject_repo_map=req.inject_repo_map,
                thinking_level=req.thinking_level,
                sandbox_mode=req.sandbox_mode,
                plan_mode=req.plan_mode,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return serialize_session_state(
            ms.session_id, ms.agent, running=ms.running, orchestrator=ms.orchestrator, sandbox=ms.sandbox
        )

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        ms = service.get_session(session_id)
        if ms is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return serialize_session_state(
            ms.session_id, ms.agent, running=ms.running, orchestrator=ms.orchestrator, sandbox=ms.sandbox
        )

    @app.get("/api/sessions/{session_id}/subagents")
    def get_session_subagents(session_id: str) -> dict[str, Any]:
        ms = service.get_session(session_id)
        if ms is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return {
            "runs": [r.to_dict() for r in ms.orchestrator.records],
            "totals": ms.orchestrator.totals(),
        }

    @app.get("/api/multi-agent/roles")
    def list_multi_agent_roles() -> dict[str, Any]:
        return {
            "roles": [
                {
                    "role": spec.role,
                    "description": spec.description,
                    "allowed_tools": sorted(spec.allowed_tools),
                    "default_max_turns": spec.default_max_turns,
                    "can_mutate_workspace": spec.can_mutate_workspace,
                }
                for spec in ROLE_SPECS.values()
            ]
        }

    @app.post("/api/sessions/{session_id}/prompt")
    async def run_prompt(session_id: str, req: PromptRequest) -> StreamingResponse:
        if service.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

        async def _sse_generator() -> AsyncIterator[str]:
            async for event in service.stream_prompt(
                session_id,
                req.prompt,
                model_key=req.model,
                api_key=req.api_key,
            ):
                ev_type = event.get("type", "message")
                data = json.dumps(event, ensure_ascii=False)
                yield f"event: {ev_type}\ndata: {data}\n\n"

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/sessions/{session_id}/mode")
    def set_session_mode(session_id: str, req: SetModeRequest) -> dict[str, Any]:
        ms = service.get_session(session_id)
        if ms is None:
            raise HTTPException(status_code=404, detail="Session not found")
        ms.agent.set_plan_mode(req.mode == "plan")
        return {
            "mode": "plan" if ms.agent.plan_mode else "build",
            "state": serialize_session_state(
                session_id, ms.agent, running=ms.running, orchestrator=ms.orchestrator, sandbox=ms.sandbox
            ),
        }

    @app.post("/api/sessions/{session_id}/abort")
    def abort_session(session_id: str) -> dict[str, Any]:
        ok = service.abort_session(session_id)
        return {"aborted": ok}

    @app.post("/api/sessions/{session_id}/approve")
    def approve_tool(session_id: str, req: ApproveRequest) -> dict[str, Any]:
        ok = service.resolve_approval(session_id, req.approval_id, req.approved)
        if not ok:
            raise HTTPException(status_code=404, detail="No matching pending approval")
        return {"resolved": True, "approved": req.approved}

    @app.post("/api/sessions/{session_id}/compact")
    async def compact_session(session_id: str, req: CompactRequest) -> dict[str, Any]:
        ms = service.get_session(session_id)
        if ms is None:
            raise HTTPException(status_code=404, detail="Session not found")
        entry = await ms.agent.compact(custom_instructions=req.instructions)
        return {
            "compacted": entry is not None,
            "entry_id": entry.id if entry else None,
            "state": serialize_session_state(
                session_id, ms.agent, running=ms.running, orchestrator=ms.orchestrator, sandbox=ms.sandbox
            ),
        }

    @app.post("/api/sessions/{session_id}/tree/switch")
    async def switch_branch(session_id: str, req: SwitchBranchRequest) -> dict[str, Any]:
        ms = service.get_session(session_id)
        if ms is None:
            raise HTTPException(status_code=404, detail="Session not found")
        try:
            bs = await ms.agent.switch_branch(req.target_id, summarize=req.summarize)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "switched_to": req.target_id,
            "branch_summary_id": bs.id if bs else None,
            "state": serialize_session_state(
                session_id, ms.agent, running=ms.running, orchestrator=ms.orchestrator, sandbox=ms.sandbox
            ),
        }

    @app.post("/api/sessions/{session_id}/rollback")
    def rollback_session(session_id: str, req: RollbackRequest) -> dict[str, Any]:
        ms = service.get_session(session_id)
        if ms is None:
            raise HTTPException(status_code=404, detail="Session not found")
        try:
            rb = ms.agent.rollback(req.target_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "target_entry_id": rb.target_entry_id,
            "restored_files": list(rb.restored_files),
            "deleted_files": list(rb.deleted_files),
            "undone_entries": rb.undone_entries,
            "state": serialize_session_state(
                session_id, ms.agent, running=ms.running, orchestrator=ms.orchestrator, sandbox=ms.sandbox
            ),
        }

    @app.get("/api/repomap")
    def get_repomap(
        max_tokens: Annotated[int, Query(ge=200, le=8000)] = 1500,
        focus: Annotated[list[str] | None, Query()] = None,
    ) -> dict[str, Any]:
        res = build_repo_map(workspace_root, max_tokens=max_tokens, focus_files=focus or [])
        return {
            "text": res.text,
            "estimated_tokens": res.estimated_tokens,
            "files_indexed": res.files_indexed,
            "files_included": res.files_included,
            "ranked_files": [
                {
                    "path": f.path,
                    "score": round(f.score, 6),
                    "symbols": len(f.definitions),
                }
                for f in res.ranked_files[:30]
            ],
        }

    @app.get("/api/docs")
    async def list_docs() -> dict[str, Any]:
        try:
            return await service.call_rag_tool("docs_list", {})
        except KeyError as exc:
            raise HTTPException(status_code=503, detail="RAG MCP server 'rag' is not connected") from exc

    @app.post("/api/docs/index")
    async def index_docs(req: IndexDocsRequest) -> dict[str, Any]:
        try:
            return await service.call_rag_tool("docs_index", {"path": req.path})
        except KeyError as exc:
            raise HTTPException(status_code=503, detail="RAG MCP server 'rag' is not connected") from exc
        except ValueError as exc:
            msg = str(exc)
            status = 403 if "inside workspace" in msg else (404 if "Path not found" in msg else 400)
            raise HTTPException(status_code=status, detail=msg) from exc

    @app.get("/api/docs/search")
    async def search_docs(q: str = Query(min_length=1), top_k: int = Query(default=6, ge=1, le=20)) -> dict[str, Any]:
        try:
            return await service.call_rag_tool("docs_search", {"query": q, "top_k": top_k})
        except KeyError as exc:
            raise HTTPException(status_code=503, detail="RAG MCP server 'rag' is not connected") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/docs/chunk/{chunk_id}")
    async def read_doc_chunk(chunk_id: str, neighbors: int = Query(default=1, ge=0, le=3)) -> dict[str, Any]:
        try:
            return await service.call_rag_tool("docs_read", {"chunk_id": chunk_id, "neighbors": neighbors})
        except KeyError as exc:
            raise HTTPException(status_code=503, detail="RAG MCP server 'rag' is not connected") from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/skills")
    def list_skills() -> dict[str, Any]:
        return {
            "skills": [
                {
                    "name": s.name,
                    "description": s.description,
                    "scope": s.scope,
                    "tags": list(s.tags),
                    "resources": list(s.resources),
                }
                for s in service.skill_registry.list_skills()
            ],
            "catalog_preview": service.skill_registry.render_catalog(),
            "diagnostics": [{"path": str(d.path), "message": d.message} for d in service.skill_registry.diagnostics],
        }

    @app.get("/api/skills/{name}")
    def get_skill(name: str) -> dict[str, Any]:
        try:
            loaded = service.skill_registry.load_skill(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "name": loaded.metadata.name,
            "description": loaded.metadata.description,
            "scope": loaded.metadata.scope,
            "resources": list(loaded.metadata.resources),
            "instructions": loaded.instructions,
        }

    @app.get("/api/skills/{name}/resource")
    def get_skill_resource(name: str, path: str = Query(min_length=1)) -> dict[str, Any]:
        try:
            norm_rel, content = service.skill_registry.read_resource(name, path)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"name": name, "path": norm_rel, "content": content}

    @app.get("/api/evals/latest")
    def get_latest_evals() -> dict[str, Any]:
        latest_json = workspace_root / "evals" / "results" / "latest.json"
        if not latest_json.exists():
            return {"available": False, "mode": None, "model": None, "runs": []}
        data = json.loads(latest_json.read_text(encoding="utf-8"))
        return {"available": True, **data}

    @app.get("/api/mcp/servers")
    def list_mcp_servers() -> dict[str, Any]:
        return {
            "servers": service.mcp_manager.list_servers(),
            "errors": dict(service.mcp_manager.errors),
        }

    @app.post("/api/mcp/connect")
    async def connect_mcp_server(req: ConnectMCPRequest) -> dict[str, Any]:
        try:
            srv = await service.connect_mcp(
                name=req.name,
                transport=req.transport,
                command=req.command,
                args=req.args,
                env=req.env,
                url=req.url,
                headers=req.headers,
                use_demo=req.use_demo,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"server": srv, "servers": service.mcp_manager.list_servers()}

    @app.delete("/api/mcp/servers/{name}")
    async def disconnect_mcp_server(name: str) -> dict[str, Any]:
        ok = await service.disconnect_mcp(name)
        if not ok:
            raise HTTPException(status_code=404, detail=f"MCP server '{name}' not connected")
        return {"disconnected": True, "servers": service.mcp_manager.list_servers()}

    @app.post("/api/mcp/call")
    async def call_mcp_tool(req: CallMCPToolRequest) -> dict[str, Any]:
        try:
            res = await service.mcp_manager.call_tool(req.server, req.tool, req.arguments)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return res

    # Serve built frontend SPA when available
    dist_dir = static_dir or (workspace_root / "web" / "dist")
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            index_html = dist_dir / "index.html"
            if not index_html.exists():
                raise HTTPException(status_code=404, detail="Frontend build not found")
            return FileResponse(str(index_html))

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stratum-web", description="Run stratum full-stack Web Workbench")
    parser.add_argument("--cwd", default=".", help="Workspace directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    args = parser.parse_args(argv)

    app = create_app(args.cwd)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
