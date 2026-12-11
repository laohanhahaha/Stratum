from pathlib import Path

from stratum.agent.types import AgentTool
from stratum.policy.sandbox import SandboxBackend
from stratum.session.store import SessionManager
from stratum.skills.loader import SkillRegistry

from .bash import BashTool
from .edit import EditTool
from .grep import GrepTool
from .multi_agent import (
    DelegateParallelTool,
    DelegateTaskTool,
    MultiAgentHook,
    attach_multi_agent,
)
from .plan import PlanStep, PlanStepStatus, PlanTracker, UpdatePlanTool
from .read import ReadTool
from .semantic import FindReferencesTool, RepoMapTool, SymbolOutlineTool
from .session_recall import SessionRecallTool
from .skills import SkillLoadTool, SkillReadResourceTool
from .write import WriteTool


def create_default_tools(
    cwd: str | Path,
    *,
    include_semantic: bool = True,
    enable_diagnostics: bool = True,
    skill_registry: SkillRegistry | None = None,
    sandbox: SandboxBackend | None = None,
    plan_tracker: PlanTracker | None = None,
    session: SessionManager | None = None,
) -> list[AgentTool]:
    root = Path(cwd).resolve()
    tools: list[AgentTool] = [
        ReadTool(root),
        WriteTool(root, enable_diagnostics=enable_diagnostics),
        EditTool(root, enable_diagnostics=enable_diagnostics),
        GrepTool(root),
        BashTool(root, sandbox=sandbox),
    ]
    if include_semantic:
        tools.extend(
            [
                RepoMapTool(root),
                SymbolOutlineTool(root),
                FindReferencesTool(root),
            ]
        )
    if session is not None:
        tools.append(SessionRecallTool(session))
    if skill_registry is not None and len(skill_registry) > 0:
        tools.extend([SkillLoadTool(skill_registry), SkillReadResourceTool(skill_registry)])
    if plan_tracker is not None:
        tools.append(UpdatePlanTool(plan_tracker))
    return tools


__all__ = [
    "BashTool",
    "DelegateParallelTool",
    "DelegateTaskTool",
    "EditTool",
    "FindReferencesTool",
    "GrepTool",
    "MultiAgentHook",
    "PlanStep",
    "PlanStepStatus",
    "PlanTracker",
    "ReadTool",
    "RepoMapTool",
    "SessionRecallTool",
    "SkillLoadTool",
    "SkillReadResourceTool",
    "SymbolOutlineTool",
    "UpdatePlanTool",
    "WriteTool",
    "attach_multi_agent",
    "create_default_tools",
]
