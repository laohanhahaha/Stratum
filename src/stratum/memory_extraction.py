"""Local extraction rules for reviewable project notes. No model calls or history scans."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from stratum.ai.types import AssistantMessage, LLMMessage, ToolResultMessage, UserMessage


@dataclass(frozen=True, slots=True)
class Suggestion:
    key: str
    text: str
    source: str


_REMEMBER = re.compile(r"^(?:请?记住|(?:please\s+)?remember\b)[\s:\uFF1A]*(.+)$", re.I)
_KEYED = re.compile(r"([\w.-]{1,64})\s*[:\uFF1A=]\s*(.+)")
_RULES = {
    "tests": r"(?:本项目的?)?测试命令\s*(?:是|改为|用|[:\uFF1A=])|(?:the )?test command\s*(?:is\b|[:=])",
    "package-manager": r"(?:本项目的?)?包管理器\s*(?:是|改为|用|[:\uFF1A=])|(?:the )?package manager\s*(?:is\b|[:=])|(?:以后|默认|今后)(?:这个项目|本项目)?(?:都|默认)?(?:使用|用)\s*(?:npm|pnpm|yarn|bun)\b|(?:always|by default) use (?:npm|pnpm|yarn|bun)\b",
    "python-version": r"python\s*(?:版本|version\b)\s*(?:是|为|is|[:\uFF1A=])?\s*\d",
    "language": r"(?:以后|默认|始终)(?:请)?用.{1,12}(?:回答|回复)|(?:always )?reply in\b",
}
_SECRET = re.compile(
    r"password|passwd|secret|token\b|api[ _-]?key|private[ _-]?key|bearer\s|"
    r"密码|密钥|口令|令牌|sk-[\w-]{10,}|gh[pousr]_[\w-]{10,}|://[^\s/]+@",
    re.I,
)
_TEST_COMMAND = re.compile(
    r"(?:(?:uv run )?(?:python3? -m )?pytest|python3? -m unittest|npm test|pnpm test|cargo test|go test)"
    r"(?: (?:-[qvx]+|--quiet|--verbose|\./\.\.\.))*"
)


def safe_evidence(text: str) -> bool:
    return (
        bool(text.strip())
        and not _SECRET.search(text)
        and not re.search(
            r"这次|本次|临时|仅此|只在本轮|忘掉|忘记|不要记|\b(?:this time|temporarily|just once|forget|don't remember)\b",
            text,
            re.I,
        )
    )


def extract_suggestions(messages: Sequence[LLMMessage]) -> list[Suggestion]:
    """Inspect only one completed prompt's original messages, never assistant prose or stdout."""
    last = messages[-1] if messages else None
    if not isinstance(last, AssistantMessage) or last.stop_reason != "stop" or last.tool_calls:
        return []
    found: dict[str, Suggestion] = {}
    if any(isinstance(m, UserMessage) and not safe_evidence(m.text) for m in messages):
        # A successful tool call during a one-off override is not a project default.
        return []
    for message in messages:
        if isinstance(message, UserMessage) and isinstance(message.content, str):
            line = message.content.strip()
            if (
                not line
                or len(line) > 1000
                or not line.isprintable()
                or re.search(r"什么|怎么|如何|是否|吗$", line)
                or line.endswith(("?", "\uff1f"))
            ):
                continue
            remember = _REMEMBER.fullmatch(line)
            body = remember[1].strip() if remember else line
            if remember and (pair := _KEYED.fullmatch(body)):
                key, text = pair.groups()
            else:
                key = next(
                    (k for k, pattern in _RULES.items() if re.match(pattern, body, re.I)), ""
                )
                if not key and not remember:
                    continue
                key, text = key or "convention", body
            if text.strip():
                found[key] = Suggestion(key, text.strip(), "user")
        elif isinstance(message, ToolResultMessage) and message.tool_name == "bash":
            details = message.details
            command = details.get("command")
            if (
                not message.is_error
                and details.get("op") == "bash"
                and details.get("exit_code") == 0
                and isinstance(command, str)
                and len(command) <= 200
                and _TEST_COMMAND.fullmatch(command)
            ):
                found.setdefault(
                    "tests", Suggestion("tests", f"测试命令 (test command) {command}", "bash")
                )
    return list(found.values())
