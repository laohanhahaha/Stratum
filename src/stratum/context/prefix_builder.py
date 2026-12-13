"""Cache-aware three-zone prompt layout builder (Static Prefix / Semi-Static / Volatile Tail)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace

from stratum.ai.types import (
    CacheBreakpoint,
    CacheRetention,
    LLMMessage,
    LLMRequest,
    ModelSpec,
    SystemBlock,
    ThinkingLevel,
    ToolResultMessage,
    ToolSchema,
    UserMessage,
)


@dataclass(frozen=True, slots=True)
class PrefixLayoutConfig:
    cache_aware: bool = True
    cache_retention: CacheRetention = "short"
    pin_semi_static_breakpoint: bool = True
    pin_history_tail_breakpoint: bool = True


def _attach_message_breakpoint(msg: LLMMessage, bp: CacheBreakpoint) -> LLMMessage:
    if isinstance(msg, UserMessage):
        return replace(msg, cache_breakpoint=bp)
    if isinstance(msg, ToolResultMessage):
        return replace(msg, cache_breakpoint=bp)
    return msg


def build_cache_aware_request(
    *,
    model: ModelSpec,
    static_system_prompt: str,
    semi_static_blocks: Sequence[str] = (),
    messages: Sequence[LLMMessage],
    tools: Sequence[ToolSchema] = (),
    cache_key: str | None = None,
    thinking_level: ThinkingLevel = "off",
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    config: PrefixLayoutConfig | None = None,
) -> LLMRequest:
    """
    Assemble an LLMRequest with strict prefix stability:
      - Zone A (Static Prefix): base system instructions + sorted deterministic tool schemas.
      - Zone B (Semi-Static): frozen opening Repo Map / skill catalog (kept byte-immutable across turns).
      - Zone C (Volatile Tail): chronological messages, placing a sliding cache breakpoint on
        the previous stable user/tool_result turn boundary so prior turns stay cache-warm.
    """
    cfg = config or PrefixLayoutConfig()
    ttl = "long" if cfg.cache_retention == "long" else "short"

    system_blocks: list[SystemBlock] = []
    if static_system_prompt.strip():
        bp_static = CacheBreakpoint(zone="static_prefix", ttl=ttl) if cfg.cache_aware else None
        system_blocks.append(SystemBlock(text=static_system_prompt, cache_breakpoint=bp_static))

    non_empty_semi = [b for b in semi_static_blocks if b.strip()]
    for idx, text in enumerate(non_empty_semi):
        is_last = idx == len(non_empty_semi) - 1
        bp_semi = (
            CacheBreakpoint(zone="semi_static_boundary", ttl=ttl)
            if (cfg.cache_aware and cfg.pin_semi_static_breakpoint and is_last)
            else None
        )
        system_blocks.append(SystemBlock(text=text, cache_breakpoint=bp_semi))

    # Deterministic tool order guarantees identical tool schema prefix across turns
    sorted_tools = sorted(tools, key=lambda t: t.name)

    out_messages = list(messages)
    if cfg.cache_aware and cfg.pin_history_tail_breakpoint and len(out_messages) >= 2:
        # Place sliding breakpoint on the last user/tool_result BEFORE the newest message
        for idx in range(len(out_messages) - 2, -1, -1):
            candidate = out_messages[idx]
            if isinstance(candidate, (UserMessage, ToolResultMessage)):
                out_messages[idx] = _attach_message_breakpoint(
                    candidate,
                    CacheBreakpoint(zone="semi_static_boundary", ttl=ttl),
                )
                break

    return LLMRequest(
        model=model,
        system_blocks=system_blocks,
        messages=out_messages,
        tools=sorted_tools,
        cache_key=cache_key if cfg.cache_aware else None,
        cache_retention=cfg.cache_retention if cfg.cache_aware else "none",
        thinking_level=thinking_level,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )


def compute_prefix_fingerprint(request: LLMRequest, *, prefix_message_count: int | None = None) -> str:
    """
    Compute a deterministic SHA-256 fingerprint of the prompt prefix (system blocks,
    tool schemas, and first N messages). Used to verify byte-identical prefix stability
    between non-Epoch turns.
    """
    count = len(request.messages) if prefix_message_count is None else max(0, min(prefix_message_count, len(request.messages)))
    canonical = {
        "system": [sb.text for sb in request.system_blocks],
        "tools": [
            {"name": t.name, "description": t.description, "parameters": t.parameters,
             **({"kind": t.kind} if t.kind != "function" else {})}
            for t in request.tools
        ],
        "messages": [
            {k: v for k, v in m.to_dict().items() if k != "timestamp"}
            for m in request.messages[:count]
        ],
    }
    encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
